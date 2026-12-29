import os
import subprocess
import time

import matplotlib.pyplot as plt
import numpy as np
from devito import Eq, Function, Operator, TimeFunction, solve
from examples.seismic import AcquisitionGeometry, Model, PointSource
from examples.seismic.acoustic import AcousticWaveSolver
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from shotgen_gpu.config import configure_devito_device
from shotgen_gpu.engine.wavelet import (
    VALID_WAVELET_MODES,
    build_source_wavelet,
    validate_dispersion_and_cfl,
)


def load_dataset_dir_gpu(dataset_dir, require_f0=False, provided_f0=None, verbose=True):
    """Helper to load dataset for Devito GPU RTM."""
    import h5py
    try:
        from shotgen.io import SegyIO
    except ImportError:
        SegyIO = None

    if verbose:
        print(f"\n--- [load_dataset_dir_gpu] Starting SEGY file reading phase for GPU RTM: '{dataset_dir}' ---")

    traces_path = os.path.join(dataset_dir, "traces.segy")
    v0_path = os.path.join(dataset_dir, "smooth_velocity.segy")
    meta_path = os.path.join(dataset_dir, "metadata.h5")

    if os.path.exists(v0_path):
        if SegyIO is not None:
            vp, dx, dz = SegyIO.read_model(v0_path, verbose=verbose)
        else:
            import segyio
            if verbose:
                print(f"[SegyIO] Reading velocity model from: {v0_path}...")
            with segyio.open(v0_path, "r", ignore_geometry=True, strict=False) as f:
                vp = f.trace.raw[:]
                raw_interval = f.bin[segyio.BinField.Interval]
                dz_us = raw_interval % 65536 if raw_interval != 0 else 0
                dz = dz_us / 1000.0 if dz_us > 0 else 1.0
                nx = len(f.trace)
                dx = (f.attributes(segyio.TraceField.CDP_X)[1] - f.attributes(segyio.TraceField.CDP_X)[0]) / 1000.0 if nx > 1 else 1.0
                if dx <= 0.0:
                    dx = 1.0
                if dz <= 0.0:
                    dz = 1.0
    else:
        raise FileNotFoundError(f"smooth_velocity.segy not found in {dataset_dir}")

    if SegyIO is not None:
        segy_data = SegyIO.read(traces_path, verbose=verbose)
        flat_data = segy_data["data"]
        sources = segy_data["sources"]
        receivers = segy_data["receivers"]
        time = segy_data["time"]
    else:
        import segyio
        if verbose:
            print(f"[SegyIO] Reading seismic traces from: {traces_path}...")
        with segyio.open(traces_path, "r", ignore_geometry=True, strict=False) as f:
            n_traces = len(f.trace)
            flat_data = f.trace.raw[:]
            scalars = f.attributes(segyio.TraceField.SourceGroupScalar)[:]
            mults = np.ones(n_traces, dtype=np.float64)
            mults[scalars < 0] = 1.0 / np.abs(scalars[scalars < 0])
            mults[scalars > 0] = scalars[scalars > 0].astype(np.float64)

            sx = f.attributes(segyio.TraceField.SourceX)[:]
            sy = f.attributes(segyio.TraceField.SourceY)[:]
            rx = f.attributes(segyio.TraceField.GroupX)[:]
            ry = f.attributes(segyio.TraceField.GroupY)[:]
            sources = np.column_stack((sx * mults, sy * mults))
            receivers = np.column_stack((rx * mults, ry * mults))
            time = f.samples / 1000.0

    n_traces, n_time = flat_data.shape
    unique_src = np.unique(np.round(sources, 3), axis=0)
    n_sources = unique_src.shape[0]
    n_receivers = n_traces // n_sources

    if verbose:
        print(f"--- [load_dataset_dir_gpu] Completed reading phase: {n_sources} shots x {n_receivers} receivers ({n_traces:,} traces) | Velocity grid {vp.shape[0]}x{vp.shape[1]} ---\n")

    shots = flat_data.reshape((n_sources, n_receivers, n_time))
    sources = sources.reshape((n_sources, n_receivers, 2))[:, 0, :]
    receivers = receivers.reshape((n_sources, n_receivers, 2))

    f0 = provided_f0
    if os.path.exists(meta_path) and f0 is None:
        with h5py.File(meta_path, "r") as f:
            if "f0" in f:
                f0 = f["f0"][()]

    if require_f0 and f0 is None:
        raise ValueError(f"f0 is required for RTM but was not found in {meta_path} and not provided as an argument.")

    try:
        from shotgen.pylogger import get_logger, log_array_stats
        rtm_logger = get_logger("shotgen.migration.rtm")
        log_array_stats(rtm_logger, "vp", vp)
        log_array_stats(rtm_logger, "shots", shots)
        log_array_stats(rtm_logger, "sources", sources)
        log_array_stats(rtm_logger, "receivers", receivers)
        log_array_stats(rtm_logger, "time", time)
    except ImportError:
        pass

    return vp, sources, receivers, shots, time, f0, dx, dz


class ReverseTimeMigration:
    """
    Reverse Time Migration (RTM) implementation using Devito JIT code generation.
    Supports OpenACC acceleration on NVIDIA GPUs.
    """

    def __init__(
        self,
        vp: np.ndarray = None,
        *args,
        dataset_dir: str | None = None,
        sources: np.ndarray = None,
        receivers: np.ndarray = None,
        shots: np.ndarray = None,
        time: np.ndarray = None,
        spacing: tuple = (1.0, 1.0),
        nbl: int = 40,
        smooth_sigma: float = 5.0,
        f0: float | None = None,
        space_order: int = 8,
        time_order: int = 2,
        dtype=np.float32,
        device="auto",
        verbose: bool = False,
        t_start: float | None = None,
        t_end: float | None = None,
        t_taper: float = 50.0,
        source_wavelet_mode: str = "ricker",
        wavelet_epsilon: float = 1e-2,
        wavelet_f_max: float | None = None,
        wavelet_f_min: float | None = None,
        wavelet_taper_fraction: float = 0.2,
        **kwargs,
    ):
        self.verbose = verbose
        configure_devito_device(device, verbose=verbose)
        if dataset_dir is not None:
            vp, sources, receivers, shots, time, f0, dx, dz = load_dataset_dir_gpu(dataset_dir, require_f0=True, provided_f0=f0)
            spacing = (dx, dz)
            self.from_data = True
        elif sources is not None:
            self.from_data = True
        else:
            self.from_data = False
            if f0 is None:
                f0 = 25.0

        if self.from_data:
            origin = kwargs.get("origin")
            if origin is None and dataset_dir is not None:
                meta_path = os.path.join(dataset_dir, "metadata.h5")
                if os.path.exists(meta_path):
                    import h5py
                    with h5py.File(meta_path, "r") as f:
                        if "origin" in f:
                            origin = tuple(f["origin"][()])
            if origin is None:
                origin = (0.0, 0.0)

            n_sources = sources.shape[0]
            n_receivers = receivers.shape[1] if receivers.ndim == 3 else receivers.shape[0]

            is_seconds = (len(time) > 1 and (time[1] - time[0]) < 0.1) or (time[-1] < 100.0)
            t0 = time[0] * 1000.0 if is_seconds else time[0]
            tn = time[-1] * 1000.0 if is_seconds else time[-1]
        else:
            n_sources = args[0] if len(args) > 0 else kwargs.get("n_sources")
            n_receivers = args[1] if len(args) > 1 else kwargs.get("n_receivers")
            origin = args[2] if len(args) > 2 else kwargs.get("origin")

            if len(args) > 3:
                spacing = args[3]
            if len(args) > 4:
                nbl = args[4]
            t0 = args[5] if len(args) > 5 else kwargs.get("t0")
            tn = args[6] if len(args) > 6 else kwargs.get("tn")
            if len(args) > 7:
                f0 = args[7]
            if len(args) > 8:
                smooth_sigma = args[8]
            if len(args) > 9:
                dtype = args[9]
            if len(args) > 10:
                space_order = args[10]
            if len(args) > 11:
                time_order = args[11]

        if dataset_dir is not None:
            self.v0 = vp / 1000.0
            self.vp = self.v0.copy()
        else:
            self.vp = vp / 1000.0
            self.v0 = gaussian_filter(self.vp, sigma=smooth_sigma)

        self.n_sources = n_sources
        self.n_receivers = n_receivers
        self.origin = origin
        self.spacing = spacing
        self.nbl = nbl
        self.space_order = space_order
        self.time_order = time_order
        self.t0 = t0
        self.tn = tn
        self.f0 = f0 / 1000.0 if (f0 is not None and f0 > 1.0) else f0
        self.dtype = dtype
        self.t_start = t_start
        self.t_end = t_end
        self.t_taper = t_taper
        mode_norm = str(source_wavelet_mode).strip().lower()
        if mode_norm not in VALID_WAVELET_MODES:
            raise ValueError(
                f"Invalid source_wavelet_mode '{source_wavelet_mode}'. "
                f"Expected one of {VALID_WAVELET_MODES}."
            )
        self.source_wavelet_mode = mode_norm
        self.wavelet_epsilon = float(wavelet_epsilon)
        self.wavelet_f_max = float(wavelet_f_max) if wavelet_f_max is not None else None
        self.wavelet_f_min = float(wavelet_f_min) if wavelet_f_min is not None else None
        self.wavelet_taper_fraction = float(wavelet_taper_fraction)
        if self.wavelet_epsilon <= 0.0:
            raise ValueError(f"wavelet_epsilon must be strictly positive, got {self.wavelet_epsilon}.")
        if self.wavelet_f_min is not None and self.wavelet_f_min < 0.0:
            raise ValueError(f"wavelet_f_min must be non-negative, got {self.wavelet_f_min}.")
        eff_min_check = 0.0 if self.wavelet_f_min is None else self.wavelet_f_min
        if self.wavelet_f_max is not None and self.wavelet_f_max <= eff_min_check:
            raise ValueError(
                f"wavelet_f_max ({self.wavelet_f_max} Hz) must be strictly greater than "
                f"wavelet_f_min ({eff_min_check} Hz)."
            )
        if not (0.0 <= self.wavelet_taper_fraction <= 1.0):
            raise ValueError(
                f"wavelet_taper_fraction must be in [0, 1], got {self.wavelet_taper_fraction}."
            )

        self._create_model()

        if self.from_data:
            self.sources = sources
            self.receivers = receivers
            self.shots = np.transpose(shots, (0, 2, 1)).astype(self.dtype)
            self._create_geometry()
            (time[1] - time[0]) * 1000.0 if is_seconds else (time[1] - time[0])
            # self.geometry.resample(dt_data)


            nt_target = self.geometry.nt
            nt_actual = self.shots.shape[1]
            if nt_actual != nt_target:
                if nt_actual < nt_target:
                    print(f"Operation interp1d performed for initial nt of shape {nt_actual} to shape {nt_target}")
                    t_actual = np.linspace(self.t0, self.tn, self.shots.shape[1])
                    t_target = np.linspace(self.t0, self.tn, self.geometry.nt)
                    interp_fn = interp1d(t_actual, self.shots, axis=1, kind="linear", fill_value="extrapolate")
                    self.shots = interp_fn(t_target).astype(self.dtype)
                    # padding = np.zeros((self.shots.shape[0], nt_target - nt_actual, self.shots.shape[2]), dtype=self.shots.dtype)
                    # self.shots = np.concatenate([self.shots, padding], axis=1)
                else:
                    self.shots = self.shots[:, :nt_target, :]

        else:
            source_locations = np.empty((self.n_sources, 2), dtype=self.dtype)
            source_locations[:, 0] = self.origin[0] + np.linspace(0, self.model.domain_size[0], num=self.n_sources)
            source_locations[:, 1] = self.origin[1] + 0.
            self.sources = source_locations

            rec_locations = np.empty((self.n_receivers, 2))
            rec_locations[:, 0] = self.origin[0] + np.linspace(0, self.model.domain_size[0], num=self.n_receivers)
            rec_locations[:, 1] = self.origin[1] + 0.
            self.receivers = rec_locations

            self._create_geometry()
        if hasattr(self, "shots") and self.shots is not None:
            self.shots = np.ascontiguousarray(self.shots)
        self._setup_solver()
        self._setup_source_wavelet()

    def _create_model(self):
        self.model = Model(
            vp=self.vp, origin=self.origin, shape=self.vp.shape,
            spacing=self.spacing, space_order=self.space_order,
            nbl=self.nbl, bcs="damp", dtype=self.dtype, grid=None
        )
        self.model0 = Model(
            vp=self.v0, origin=self.origin, shape=self.vp.shape,
            spacing=self.spacing, space_order=self.space_order,
            nbl=self.nbl, bcs="damp", dtype=self.dtype, grid=None
        )

    def _create_geometry(self):
        src_coordinates = np.empty((1, 2))
        src_coordinates[0, 0] = self.origin[0] + self.model.domain_size[0] * 0.5
        src_coordinates[0, 1] = self.origin[1] + 0.0
        rec_positions = self.receivers[0] if (self.from_data and self.receivers.ndim == 3) else self.receivers
        self.geometry = AcquisitionGeometry(
            model=self.model, rec_positions=rec_positions,
            src_positions=src_coordinates, t0=self.t0, tn=self.tn,
            f0=self.f0, src_type="Ricker"
        )

    def _setup_solver(self):
        self.solver = AcousticWaveSolver(self.model, self.geometry, space_order=self.space_order, time_order=self.time_order)

    def _setup_source_wavelet(self):
        """Prepare the forward-propagation source wavelet and validate grid dispersion/CFL."""
        ref_wavelet = np.asarray(self.geometry.src.wavelet, dtype=self.dtype)
        self.reference_wavelet = ref_wavelet

        dt_s = float(self.geometry.dt) / 1000.0
        f0_hz = float(self.f0) * 1000.0 if self.f0 is not None else None

        source_wavelet, eff_fmax = build_source_wavelet(
            ref_wavelet=ref_wavelet,
            dt=dt_s,
            mode=self.source_wavelet_mode,
            epsilon=self.wavelet_epsilon,
            f_max=self.wavelet_f_max,
            f_min=self.wavelet_f_min,
            taper_fraction=self.wavelet_taper_fraction,
            f0=f0_hz,
            normalize_energy=True,
        )
        self.source_wavelet = np.asarray(source_wavelet, dtype=self.dtype)
        f_nyq = 0.5 / dt_s
        self.effective_wavelet_f_max = min(eff_fmax, f_nyq) if eff_fmax is not None else None

        self.dispersion_report = None
        if self.source_wavelet_mode != "ricker" or self.wavelet_f_max is not None:
            v_min_ms = float(np.min(self.v0)) * 1000.0
            v_max_ms = float(np.max(self.v0)) * 1000.0
            critical_dt_s = float(self.model0.critical_dt) / 1000.0
            self.dispersion_report = validate_dispersion_and_cfl(
                f_max=eff_fmax,
                v_min=v_min_ms,
                v_max=v_max_ms,
                spacing=self.spacing,
                dt=dt_s,
                space_order=self.space_order,
                critical_dt=critical_dt_s,
                mode=self.source_wavelet_mode,
            )

        if self.source_wavelet_mode == "ricker":
            self._rtm_source = self.geometry.src
        else:
            self._rtm_source = PointSource(
                name="src",
                grid=self.model.grid,
                time_range=self.geometry.time_axis,
                coordinates=self.geometry.src_positions.copy(),
            )
            self._rtm_source.data[:, 0] = self.source_wavelet

        try:
            from shotgen.pylogger import get_logger, log_array_stats
            rtm_logger = get_logger("shotgen.migration.rtm")
            rtm_logger.info(
                "Configured RTM forward source wavelet: mode=%s, epsilon=%s, f_max=%s Hz",
                self.source_wavelet_mode,
                self.wavelet_epsilon,
                f"{eff_fmax:.2f}" if eff_fmax is not None else "None",
            )
            log_array_stats(rtm_logger, "source_wavelet", self.source_wavelet)
        except ImportError:
            pass

    def compute_time_weights(self, t_start=None, t_end=None, t_taper=None) -> np.ndarray:
        """
        Compute 1D time taper weights array w(t) in [0, 1] over the simulation time grid.

        Parameters
        ----------
        t_start : float, optional
            Start time of migration window in milliseconds (ms). If None, no early-time cutoff.
        t_end : float, optional
            End time of migration window in milliseconds (ms). If None, no late-time cutoff.
        t_taper : float, optional
            Cosine taper duration in milliseconds (ms) at window edges (default: 50.0 ms).

        Returns
        -------
        np.ndarray
            1D array of length geometry.nt with values between 0.0 and 1.0.
        """
        t_vals = np.linspace(self.t0, self.tn, self.geometry.nt)
        weights = np.ones_like(t_vals, dtype=np.float32)

        if t_start is None and t_end is None:
            return weights

        eff_start = self.t0 if t_start is None else float(t_start)
        eff_end = self.tn if t_end is None else float(t_end)

        eff_start = max(eff_start, self.t0)
        eff_end = min(eff_end, self.tn)
        if eff_start >= eff_end:
            raise ValueError(f"t_start ({eff_start} ms) must be strictly less than t_end ({eff_end} ms).")

        taper = 50.0 if t_taper is None else float(t_taper)
        if taper < 0.0:
            raise ValueError(f"t_taper ({taper} ms) cannot be negative.")

        max_taper = (eff_end - eff_start) / 2.0
        actual_taper = min(taper, max_taper)

        for idx, t in enumerate(t_vals):
            if t < eff_start or t > eff_end:
                weights[idx] = 0.0
            elif t_start is not None and actual_taper > 0.0 and t < eff_start + actual_taper:
                weights[idx] = 0.5 * (1.0 - np.cos(np.pi * (t - eff_start) / actual_taper))
            elif t_end is not None and actual_taper > 0.0 and t > eff_end - actual_taper:
                weights[idx] = 0.5 * (1.0 + np.cos(np.pi * (t - (eff_end - actual_taper)) / actual_taper))
            else:
                weights[idx] = 1.0

        return weights

    def run(
        self,
        save_wavefield=False,
        save_each=5,
        verbose=True,
        cli=False,
        preview=False,
        source_indices=None,
        return_individual=False,
        t_start=None,
        t_end=None,
        t_taper=None,
        cmap="turbo",
    ):
        eff_t_start = t_start if t_start is not None else self.t_start
        eff_t_end = t_end if t_end is not None else self.t_end
        eff_t_taper = t_taper if t_taper is not None else self.t_taper
        weights = self.compute_time_weights(eff_t_start, eff_t_end, eff_t_taper)
        if verbose and (eff_t_start is not None or eff_t_end is not None):
            print(f"[RTM] Time windowing active: t_start={eff_t_start} ms, t_end={eff_t_end} ms, t_taper={eff_t_taper} ms")
        #if verbose:
        #    logger.setLevel(logging.INFO)
        if self.from_data:
            print(f"Running RTM from data (Backend: {plt.get_backend()})")

            non_zero_damp = (self.model0.damp.data > 0)
            damp_max = np.max(self.model0.damp.data)
            damp_min = np.min(self.model0.damp.data)
            damp_normalized = (self.model0.damp.data - damp_min) / (damp_max - damp_min) if damp_max > damp_min else np.zeros_like(self.model0.damp.data)
            self.model.damp.data[:] = 0.0
            self.model0.damp.data[:] = 0.0
            rng = np.random.default_rng(seed=42)
            rand_damp = rng.uniform(np.min(self.model0.vp.data), np.max(self.model0.vp.data), size=self.model0.vp.data.shape)
            
            # Smooth transition from base velocity to random velocity across the boundary zone
            w = damp_normalized[non_zero_damp]
            self.model0.vp.data[non_zero_damp] = (1.0 - w) * self.model0.vp.data[non_zero_damp] + w * rand_damp[non_zero_damp]
            self.model.vp.data[non_zero_damp] = self.model0.vp.data[non_zero_damp]
        
            print("Shots shape: ", self.shots.shape)
            print("nt: ", self.geometry.nt)
            print("dt: ", self.geometry.dt)
            print(type(self.geometry.src)) # RickerSource

            if preview:
                try:
                    plt.style.use(["science", "no-latex"])
                except (OSError, ValueError):
                    pass
                plt.rcParams["figure.figsize"] = (10, 5)
                plt.rcParams["figure.dpi"] = 150
                plt.rcParams["savefig.dpi"] = 150
                plt.rcParams["axes.grid"] = False
                plt.rcParams["xtick.direction"] = "out"
                plt.rcParams["ytick.direction"] = "out"
                plt.rcParams["xtick.top"] = True
                plt.rcParams["ytick.right"] = True

                fig = plt.figure(figsize=(10, 5), dpi=150)
                plt.imshow(self.model0.vp.data.T, aspect="auto", cmap=cmap)
                plt.title("Damping Layer (self.model.damp)")
                plt.colorbar(label="Damping value")
                plt.tight_layout()
                if cli:
                    plt.savefig("damp_preview.png", dpi=150)
                    subprocess.run(["chafa", "damp_preview.png"], check=False)
                    time.sleep(0.5)
                    if os.path.exists("damp_preview.png"):
                        os.remove("damp_preview.png")
                else:
                    plt.show(block=True)
                plt.close(fig)
            # sys.exit()
            us, vs = [], []
            individual_images = {} if return_individual else None

            if source_indices is None:
                source_iter = list(range(self.n_sources))
            else:
                source_iter = [idx for idx in source_indices if 0 <= idx < self.n_sources]

            image = Function(name="image", grid=self.model.grid)
            operator = self._imaging_operator(self.model, image, save_wavefield=save_wavefield)
            self.t_weight.data[:] = weights

            prev_image_data = np.zeros_like(image.data) if return_individual else None

            for i in tqdm(source_iter, desc="Source", total=len(source_iter)):
                self.geometry.src_positions[0, :] = self.sources[i, :]
                self.geometry.src.coordinates.data[0, :] = self.sources[i, :]
                self.source.coordinates.data[0, :] = self.sources[i, :]

                current_recs = self.receivers[i] if self.receivers.ndim == 3 else self.receivers
                self.geometry.rec.coordinates.data[:, :] = current_recs
                self.residual_source.coordinates.data[:, :] = current_recs

                _, u0, _ = self.solver.forward(src=self.source, vp=self.model0.vp, save=None, dt=self.geometry.dt)
               
                if save_wavefield:
                    v = TimeFunction(name="v", grid=self.model.grid, time_order=self.time_order, space_order=self.space_order, save=self.geometry.nt)
                else:
                    v = TimeFunction(name="v", grid=self.model.grid, time_order=self.time_order, space_order=self.space_order, save=None)

                operator(u=u0, v=v, vp=self.model0.vp, dt=self.geometry.dt, residual=self.shots[i] * weights[:, None])

                if return_individual:
                    curr_data = image.data.copy()
                    individual_images[i] = curr_data - prev_image_data
                    prev_image_data = curr_data

                if save_wavefield:
                    us.append(u0.data.copy()[::save_each])
                    vs.append(v.data.copy()[::save_each])

            self.us = np.array(us)
            self.vs = np.array(vs)
            self.image = image.data
            try:
                from shotgen.pylogger import get_logger, log_array_stats
                rtm_logger = get_logger("shotgen.migration.rtm")
                log_array_stats(rtm_logger, "migrated_image", self.image)
            except ImportError:
                pass
            if return_individual:
                return self.image, individual_images
            return self.image
        else:
            shots, us, vs = [], [], []
            image = Function(name="image", grid=self.model.grid)
            operator = self._imaging_operator(self.model, image, save_wavefield=save_wavefield)
            self.t_weight.data[:] = weights

            for i in tqdm(range(self.n_sources), desc="Source", total=self.n_sources):
                self.geometry.src_positions[0, :] = self.sources[i, :]
                self.geometry.src.coordinates.data[0, :] = self.sources[i, :]
                self.source.coordinates.data[0, :] = self.sources[i, :]

                true_d, _, _ = self.solver.forward(vp=self.model.vp, dt=self.geometry.dt)
                smooth_d, u0_ricker, _ = self.solver.forward(vp=self.model0.vp, save=None, dt=self.geometry.dt)
                if self.source_wavelet_mode == "ricker":
                    u0 = u0_ricker
                else:
                    _, u0, _ = self.solver.forward(src=self.source, vp=self.model0.vp, save=None, dt=self.geometry.dt)

                if save_wavefield:
                    v = TimeFunction(name="v", grid=self.model.grid, time_order=self.time_order, space_order=self.space_order, save=self.geometry.nt)
                else:
                    v = TimeFunction(name="v", grid=self.model.grid, time_order=self.time_order, space_order=self.space_order, save=None)

                residual = (smooth_d.data - true_d.data) * weights[:, None]
                shots.append(residual)
                operator(u=u0, v=v, vp=self.model0.vp, dt=self.geometry.dt, residual=residual)

                if save_wavefield:
                    us.append(u0.data.copy()[::save_each])
                    vs.append(v.data.copy()[::save_each])

            self.shots = np.array(shots)
            self.us = np.array(us)
            self.vs = np.array(vs)
            self.image = image.data
            try:
                from shotgen.pylogger import get_logger, log_array_stats
                rtm_logger = get_logger("shotgen.migration.rtm")
                log_array_stats(rtm_logger, "migrated_image", self.image)
            except ImportError:
                pass
            return self.image

    def _imaging_operator(self, model, image, save_wavefield=False):
        if save_wavefield:
            v = TimeFunction(name="v", grid=model.grid, time_order=self.time_order, space_order=self.space_order, save=self.geometry.nt)
        else:
            v = TimeFunction(name="v", grid=model.grid, time_order=self.time_order, space_order=self.space_order, save=None)

        u = TimeFunction(name="u", grid=model.grid, time_order=self.time_order, space_order=self.space_order, save=None) 
        eqn_u = model.m * u.dt2 - u.laplace
        stencil_u = Eq(u.backward, solve(eqn_u, u.backward))

        eqn_v = model.m * v.dt2 - v.laplace #+ model.damp * v.dt.T
        stencil_v = Eq(v.backward, solve(eqn_v, v.backward))
        dt = model.grid.stepping_dim.spacing

        self.source = self._rtm_source
        src_sub = self.source.inject(
            field=u.backward,
            expr=-self.source * dt**2 / model.m
        )

        self.residual_source = PointSource(name="residual", grid=model.grid, time_range=self.geometry.time_axis, coordinates=self.geometry.rec_positions)
        res_term = self.residual_source.inject(
            field=v.backward,
            expr=self.residual_source * dt**2 / model.m
        )
        self.t_weight = Function(name="t_weight", grid=model.grid, dimensions=(model.grid.time_dim,), shape=(self.geometry.nt,))
        image_update = Eq(image, image + self.t_weight * u * v)

        return Operator([stencil_u, stencil_v] + src_sub + res_term + [image_update], subs=model.spacing_map)

    @property
    def src(self):
        return self.source_wavelet
