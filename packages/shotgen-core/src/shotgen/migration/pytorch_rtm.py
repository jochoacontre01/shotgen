import os
import warnings

import numpy as np
from tqdm import tqdm

from shotgen.migration.kirchhoff import load_dataset_dir
from shotgen.pylogger import get_logger, log_array_stats

logger = get_logger("shotgen.migration.pytorch_rtm")


class ReverseTimeMigrationGPU:
    """
    PyTorch/Deepwave-based Reverse Time Migration (RTM).
    Automatically runs on CUDA if available, otherwise falls back cleanly to CPU.
    """

    def __init__(
        self,
        shot_record=None,
        velocity_model=None,
        dataset_dir=None,
        sources=None,
        receivers=None,
        wavelet=None,
        f0=None,
        time=None,
        device="auto",
    ):
        if dataset_dir is not None:
            velocity_model, sources, receivers, shot_record, time, f0, dx, dz = load_dataset_dir(
                dataset_dir, require_f0=True, provided_f0=f0
            )
            self.dx = dx
            self.dz = dz
            meta_path = os.path.join(dataset_dir, "metadata.h5")
            if os.path.exists(meta_path) and wavelet is None:
                import h5py
                with h5py.File(meta_path, "r") as f:
                    if "wavelet" in f:
                        wavelet = f["wavelet"][()]
            # Convert physical coordinates (meters) to grid indices for Deepwave
            nx, nz = velocity_model.shape
            sources = np.column_stack((
                np.clip(np.round(sources[:, 0] / dx), 0, nx - 1),
                np.clip(np.round(sources[:, 1] / dz), 0, nz - 1),
            )).astype(np.int64)
            receivers = np.stack((
                np.clip(np.round(receivers[..., 0] / dx), 0, nx - 1),
                np.clip(np.round(receivers[..., 1] / dz), 0, nz - 1),
            ), axis=-1).astype(np.int64)
        else:
            self.dx = 1.0
            self.dz = 1.0

        self.shot_record = shot_record
        self.velocity_model = velocity_model
        self.sources = sources
        self.receivers = receivers
        self.f0 = float(f0) if f0 is not None else f0
        self.time = time
        self.dt = float(time[1] - time[0])
        self.nshots = self.shot_record.shape[0]
        self.nreceivers = self.receivers.shape[1] if self.receivers.ndim == 3 else len(self.receivers)

        nt = self.shot_record.shape[-1]
        if wavelet is not None:
            wavelet = np.asarray(wavelet, dtype=np.float32).reshape(-1)
            if len(wavelet) != nt:
                x_old = np.linspace(0.0, 1.0, len(wavelet))
                x_new = np.linspace(0.0, 1.0, nt)
                wavelet = np.interp(x_new, x_old, wavelet).astype(np.float32)
        self.wavelet = wavelet

        log_array_stats(logger, "velocity_model", self.velocity_model)
        log_array_stats(logger, "shot_record", self.shot_record)
        log_array_stats(logger, "sources", self.sources)
        log_array_stats(logger, "receivers", self.receivers)
        if self.wavelet is not None:
            log_array_stats(logger, "wavelet", self.wavelet)

        import torch
        if device is None or str(device).lower() == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif str(device).lower() in ("cuda", "gpu"):
            if torch.cuda.is_available():
                self.device = "cuda"
            else:
                warnings.warn(
                    "device='cuda' was requested for ReverseTimeMigrationGPU, but PyTorch CUDA is not available. "
                    "Falling back to CPU execution.",
                    category=UserWarning,
                )
                self.device = "cpu"
        elif str(device).lower() == "cpu":
            self.device = "cpu"
        else:
            raise ValueError(f"Invalid device '{device}'. Expected 'auto', 'cpu', or 'cuda'.")

        self.acquisition_params = self.set_acquisition_params()

    def set_acquisition_params(self):
        import torch
        nsource_per_shot = 1
        source_locations = torch.from_numpy(self.sources[:, np.newaxis, :]).long().to(self.device)
        if self.receivers.ndim == 3:
            receiver_locations = torch.from_numpy(self.receivers).long().to(self.device)
        else:
            receiver_locations = torch.from_numpy(self.receivers).unsqueeze(0).expand(self.nshots, -1, -1).long().to(self.device)

        source_amplitudes = (
            torch.from_numpy(self.wavelet).float().repeat(self.nshots, nsource_per_shot, 1).to(self.device)
        )

        init_velocity_model = torch.from_numpy(self.velocity_model).float().to(self.device)

        self.acquisition_params = {
            "source_locations": source_locations,
            "receiver_locations": receiver_locations,
            "source_amplitudes": source_amplitudes,
            "init_velocity_model": init_velocity_model
        }

        return self.acquisition_params

    def run(self, epochs=3):
        import torch
        from deepwave import scalar_born
        if self.acquisition_params is None:
            raise ValueError("Acquisition params have not been set")

        scatter = torch.zeros_like(self.acquisition_params["init_velocity_model"])
        scatter.requires_grad_()
        optimizer = torch.optim.LBFGS([scatter])
        loss_fn = torch.nn.MSELoss()

        observed = torch.from_numpy(self.shot_record).float().to(self.device)
        for _ in tqdm(range(epochs), desc="Epoch", total=epochs):
            def closure():
                optimizer.zero_grad()
                out = scalar_born(
                    self.acquisition_params["init_velocity_model"], scatter, self.dx, self.dt,
                    source_amplitudes=self.acquisition_params["source_amplitudes"],
                    source_locations=self.acquisition_params["source_locations"],
                    receiver_locations=self.acquisition_params["receiver_locations"],
                    pml_freq=self.f0,
                )
                loss = 1e6 * loss_fn(out[-1], observed)
                loss.backward()
                return loss.item()
            optimizer.step(closure)

        scatter_arr = scatter.detach().cpu().numpy()
        log_array_stats(logger, "migrated_scatter", scatter_arr)
        return scatter_arr
