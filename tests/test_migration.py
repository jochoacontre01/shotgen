import numpy as np
import pytest
from shotgen.migration import KirchhoffMigration, ReverseTimeMigration
from shotgen.sampleshot import ShotRecord, load_marmousi


@pytest.fixture(scope="module")
def small_migration_dataset(tmp_path_factory):
    """Generates a small dataset using a sliced Marmousi model and ShotRecord."""
    # Create a unique temporary directory for this module's run
    dataset_dir = tmp_path_factory.mktemp("test_migration_dataset")
    
    # 1. Load Marmousi model and slice it to be small
    vp_full, _ = load_marmousi()
    
    # Slice a small segment of Marmousi
    # Shape nx = 60, nz = 40, spacing = 10m
    dx_val = 10.0
    vp = vp_full[3000:3600:int(dx_val), 250:650:int(dx_val)]
    nx, nz = vp.shape
    
    # 2. Configure a small acquisition geometry
    # We want a small number of sources (2) and receivers (6)
    # The source and receiver origins should fit well within the model
    shot_rec = ShotRecord(
        nx=nx,
        nz=nz,
        dx=dx_val,
        dz=dx_val,
        n_sources=2,
        n_receivers=6,
        f0=30.0,
        src_origin=(100.0, 20.0),
        rec_origin=(100.0, 20.0),
        group_offset=40.0,  # 6 receivers * 40m = 240m span
        shot_offset=100.0,  # 2 sources * 100m = 200m span
        gather="common shot",
        smooth=5,
        snr=10,
        fd_order=4,         # Space order 4
        n_damping=20,
        engine="pylops"
    )
    
    shot_rec.set_model(vp)
    
    # Run simulation for a short time (e.g. 150 ms)
    shot_rec.run(ms=150)
    
    # Save the generated shot to the temporary directory
    shot_rec.save_shot(str(dataset_dir))
    
    return str(dataset_dir)


def test_kirchhoff_migration_success(small_migration_dataset):
    """Tests if KirchhoffMigration successfully processes the generated dataset directly

    from the directory and yields a non-empty image matching the model dimensions.
    """
    # Initialize the Kirchhoff PSDM migrator directly using the dataset directory
    migrator = KirchhoffMigration(
        dataset_dir=small_migration_dataset
    )
    
    # Verify properties loaded successfully
    assert migrator.vp is not None
    assert migrator.shots is not None
    assert migrator.time is not None
    
    # Verify migrator.model exists and matches expected properties
    assert migrator.model is not None
    assert migrator.model.shape == migrator.vp.shape
    assert migrator.model.origin == (0.0, 0.0)
    
    # Run the Kirchhoff migration
    image = migrator.run()
    
    # 1. Output is not None and matches shape of velocity model
    assert image is not None
    assert image.shape == migrator.vp.shape
    
    # 2. Image is non-empty (has non-zero values due to reflections)
    assert np.any(image != 0.0)
    assert not np.all(np.isnan(image))
    
    # Verify some quantitative non-emptiness
    print(f"Kirchhoff Image shape: {image.shape}, min: {image.min()}, max: {image.max()}")
    assert np.max(np.abs(image)) > 1e-12


def test_rtm_migration_success(small_migration_dataset):
    """Tests if ReverseTimeMigration successfully processes the generated dataset directly

    from the directory and yields a non-empty image matching the model dimensions after cropping.
    """
    nbl = 10
    
    # Initialize ReverseTimeMigration directly using the dataset directory
    rtm = ReverseTimeMigration(
        dataset_dir=small_migration_dataset,
        nbl=nbl,
        smooth_sigma=3.0,
        space_order=2, # Fast order for testing
        device="cpu",
    )
    
    # Verify properties loaded successfully
    assert rtm.vp is not None
    assert rtm.shots is not None
    
    # Run Reverse Time Migration (alignment is handled internally in the class now)
    migrated_image = rtm.run(save_wavefield=False)
    
    # 1. Output image is not None
    assert migrated_image is not None
    
    # 2. Crop boundary layers (nbl) to compare shape
    plotted_image = migrated_image[nbl:-nbl, nbl:-nbl]
    assert plotted_image.shape == rtm.vp.shape
    
    # 3. Image is non-empty (has non-zero values due to reflections)
    assert np.any(plotted_image != 0.0)
    assert not np.all(np.isnan(plotted_image))
    
    # Validate non-emptiness
    print(f"RTM Image shape: {plotted_image.shape}, min: {plotted_image.min()}, max: {plotted_image.max()}")
    assert np.max(np.abs(plotted_image)) > 1e-12


def test_spatial_boundary_enforcement():
    """Asserts that ShotRecord raises a ValueError when given geometry

    that falls outside the model bounds.
    """
    # 1. Source falls outside bounds (x coordinate exceeds nx * dx)
    with pytest.raises(ValueError, match="Source coordinate X is outside model bounds"):
        ShotRecord(
            nx=50, nz=40, dx=10.0, dz=10.0,
            n_receivers=5, n_sources=1,
            src_origin=(600.0, 20.0),  # Max valid x is 50 * 10 = 500
            origin=(0, 0),
            engine="pylops"
        )

    # 2. Receiver falls outside bounds (z coordinate exceeds nz * dz)
    with pytest.raises(ValueError, match="Receiver coordinate Z is outside model bounds"):
        ShotRecord(
            nx=50, nz=40, dx=10.0, dz=10.0,
            n_receivers=5, n_sources=1,
            rec_origin=(10.0, 500.0),  # Max valid z is 40 * 10 = 400
            origin=(0, 0),
            engine="pylops"
        )


def test_rtm_source_coordinates_updating(small_migration_dataset):
    """Verifies that the RTM loop correctly updates the underlying Devito

    geometry.src.coordinates.data buffer with the moving source locations.
    """
    nbl = 10
    rtm = ReverseTimeMigration(
        dataset_dir=small_migration_dataset,
        nbl=nbl,
        smooth_sigma=3.0,
        space_order=2,
        device="cpu",
    )
    
    original_forward = rtm.solver.forward
    recorded_coords = []
    
    def dummy_forward(*args, **kwargs):
        # Record the current source coordinates from the Devito geometry object
        current_coord = rtm.geometry.src.coordinates.data.copy()
        recorded_coords.append(current_coord)
        return original_forward(*args, **kwargs)
        
    rtm.solver.forward = dummy_forward
    
    # Run the migration
    rtm.run(save_wavefield=False)
    
    # Check that we have recorded coordinates for each source
    assert len(recorded_coords) == rtm.n_sources
    for i in range(rtm.n_sources):
        # The coordinates in recorded_coords should match rtm.sources[i, :]
        assert np.allclose(recorded_coords[i][0], rtm.sources[i], atol=1e-3)


def test_kirchhoff_parallel_concurrency_and_equality():
    """Tests that KirchhoffMigration processes shots concurrently in parallel,

    reaching peak concurrency equal to number of shots (when n_jobs >= n_shots),
    and produces results numerically identical to sequential execution.
    """
    import threading
    import time

    import shotgen.migration.kirchhoff as km_module

    nx, nz = 100, 100
    vp = np.ones((nx, nz)) * 2000.0
    vp[:, 50:] = 2500.0

    n_sources = 4
    n_receivers = 8
    sources = np.zeros((n_sources, 2))
    sources[:, 0] = np.linspace(10, 90, n_sources)
    sources[:, 1] = 5.0

    receivers = np.zeros((n_sources, n_receivers, 2))
    for s in range(n_sources):
        receivers[s, :, 0] = np.linspace(5, 95, n_receivers)
        receivers[s, :, 1] = 5.0

    time_axis = np.linspace(0, 0.5, 400)
    shots = np.random.randn(n_sources, n_receivers, 400)

    migrator = KirchhoffMigration(
        vp=vp, sources=sources, receivers=receivers, shots=shots, time=time_axis, spacing=(10.0, 10.0), n_jobs=4
    )

    # 1. Run sequential
    img_seq = migrator.run(n_jobs=1, show_progress=False)

    # 2. Run parallel with concurrency tracking
    active_count = 0
    max_concurrent = 0
    lock = threading.Lock()

    original_process = km_module._process_single_shot

    def tracked_process(*args, **kwargs):
        nonlocal active_count, max_concurrent
        with lock:
            active_count += 1
            max_concurrent = max(max_concurrent, active_count)
        time.sleep(0.02)  # brief pause to ensure overlap across threads
        try:
            return original_process(*args, **kwargs)
        finally:
            with lock:
                active_count -= 1

    km_module._process_single_shot = tracked_process

    try:
        img_par = migrator.run(n_jobs=4, show_progress=False)
    finally:
        km_module._process_single_shot = original_process

    # Verify concurrency was at least n_sources (4 shots running simultaneously)
    assert max_concurrent == n_sources, f"Expected {n_sources} concurrent jobs, got {max_concurrent}"

    # Verify numerical identity
    assert np.allclose(img_seq, img_par, rtol=1e-5, atol=1e-8)


def test_kirchhoff_parallel_benchmark_speedup():
    """Benchmarks KirchhoffMigration runtime to ensure parallel execution

    is faster than sequential execution.
    """
    import time

    nx, nz = 250, 250
    vp = np.ones((nx, nz)) * 2000.0
    vp[:, 125:] = 2500.0

    n_sources = 16
    n_receivers = 20
    sources = np.zeros((n_sources, 2))
    sources[:, 0] = np.linspace(10, 240, n_sources)
    sources[:, 1] = 5.0

    receivers = np.zeros((n_sources, n_receivers, 2))
    for s in range(n_sources):
        receivers[s, :, 0] = np.linspace(5, 245, n_receivers)
        receivers[s, :, 1] = 5.0

    time_axis = np.linspace(0, 0.8, 600)
    shots = np.random.randn(n_sources, n_receivers, 600)

    migrator = KirchhoffMigration(
        vp=vp, sources=sources, receivers=receivers, shots=shots, time=time_axis, spacing=(10.0, 10.0), n_jobs=-1
    )

    t0 = time.time()
    img_seq = migrator.run(n_jobs=1, show_progress=False)
    t_seq = time.time() - t0

    t0 = time.time()
    img_par = migrator.run(n_jobs=-1, show_progress=False)
    t_par = time.time() - t0

    print(f"\n[Benchmark] Sequential: {t_seq:.4f} s | Parallel: {t_par:.4f} s | Speedup: {t_seq/t_par:.2f}x")
    assert t_par < t_seq, f"Parallel execution ({t_par:.4f} s) was not faster than sequential ({t_seq:.4f} s)"
    assert np.allclose(img_seq, img_par, rtol=1e-5, atol=1e-8)


def test_kirchhoff_flat_reflector_depth_alignment():
    """2D half-derivative filter aligns a flat reflector's migrated peak to its true depth."""
    nx, nz = 61, 40
    dx = dz = 10.0
    vp = np.full((nx, nz), 2000.0, dtype=np.float32)
    dt, nt = 0.002, 250
    time = np.arange(nt, dtype=np.float32) * dt
    f0, t0 = 25.0, 1.5 / 25.0

    tau = time - t0
    wavelet = ((1.0 - 2.0 * (np.pi * f0 * tau) ** 2) * np.exp(-((np.pi * f0 * tau) ** 2))).astype(np.float32)

    z_ref_idx = 22
    z_sr_idx = 2
    sources = np.array([[30.0, float(z_sr_idx)]], dtype=np.float32)
    rx_idx = np.linspace(10.0, 50.0, 41, dtype=np.float32)
    receivers = np.stack([rx_idx, np.full_like(rx_idx, float(z_sr_idx))], axis=-1)[None, :, :]

    shots = np.zeros((1, len(rx_idx), nt), dtype=np.float32)
    for ri, rx in enumerate(rx_idx):
        dist = np.sqrt(((rx - 30.0) * dx) ** 2 + (2.0 * (z_ref_idx - z_sr_idx) * dz) ** 2)
        t_shift = time - dist / 2000.0 - t0
        shots[0, ri] = (1.0 - 2.0 * (np.pi * f0 * t_shift) ** 2) * np.exp(-((np.pi * f0 * t_shift) ** 2))

    migrator = KirchhoffMigration(
        vp=vp, sources=sources, receivers=receivers, shots=shots, time=time, spacing=(dx, dz), n_jobs=1
    )
    migrator.src = wavelet
    migrator._wavelet_peak_delay()

    img = migrator.run(show_progress=False)
    z_peak = 15 + int(np.argmax(img[30, 15:30]))
    assert z_peak == z_ref_idx, f"Expected reflector peak at z={z_ref_idx}, got z={z_peak}"



