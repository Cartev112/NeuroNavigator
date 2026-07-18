from pathlib import Path

import numpy as np

from neurostate.embeddings.stitch import StitchedTrajectory
from neurostate.embeddings.storage import open_trajectory, write_trajectory


def test_trajectory_zarr_contract(tmp_path: Path) -> None:
    count = 40
    trajectory = StitchedTrajectory(
        latent=np.ones((count, 384), dtype=np.float32),
        overlap_weights=np.ones(count, dtype=np.float32),
        patch_timestamps=np.arange(count, dtype=np.float64) * 40 / 256,
        quality_scores=np.ones(count, dtype=np.float32),
        local_rms_uv=np.ones(count, dtype=np.float32),
        local_line_length_uv=np.ones(count, dtype=np.float32),
    )
    path = write_trajectory(
        tmp_path / "trajectory.zarr",
        trajectory,
        recording_id="synthetic",
        source_sampling_rate=256,
    )
    group = open_trajectory(path)
    assert group["latent_final"].shape == (count, 384)
    assert group["latent_final"].dtype == np.dtype("float16")
    assert set(group.array_keys()) == {
        "latent_final",
        "local_line_length_uv",
        "local_rms_uv",
        "overlap_weights",
        "patch_timestamps",
        "quality_scores",
    }
    assert group.attrs["latent_samples_per_second"] == 6.4

