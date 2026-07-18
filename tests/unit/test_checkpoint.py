from pathlib import Path

import pytest

from neurostate.models.checkpoint import verify_checkpoint


def test_checkpoint_hash_rejects_modified_file(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.safetensors"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checkpoint(path, expected_sha256="0" * 64)


def test_checkpoint_hash_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"download_weights\.py"):
        verify_checkpoint(tmp_path / "missing.safetensors")
