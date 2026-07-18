"""Central storage paths; large and generated files default to D:."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_STORAGE_ROOT = Path(os.environ.get("NEUROSTATE_STORAGE_ROOT", r"D:\NeuroNavigator"))
ARTIFACT_ROOT = DEFAULT_STORAGE_ROOT / "artifacts"
DATA_ROOT = DEFAULT_STORAGE_ROOT / "data"

