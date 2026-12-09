"""Shared constants for the SitCom simulation pipeline."""

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_ROOT = (
    Path(os.environ.get("SITCOM_DATA_ROOT", _REPO_ROOT / "data")).expanduser().resolve()
)
_SIM_DATA = Path(__file__).resolve().parent / "data"


IR_ROOT = _DATA_ROOT / "ir"


SCENE_DATA_ROOT = _SIM_DATA
NOISE_ROOT = _SIM_DATA / "noise"


ANCHOR_ROOT = (
    Path(os.environ.get("SITCOM_ANCHOR_ROOT", _SIM_DATA / "mp3d_position"))
    .expanduser()
    .resolve()
)


SAMPLE_RATE = 24000


IR_MAX_DURATION = 0.5
IR_MAX_SAMPLES = int(SAMPLE_RATE * IR_MAX_DURATION)


NUM_NOISES = 5
NUM_RENDERS = 5

NOISE_IDS = [f"N{i}" for i in range(NUM_NOISES)]


HATS_TORSO_OFFSET = [-0.00346, 0.25842, 0.0]


MOUTH_OFFSET = [0.090, -0.058, 0.0]
