"""Central configuration for the LEVIR-CD change-detection project.

Every tunable knob lives here (or is overridable from the command line in
train.py / evaluate.py). Paths are relative to the project root
(the directory that contains the `src/` folder).
"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
LOGS_DIR = OUTPUT_DIR / "logs"


KAGGLE_DATASET = "mdrifaturrahman33/levir-cd-change-detection"


KAGGLEHUB_CACHE = Path(
    os.environ.get("KAGGLEHUB_CACHE", str(PROJECT_ROOT / ".kagglehub_cache"))
)


SEED = 42


TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


RESPECT_OFFICIAL_SPLITS = True


IMAGE_SIZE = 256
MAX_MASKS_FOR_STATS = 300


IN_CHANNELS = 3
BASE_CHANNELS = 32


BATCH_SIZE = 16
NUM_WORKERS = 0
EPOCHS = 60
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BCE_WEIGHT = 0.5
DICE_WEIGHT = 0.5


USE_AUTO_POS_WEIGHT = True
MAX_POS_WEIGHT = 10.0
FUSION_MODE = "diff_cat"
EARLY_STOP_PATIENCE = 15
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_FACTOR = 0.5
USE_AMP = True
GRAD_CLIP = 1.0


THRESHOLD = 0.5
NUM_VIS_SAMPLES = 6


AUG_HFLIP = True
AUG_VFLIP = True
AUG_ROT90 = True


def ensure_dirs() -> None:
    """Create the standard output folders if missing."""
    for d in (OUTPUT_DIR, FIGURES_DIR, CHECKPOINTS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def as_dict() -> dict:
    """All config values as a plain dict (for saving with a run)."""
    return {
        "kaggle_dataset": KAGGLE_DATASET,
        "seed": SEED,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "image_size": IMAGE_SIZE,
        "in_channels": IN_CHANNELS,
        "base_channels": BASE_CHANNELS,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "bce_weight": BCE_WEIGHT,
        "dice_weight": DICE_WEIGHT,
        "early_stop_patience": EARLY_STOP_PATIENCE,
        "lr_scheduler_patience": LR_SCHEDULER_PATIENCE,
        "lr_scheduler_factor": LR_SCHEDULER_FACTOR,
        "use_amp": USE_AMP,
        "grad_clip": GRAD_CLIP,
        "threshold": THRESHOLD,
        "aug": {
            "hflip": AUG_HFLIP,
            "vflip": AUG_VFLIP,
            "rot90": AUG_ROT90,
        },
    }
