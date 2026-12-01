"""Checkpoint discovery and loading, shared by app.py, predict.py and evaluate.py.

A checkpoint can live in two places:

  1. ``models/best_<fusion>_model.pt``  -- the hand-picked production weights
     shipped with a release (not committed to git because of file size).
  2. ``outputs/run_<timestamp>/best_model.pt`` -- whatever ``train.py`` wrote,
     with the fusion mode and validation IoU stored inside the checkpoint.

``find_checkpoint`` checks (1) first and then picks the best matching run from
(2) by validation IoU, so no script has to hard-code run folder names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from src import config
from src.model import SiameseUNet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "outputs"

VALID_FUSIONS = ("concat", "diff", "diff_cat")


def model_filename(fusion: str) -> str:
    """``diff_cat`` -> ``best_diffcat_model.pt`` (the naming used in models/)."""
    tag = "diffcat" if fusion == "diff_cat" else fusion
    return f"best_{tag}_model.pt"


def _unpack(obj):
    """Return (state_dict, meta) from a checkpoint dict or a raw state_dict."""
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        return obj["model"], obj
    if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        return obj["state_dict"], obj
    return obj, {}


def candidate_checkpoints(fusion: str) -> list:
    """All plausible weight files for `fusion`, best guess first.

    Order: models/best_<fusion>_model.pt, then any other .pt in models/, then
    every outputs/run_*/ checkpoint (best_model.pt and best_model_inference.pt),
    newest run first. Whether a file really belongs to `fusion` is decided by
    loading it, so older local runs with a different layout still work.
    """
    found = []
    named = MODELS_DIR / model_filename(fusion)
    if named.exists():
        found.append(named)
    if MODELS_DIR.is_dir():
        found += [p for p in sorted(MODELS_DIR.glob("*.pt")) if p not in found
                  and ("diffcat" in p.name.lower()) == (fusion == "diff_cat")]
    if RUNS_DIR.is_dir():
        for run in sorted(RUNS_DIR.glob("run_*"), reverse=True):
            for name in ("best_model.pt", "best_model_inference.pt"):
                if (run / name).exists():
                    found.append(run / name)
    return found


def _try_load(path: Path, fusion: str, device):
    obj = torch.load(path, map_location=device, weights_only=False)
    state, meta = _unpack(obj)
    cfg = meta.get("config") or {}
    saved = cfg.get("fusion")
    if saved is not None and str(saved) != fusion and path.parent != MODELS_DIR:
        raise ValueError(f"checkpoint is for fusion={saved}")
    base = int(cfg.get("base_channels", cfg.get("base-channels", config.BASE_CHANNELS)))
    model = SiameseUNet(in_ch=config.IN_CHANNELS, base=base, fusion=fusion).to(device).eval()
    model.load_state_dict(state)  # strict: wrong fusion/size raises
    return model


def find_checkpoint(fusion: str) -> Optional[Path]:
    """Path of the first candidate checkpoint for `fusion`, or None."""
    cands = candidate_checkpoints(fusion)
    return cands[0] if cands else None


def load_model(fusion: str, device: torch.device) -> SiameseUNet:
    """Load the first working checkpoint for `fusion` in eval mode."""
    cands = candidate_checkpoints(fusion)
    errors = []
    for path in cands:
        try:
            model = _try_load(path, fusion, device)
            model.loaded_from = str(path)
            return model
        except Exception as e:  # try the next candidate
            errors.append(f"{path}: {str(e).splitlines()[0][:150]}")
    detail = "\n  ".join(errors) if errors else "no weight files found"
    raise FileNotFoundError(
        f"No usable checkpoint for fusion='{fusion}'.\n"
        f"  Looked in  : {MODELS_DIR} and {RUNS_DIR}/run_*/\n  {detail}\n"
        f"  Fix: copy {model_filename(fusion)} into models/ (or run train.py --fusion {fusion})."
    )
