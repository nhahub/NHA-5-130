# Trained weights

This folder holds the two production checkpoints the web studio and the CLI
load at start-up:

| File | Model | Size |
|---|---|---|
| `best_concat_model.pt` | Siamese U-Net, channel-concatenation fusion (baseline) | ~35 MB |
| `best_diffcat_model.pt` | Siamese U-Net, Diff-Cat fusion `[A, B, |A - B|]` (SOTA) | ~40 MB |

They are **not committed to git** because each file is over GitHub's 25 MB web
upload limit. Get them in one of two ways:

1. **Copy them from the machine the training ran on** into this folder, keeping
   the file names above.
2. **Retrain** them (a GPU is recommended, a CPU run also works, just slower):

   ```bash
   python train.py --fusion concat    --epochs 60
   python train.py --fusion diff_cat  --epochs 60
   ```

   `train.py` writes `outputs/run_<timestamp>/best_model.pt`. The loader in
   `src/checkpoints.py` picks the best matching run automatically, so a copy in
   `models/` is optional, not required.

Without either one, the web studio still starts and the documentation tab
works, but `POST /api/predict` returns an error explaining that no weights are
loaded.
