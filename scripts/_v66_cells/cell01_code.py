# =============================================================================
# CELL 1 - configuration
# =============================================================================
# Everything that defines a run lives here. Values marked (v3.3.1) are copied
# from log/log_model_v3.3.1_20261014_151954.txt, i.e. from the run that produced
# models_v3.3.1/best_aksara_jawa_v3.3.1.pth.
# =============================================================================
import json
import math
import os
import pickle
import random
import time
import unicodedata
from pathlib import Path

import numpy as np

NB_ROOT = Path.cwd()
if not (NB_ROOT / "data").exists():
    for candidate in [Path("/content/ocr-aksara"), Path("/kaggle/working"),
                      Path("/content/drive/MyDrive/ocr-aksara")]:
        if (candidate / "data").exists():
            NB_ROOT = candidate
            break
DATA_DIR = NB_ROOT / "data"

CONFIG = {
    # --- reproducibility -----------------------------------------------------
    "seed": 2026,              # real-split seed in v3.3.1
    "torch_seed": 2026,
    # --- data ----------------------------------------------------------------
    "synth_dataset": "javanese_synthetic_dataset_v2",   # v2 = what v3.3.1 used
    # Extra places to look for that folder. The first one that exists wins, so a
    # local fast copy is used when present and Kaggle/Colab fall through to their
    # own mounts. v3.3.1 read the synthetic set from this copy on the SSD.
    "synth_candidates": [
        r"C:\Users\ramap\fast_dataset\javanese_synthetic_dataset_v2",
        "/kaggle/input/javanese-synthetic-v2",
        "/content/data/javanese_synthetic_dataset_v2",
    ],
    "synth_in_train": 1.0,     # 1.0 = the whole synthetic set is training data
    "real_ratio_target": 0.40, # (v3.3.1) fraction of each mixed epoch that is real
    "train_frac": 0.75,        # 75/10/15, dibekukan di data/splits/
    "val_frac": 0.10,
    "test_frac": 0.15,
    # --- input geometry ------------------------------------------------------
    "image_height": 64,        # (v3.3.1)
    "image_width": 512,        # (v3.3.1)
    "batch_size": 64,          # (v3.3.1)
    # Loader processes. v3.3.1 used the engine's num_workers=0, which starves the
    # GPU on a busy machine (measured 2.8 s/step at 6-36% GPU). Workers only
    # overlap loading with compute: no change to the maths, the augmentation
    # distribution or the split.
    "num_workers": 0,
    "prefetch_factor": 2,
    # --- optimisation --------------------------------------------------------
    "cnn_lr": 2e-5,            # (v3.3.1) differential LR: CNN backbone
    "head_lr": 3e-4,           # (v3.3.1) differential LR: BiLSTM + linear head
    "baseline_lr": 3e-4,       # from-scratch net needs one usable LR everywhere
    "weight_decay": 1e-4,      # (v3.3.1)
    "scheduler_factor": 0.5,   # (v3.3.1) ReduceLROnPlateau
    "scheduler_patience": 3,   # (v3.3.1)
    "min_lr": 1e-7,            # (v3.3.1)
    # --- run length ----------------------------------------------------------
    "max_epochs": 14,          # v3.3.1 pinned its best at epoch 17
    "early_stop_patience": 10, # (v3.3.1)
    # --- quick smoke test ----------------------------------------------------
    # True shrinks every loader and runs 1 epoch, only to prove the notebook
    # executes. Never quote numbers from a QUICK_TEST run.
    "max_steps_per_epoch": 0,  # 0 = the whole epoch; >0 stops early (timing checks)
    "QUICK_TEST": False,
    "quick_synth": 512,
    "quick_real": 64,
    "quick_epochs": 1,
}

OUT_DIR = NB_ROOT / "inferences" / "notebook_v6_4"
CKPT_DIR = NB_ROOT / "models" / "models_v6_4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
os.environ.setdefault("PYTHONHASHSEED", str(CONFIG["seed"]))
# One BLAS/OpenMP thread per process. The dataloader workers inherit this, so with
# 8 workers the machine sees 8 single-threaded loaders instead of 8 x 6 threads
# fighting over 12 cores - that thrash was what starved the GPU.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
# The engine draws a tqdm bar per batch. Rendering it through a redirected
# console blocked the loader: measured Data Fetch 30.7 s vs 1.3 s per 100 steps
# (0.31 s vs 0.013 s per step), which starved the GPU. ProgressLoader below
# prints one line every 200 steps instead.
os.environ["TQDM_DISABLE"] = "1"
# The embedded engine modules read their root from here.
os.environ["NB_ROOT"] = str(NB_ROOT)

print("NB_ROOT  :", NB_ROOT)
print("DATA_DIR :", DATA_DIR)
print("CONFIG   :", json.dumps({k: v for k, v in CONFIG.items()
                               if not k.startswith("quick_")}, indent=2))