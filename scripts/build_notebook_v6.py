"""Build notebooks/notebook_v6.ipynb -- a self-contained reproduction of v3.3.1.

The engine code is not retyped: it is cut out of the real modules (train.py and
train_v3_3.py) with ast, so the notebook runs the exact functions that produced
v3.3.1. Only the split (80/5/15, grouped by text) and the baseline model are new,
both added on top of that engine.

    python scripts/build_notebook_v6.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
OUT = ROOT / "notebooks" / "notebook_v6.ipynb"


def strip_module(path: Path, drop=(), rename_root=False) -> str:
    """Return module source without the named top-level defs and the __main__ guard."""
    source = path.read_text(encoding="utf-8-sig")  # train.py ships a BOM
    tree = ast.parse(source)
    lines = source.splitlines()

    spans = []
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and name in drop:
            spans.append((node.lineno, node.end_lineno))
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) in drop for t in node.targets
        ):
            spans.append((node.lineno, node.end_lineno))
        if isinstance(node, ast.If) and "__main__" in ast.dump(node.test):
            spans.append((node.lineno, node.end_lineno))

    keep = [True] * (len(lines) + 1)
    for start, end in spans:
        for index in range(start, end + 1):
            keep[index] = False
    text = "\n".join(line for number, line in enumerate(lines, 1) if keep[number])

    if rename_root:
        # The engine becomes a real module, so it cannot read the notebook's
        # globals; the notebook exports its root through the environment.
        text = text.replace(
            "ROOT = Path(__file__).resolve().parent.parent",
            'ROOT = Path(os.environ.get("NB_ROOT", Path.cwd())).resolve()  '
            "# exported by the notebook",
        )
        if not any(line.startswith("import os") for line in text.splitlines()):
            text = "import os\n" + text
    return text.strip() + "\n"


BASE_ENGINE = strip_module(
    SCRIPTS / "train.py",
    drop={"parse_args", "prepare_synthetic_v2", "run_optuna", "main"},
    rename_root=True,
)
V33_ENGINE = strip_module(
    SCRIPTS / "train_v3_3.py",
    drop={"parse_args", "main"},
    rename_root=True,
)

import base64

TRAIN_B64 = base64.b64encode(BASE_ENGINE.encode('utf-8')).decode('ascii')
V33_B64 = base64.b64encode(V33_ENGINE.encode('utf-8')).decode('ascii')

CELLS: list[tuple[str, str]] = []


def markdown(text: str) -> None:
    CELLS.append(("markdown", text.strip() + "\n"))


def code(text: str) -> None:
    CELLS.append(("code", text.strip() + "\n"))


markdown(r"""
# Aksara Jawa OCR — `notebook_v6`

Line-level Javanese-script recognition: a **from-scratch CNN baseline** against a
**pretrained CRNN** (PARSeq, `baudm/parseq`), trained and evaluated under one
controlled split.

## What this notebook reproduces

The main model is the **exact v3.3.1 recipe**: the engine code below is cut
straight out of `scripts/train.py` and `scripts/train_v3_3.py` by
`scripts/build_notebook_v6.py`, so it is the same code that trained
`models_v3.3.1/best_aksara_jawa_v3.3.1.pth`, not a re-typing of it.

| | v3.3.1 (as trained) | this notebook |
|---|---|---|
| synthetic data | v2, 150k, 90/10 synth train/val | **same v2 set, all 150k in train** |
| real data | 1,032 lines, image-level shuffle, 85/15 | **text-level 80/5/15** |
| mixing | real oversampled to `real_ratio=0.4` | **same 0.4** |
| augmentation | `PADDED_SYNTH_TRANSFORM` / `PADDED_REAL_TRANSFORM` | **same objects** |
| model | stock PARSeq CRNN, full fine-tune | **same** |
| optimizer | AdamW, wd 1e-4, CNN 2e-5 / head 3e-4 | **same** |
| schedule | ReduceLROnPlateau(0.5, patience 3) | **same** |
| early stop | patience 10 on real-val CER | **same, now on val (5%)** |
| vocab | built from v2 labels + all real texts (112 chars) | **same builder** |
| warm start | from `models_v3.3` best | **not used** — starts from pretrained PARSeq only |

Two deliberate differences, both stated in the report:

1. **No warm start from v3.3.** v3.3.1 continued from `models_v3.3`. Here the main
   model starts from stock pretrained PARSeq weights, so numbers are *not* expected
   to match v3.3.1's 0.1585 exactly.
2. **Text-level split.** Splitting by image lets the same transcription appear in
   train and test, which flatters the score. Splitting on unique text strings keeps
   every transcription in exactly one split.
""")

code(r'''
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
    "train_frac": 0.80,        # text-level split of the real lines
    "val_frac": 0.05,
    "test_frac": 0.15,
    # --- input geometry ------------------------------------------------------
    "image_height": 64,        # (v3.3.1)
    "image_width": 512,        # (v3.3.1)
    "batch_size": 64,          # (v3.3.1)
    # Loader processes. v3.3.1 used the engine's num_workers=0, which starves the
    # GPU on a busy machine (measured 2.8 s/step at 6-36% GPU). Workers only
    # overlap loading with compute: no change to the maths, the augmentation
    # distribution or the split.
    "num_workers": 2,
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

OUT_DIR = NB_ROOT / "inferences" / "notebook_v6"
CKPT_DIR = NB_ROOT / "models" / "models_v6"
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
''')

code(r'''
# =============================================================================
# CELL 2 - dependencies
# =============================================================================
# Kaggle and Colab both ship a usable torch. The CRNN backbone comes from
# torch.hub, whose hubconf imports pytorch_lightning, timm and nltk, so those
# three have to be present even though this notebook never calls them directly.
# Locally (env `deeplearning`) everything is already installed and this cell
# prints "all present".
# =============================================================================
import importlib
import subprocess
import sys

REQUIRED = {
    "torch": "torch",
    "torchvision": "torchvision",
    "timm": "timm",
    "pytorch_lightning": "pytorch-lightning",
    "nltk": "nltk",
    "Levenshtein": "Levenshtein",
    "albumentations": "albumentations",
    "cv2": "opencv-python-headless",
    "pandas": "pandas",
    "datasets": "datasets",   # imported by the engine for the NusaAksara fallback
}

missing = []
for module_name, pip_name in REQUIRED.items():
    try:
        importlib.import_module(module_name)
    except Exception:
        missing.append(pip_name)

if missing and os.environ.get("AKSARA_SKIP_INSTALL"):
    print("missing but AKSARA_SKIP_INSTALL is set, not installing:", missing)
elif missing:
    print("installing:", missing)
    # Never fatal: a failed install must not kill a run whose packages are in fact
    # importable (this happened once when pip crashed mid-install).
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing],
                       check=True)
    except Exception as error:
        print("pip failed, continuing anyway:", error)
else:
    print("all present")

import torch

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CONFIG["torch_seed"])
torch.manual_seed(CONFIG["torch_seed"])
print("torch", torch.__version__, "| device", torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"))

try:
    import datasets  # for the NusaAksara download fallback in CELL 4
    print("datasets present")
except Exception:
    print("datasets missing (only needed when the real-data cache is absent)")
''')

code(f'''
# =============================================================================
# CELL 3 - the v3.3.1 engine, imported verbatim
# =============================================================================
# The two modules are cut out of the repository by scripts/build_notebook_v6.py
# and shipped here base64-encoded: the notebook stays self-contained on
# Kaggle/Colab, and no quoting inside the code can break the embedding.
# Readable copies live in scripts/train.py and scripts/train_v3_3.py. Do not
# edit the decoded files locally - rebuild the notebook from source instead.
# =============================================================================
import base64
import sys

ENGINE_DIR = OUT_DIR / "engine"
ENGINE_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PY_B64 = "{TRAIN_B64}"

TRAIN_V33_PY_B64 = "{V33_B64}"

(ENGINE_DIR / "train.py").write_text(
    base64.b64decode(TRAIN_PY_B64).decode("utf-8"), encoding="utf-8")
(ENGINE_DIR / "train_v3_3.py").write_text(
    base64.b64decode(TRAIN_V33_PY_B64).decode("utf-8"), encoding="utf-8")

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import train as base          # dataset, augmentations, model, train/eval loops
import train_v3_3 as v33      # mixed-epoch loader, optimiser, early stopping

base.VOCAB_SAVE_PATH = CKPT_DIR / "vocab_v6.json"
print("engine loaded from", ENGINE_DIR)
print("device:", base.device)
print("synthetic augmentation:", type(base.albu_transform).__name__,
      "| real augmentation:", type(v33.LIGHT_REAL_TRANSFORM).__name__)
''')

code(r'''
# =============================================================================
# CELL 4 - data
# =============================================================================
# Synthetic: v2, the exact set v3.3.1 trained on (150,000 lines).
# Real: the cache built by scripts/train.py (NusaAksara javanese split + the 216
# manually annotated lines). If the cache is missing (Colab/Kaggle), it is built
# by the same function v3.3.1 used, which downloads NusaAksara from the Hub.
# =============================================================================
import pandas as pd

# Fast copies first: the SSD copy reads ~7x faster than the data/ copy on this
# machine, and it is the one v3.3.1 trained from.
SYNTH_CANDIDATES = [Path(path) for path in CONFIG["synth_candidates"]]
SYNTH_CANDIDATES.append(DATA_DIR / CONFIG["synth_dataset"])
SYNTH_DIR = next((path for path in SYNTH_CANDIDATES
                  if (path / "labels.csv").exists()), None)
if SYNTH_DIR is None:
    raise SystemExit(
        "Synthetic dataset v2 not found. Looked in:\n  "
        + "\n  ".join(str(path) for path in SYNTH_CANDIDATES)
        + "\nAdd the folder holding labels.csv + images/ to "
          "CONFIG['synth_candidates']."
    )
SYNTH_CSV = SYNTH_DIR / "labels.csv"
SYNTH_IMG_DIR = SYNTH_DIR / "images"

if not SYNTH_CSV.exists():
    raise SystemExit(
        f"Missing synthetic dataset at {SYNTH_CSV}.\n"
        "Upload javanese_synthetic_dataset_v2 (labels.csv + images/) next to the\n"
        "notebook, or point DATA_DIR at it in CELL 1."
    )

frame = pd.read_csv(SYNTH_CSV, encoding="utf-8-sig")
synth_images = [str(SYNTH_IMG_DIR / name) for name in frame["filename"]]
synth_texts = frame["text"].astype(str).tolist()
print(f"synthetic v2: {len(synth_images)} lines from {SYNTH_DIR}")

# --- real data ---------------------------------------------------------------
base.REAL_CACHE_PATH = DATA_DIR / "real_javanese_cache.pkl"
base.MANUAL_DATASET_DIR = DATA_DIR / "manual_label_dataset_v1"
base.MANUAL_LABELS_PATH = base.MANUAL_DATASET_DIR / "labels.csv"
base.MANUAL_IMAGES_DIR = base.MANUAL_DATASET_DIR / "images"

real_images, real_texts = base.preload_real_dataset(rebuild=False)
manual_count = 0
if base.REAL_CACHE_PATH.exists():
    with open(base.REAL_CACHE_PATH, "rb") as file:
        manual_count = len(pickle.load(file).get("manual_files", []))
manual_flags = [index >= len(real_images) - manual_count
                for index in range(len(real_images))]
print(f"real lines: {len(real_images)} ({manual_count} manual, "
      f"{len(real_images) - manual_count} NusaAksara)")

# Dump the cached real lines to PNG once and pass paths from here on. A
# DataLoader worker has to receive the dataset by pickle; shipping 1,032 PIL
# images to every worker exhausted RAM and Windows killed the workers
# ("DataLoader worker exited unexpectedly"). Paths are a few kilobytes.
_FAST = Path("C:/Users/ramap/fast_dataset")
REAL_PNG_DIR = (_FAST / "real_lines_v6") if _FAST.exists() else (OUT_DIR / "real_lines")
REAL_PNG_DIR.mkdir(parents=True, exist_ok=True)
if not any(REAL_PNG_DIR.glob("line_*.png")):
    for index, image in enumerate(real_images):
        target = REAL_PNG_DIR / f"line_{index:05d}.png"
        if not target.exists():
            image.convert("L").save(target)
real_images = [str(REAL_PNG_DIR / f"line_{index:05d}.png")
               for index in range(len(real_images))]
print(f"real lines written as PNG: {REAL_PNG_DIR}")
''')

code(r'''
# =============================================================================
# CELL 5 - vocabulary, then the 80/5/15 split grouped by text
# =============================================================================
# Vocabulary: the same builder v3.3.1 called (v2 labels + every real text).
# Split: v3.3.1 shuffled *images*, which can put one transcription in both train
# and test. Here the unit is the unique transcription, so a text string lands in
# exactly one split. Deterministic: keys are sorted before the permutation.
# =============================================================================
char_to_idx, idx_to_char, num_classes = base.build_or_load_vocab(
    SYNTH_CSV, real_texts
)
print(f"vocab: {len(char_to_idx)} chars | {num_classes} classes "
      f"-> {base.VOCAB_SAVE_PATH}")

with open(CKPT_DIR / "vocab_v6.json", "w", encoding="utf-8") as file:
    json.dump(char_to_idx, file, ensure_ascii=False, indent=2)


def text_level_split(texts, manual_flags, train_frac, val_frac, seed):
    """Split line indices so that all lines sharing a transcription stay together."""
    groups: dict[str, list[int]] = {}
    for index, text in enumerate(texts):
        groups.setdefault(unicodedata.normalize("NFC", str(text)), []).append(index)

    keys = sorted(groups)                      # sorted -> order independent of dict
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))

    n_train = int(round(train_frac * len(keys)))
    n_val = int(round(val_frac * len(keys)))
    train_keys = [keys[i] for i in order[:n_train]]
    val_keys = [keys[i] for i in order[n_train:n_train + n_val]]
    test_keys = [keys[i] for i in order[n_train + n_val:]]

    def expand(group_keys):
        indices = sorted(i for key in group_keys for i in groups[key])
        return indices

    return {
        "train": expand(train_keys),
        "val": expand(val_keys),
        "test": expand(test_keys),
        "keys": {"train": train_keys, "val": val_keys, "test": test_keys},
    }


SPLIT = text_level_split(
    real_texts, manual_flags,
    CONFIG["train_frac"], CONFIG["val_frac"], CONFIG["seed"],
)

# --- the split must be leak-free and reproducible ----------------------------
assert not (set(SPLIT["keys"]["train"]) & set(SPLIT["keys"]["val"]))
assert not (set(SPLIT["keys"]["train"]) & set(SPLIT["keys"]["test"]))
assert not (set(SPLIT["keys"]["val"]) & set(SPLIT["keys"]["test"]))
assert sorted(SPLIT["train"] + SPLIT["val"] + SPLIT["test"]) == list(range(len(real_texts)))

split_record = {
    "seed": CONFIG["seed"],
    "unit": "unique_transcription",
    "ratios": [CONFIG["train_frac"], CONFIG["val_frac"], CONFIG["test_frac"]],
    "counts": {name: len(SPLIT[name]) for name in ("train", "val", "test")},
    "indices": {name: SPLIT[name] for name in ("train", "val", "test")},
    "texts": {name: SPLIT["keys"][name] for name in ("train", "val", "test")},
}
with open(OUT_DIR / "split_v6.json", "w", encoding="utf-8") as file:
    json.dump(split_record, file, ensure_ascii=False, indent=2)

# The test indices are frozen here and must not be touched again until CELL 11.
with open(OUT_DIR / "test_indices_v6.json", "w", encoding="utf-8") as file:
    json.dump(SPLIT["test"], file)

for name in ("train", "val", "test"):
    subset = SPLIT[name]
    manual = sum(1 for i in subset if manual_flags[i])
    print(f"{name:<5} {len(subset):>4} lines | {len(SPLIT['keys'][name]):>4} unique texts "
          f"| manual {manual}, NusaAksara {len(subset) - manual}")
print("split ->", OUT_DIR / "split_v6.json")
''')

code(r'''
# =============================================================================
# CELL 6 - loaders (real oversampled to CONFIG['real_ratio_target'])
# =============================================================================
# v3.3.1 tiled the real training set so that a fraction `real_ratio` of every
# mixed epoch is real; with ~1k real against 150k synthetic the other choice is
# that real data is <1% of the epoch and effectively ignored.
# =============================================================================
real_train_images = [real_images[i] for i in SPLIT["train"]]
real_train_texts = [real_texts[i] for i in SPLIT["train"]]
val_images = [real_images[i] for i in SPLIT["val"]]
val_texts = [real_texts[i] for i in SPLIT["val"]]
test_images = [real_images[i] for i in SPLIT["test"]]
test_texts = [real_texts[i] for i in SPLIT["test"]]

synth_n = len(synth_images)
if CONFIG["synth_in_train"] < 1.0:
    keep = int(CONFIG["synth_in_train"] * synth_n)
    synth_images, synth_texts = synth_images[:keep], synth_texts[:keep]

if CONFIG["QUICK_TEST"]:
    synth_images = synth_images[:CONFIG["quick_synth"]]
    synth_texts = synth_texts[:CONFIG["quick_synth"]]
    real_train_images = real_train_images[:CONFIG["quick_real"]]
    real_train_texts = real_train_texts[:CONFIG["quick_real"]]

real_repeat = v33.compute_real_repeat(
    len(synth_images), len(real_train_images), CONFIG["real_ratio_target"]
)
real_rep_images = real_train_images * real_repeat
real_rep_texts = real_train_texts * real_repeat
epoch_total = len(synth_images) + len(real_rep_images)
print(f"mixed epoch: synth={len(synth_images)} + real={len(real_rep_images)} "
      f"(base {len(real_train_images)} x{real_repeat}) = {epoch_total} | "
      f"effective real ratio={len(real_rep_images) / epoch_total:.3f} "
      f"(target {CONFIG['real_ratio_target']:.3f})")

mixed_loader = v33.make_mixed_loader(
    synth_images, synth_texts, real_rep_images, real_rep_texts,
    char_to_idx, CONFIG["batch_size"],
)
val_loader = v33.make_loader(
    val_images, val_texts, char_to_idx, CONFIG["batch_size"], apply_aug=False,
)
test_loader = v33.make_loader(
    test_images, test_texts, char_to_idx, CONFIG["batch_size"], apply_aug=False,
)
def parallelise(loader, workers):
    """Re-wrap a loader so loading overlaps the GPU; the sampler is preserved."""
    if workers <= 0:
        return loader
    return torch.utils.data.DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        shuffle=isinstance(loader.sampler, torch.utils.data.RandomSampler),
        collate_fn=base.collate_fn,
        num_workers=workers,
        # pin_memory stalls the loader on this Windows box (measured 1.6 s/step
        # with it on vs 0.013 s of fetch with it off); the pageable copy is cheap.
        pin_memory=False,
        persistent_workers=True,
        prefetch_factor=CONFIG["prefetch_factor"],
    )


WORKERS = CONFIG["num_workers"]
if WORKERS:
    mixed_loader = parallelise(mixed_loader, WORKERS)
    val_loader = parallelise(val_loader, WORKERS)
    test_loader = parallelise(test_loader, WORKERS)

print(f"steps/epoch: {len(mixed_loader)} | val batches: {len(val_loader)} | "
      f"test batches: {len(test_loader)} | loader workers: {WORKERS}")
''')

code(r'''
# =============================================================================
# CELL 7 - the two models
# =============================================================================
# Main    : base.HubCRNN -> stock PARSeq CRNN, fully pretrained, full fine-tune.
#           Identical to v3.3.1 (which only differed by warm-starting from v3.3).
# Baseline: deliberately shallow, from-scratch CNN + BiLSTM + CTC. Same input
#           geometry, same head shape, same CTC loss; no pretraining, so the gap
#           measures what transfer learning is worth here.
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCustomCRNN(nn.Module):
    """4-layer CNN from scratch + 2-layer BiLSTM + CTC (assignment baseline)."""

    def __init__(self, num_classes, hidden_size=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(256, hidden_size, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, images):
        features = self.cnn(images)
        features = F.adaptive_avg_pool2d(features, (1, None))
        features = features.squeeze(2).permute(0, 2, 1)
        sequence, _ = self.rnn(features)
        return F.log_softmax(self.fc(sequence), dim=2)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_baseline():
    """From-scratch model, uniform LR (a fresh net cannot take 2e-5 and train)."""
    baseline = SimpleCustomCRNN(num_classes).to(base.device)
    print(f"baseline parameters: {count_parameters(baseline):,}")
    baseline_optimizer = torch.optim.AdamW(
        baseline.parameters(), lr=CONFIG["baseline_lr"],
        weight_decay=CONFIG["weight_decay"],
    )
    return baseline, baseline_optimizer


def build_main():
    """Pretrained PARSeq CRNN, full fine-tune, differential LR (v3.3.1 recipe)."""
    main_model = base.HubCRNN(num_classes=num_classes).to(base.device)
    v33.configure_full_network(main_model)
    print(f"main model parameters: {count_parameters(main_model):,}")
    main_optimizer = v33.make_optimizer(
        main_model, cnn_lr=CONFIG["cnn_lr"], head_lr=CONFIG["head_lr"],
    )
    return main_model, main_optimizer
''')

code(r'''
# =============================================================================
# CELL 8 - training loop (structure identical to v3.3.1 train_phase)
# =============================================================================
# Selection metric: CER on the 5% real validation split. The test split is
# locked in CELL 5 and is never touched anywhere in this cell.
# =============================================================================
from matplotlib import pyplot as plt


def plot_history(history, path, title):
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    epochs = list(range(1, len(history["train_loss"]) + 1))
    axes[0].plot(epochs, history["train_loss"], label="train (mixed)")
    axes[0].plot(epochs, history["val_loss"], "--", label="real val")
    axes[0].set_title(f"{title} - CTC loss")
    axes[1].plot(epochs, history["train_cer"], label="train (mixed)")
    axes[1].plot(epochs, history["val_cer"], "--", label="real val")
    axes[1].set_title(f"{title} - CER")
    for axis in axes:
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


class ProgressLoader:
    """Print one progress line every `every` batches; replaces the tqdm bar."""

    def __init__(self, loader, tag="", every=200):
        self.loader = loader
        self.tag = tag
        self.every = every

    def __iter__(self):
        total = len(self.loader)
        started = time.time()
        for index, batch in enumerate(self.loader, 1):
            yield batch
            if index % self.every == 0 or index == total:
                elapsed = time.time() - started
                rate = index / elapsed if elapsed else 0
                left = (total - index) / rate / 60 if rate else 0
                print(f"  {self.tag} {index}/{total} | {rate:.2f} steps/s | "
                      f"{elapsed / 60:.1f} min elapsed | ~{left:.0f} min left",
                      flush=True)

    def __len__(self):
        return len(self.loader)


class StepCapped:
    """Wrap a loader so at most `limit` batches are iterated (0 = no cap).

    Used by CONFIG["max_steps_per_epoch"] for timing checks; __len__ is kept so
    the engine's loss averaging and tqdm still work.
    """

    def __init__(self, loader, limit):
        self.loader = loader
        self.limit = limit

    def __iter__(self):
        import itertools
        return itertools.islice(iter(self.loader), self.limit)

    def __len__(self):
        return min(self.limit, len(self.loader))


def train_model(model, optimizer, tag, epochs, patience):
    """ReduceLROnPlateau + early stopping on real-val CER; test untouched."""
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=CONFIG["scheduler_factor"],
        patience=CONFIG["scheduler_patience"], threshold=0.001,
        min_lr=CONFIG["min_lr"],
    )
    best_path = CKPT_DIR / f"best_{tag}_v6.pth"
    last_path = CKPT_DIR / f"latest_{tag}_v6.pth"
    history = {"train_loss": [], "train_cer": [], "val_loss": [], "val_cer": []}
    best_cer, stale = float("inf"), 0
    started = time.time()

    for epoch in range(1, epochs + 1):
        epoch_loader = ProgressLoader(mixed_loader, tag=f"{tag} e{epoch}")
        if CONFIG["max_steps_per_epoch"]:
            epoch_loader = StepCapped(epoch_loader, CONFIG["max_steps_per_epoch"])
        loss, train_cer = base.train_one_epoch(
            model, epoch_loader, optimizer, idx_to_char, f"{tag} epoch {epoch}"
        )
        val_loss, val_cer = base.evaluate(model, val_loader, idx_to_char)
        for key, value in (("train_loss", loss), ("train_cer", train_cer),
                           ("val_loss", val_loss), ("val_cer", val_cer)):
            history[key].append(value)
        scheduler.step(val_cer)
        plot_history(history, OUT_DIR / f"curves_{tag}_v6.png", tag)

        improved = val_cer < best_cer - 1e-4
        stale = 0 if improved else stale + 1
        if improved:
            best_cer = val_cer
        elapsed = (time.time() - started) / 60
        print(f"Epoch {epoch:03d} | train loss {loss:.4f} | train CER {train_cer:.4f} "
              f"| val loss {val_loss:.4f} | val CER {val_cer:.4f} "
              f"| best {best_cer:.4f} | stale {stale}/{patience} | {elapsed:.1f} min",
              flush=True)

        payload = {
            "epoch": epoch, "best_metric": best_cer, "history": history,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "config": CONFIG, "tag": tag,
        }
        torch.save(payload, last_path)
        if improved:
            torch.save(payload, best_path)
        if stale >= patience:
            print(f"early stopping: val CER has not improved for {patience} epochs")
            break

    with open(OUT_DIR / f"history_{tag}_v6.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
    print(f"best checkpoint ({tag}): {best_path} | val CER {best_cer:.4f}")
    return history, best_path

print("training loop ready")
''')

code(r'''
# =============================================================================
# CELL 9 - train the baseline (from scratch)
# =============================================================================
# Resumes from latest_baseline_v6.pth when it exists (safe to re-run a cell).
# =============================================================================
run_epochs = CONFIG["quick_epochs"] if CONFIG["QUICK_TEST"] else CONFIG["max_epochs"]
baseline, baseline_optimizer = build_baseline()
if (CKPT_DIR / "latest_baseline_v6.pth").exists() and not CONFIG["QUICK_TEST"]:
    resume = torch.load(CKPT_DIR / "latest_baseline_v6.pth",
                        map_location=base.device, weights_only=True)
    baseline.load_state_dict(resume["model_state"])
    starting_epoch = resume["epoch"] + 1
    print(f"baseline resume: start from epoch {starting_epoch}")
else:
    starting_epoch = 1

if starting_epoch <= run_epochs:
    train_model(baseline, baseline_optimizer, "baseline",
                run_epochs, patience=CONFIG["early_stop_patience"])
else:
    print("baseline already finished; nothing to do")
''')

code(r'''
# =============================================================================
# CELL 10 - train the main model (pretrained PARSeq CRNN)
# =============================================================================
# Builds after the baseline so only one model lives in VRAM at a time.
# =============================================================================
main_model, main_optimizer = build_main()
if (CKPT_DIR / "latest_main_v6.pth").exists() and not CONFIG["QUICK_TEST"]:
    resume = torch.load(CKPT_DIR / "latest_main_v6.pth",
                        map_location=base.device, weights_only=True)
    main_model.load_state_dict(resume["model_state"])
    starting_epoch = resume["epoch"] + 1
    print(f"main resume: start from epoch {starting_epoch}")
else:
    starting_epoch = 1

if starting_epoch <= run_epochs:
    train_model(main_model, main_optimizer, "main",
                run_epochs, patience=CONFIG["early_stop_patience"])
else:
    print("main already finished; nothing to do")

del main_model
import gc
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
''')

code(r'''
# =============================================================================
# CELL 11 - the locked test evaluation (one and only touch)
# =============================================================================
# Evaluation follows eval_best.py, the evaluator used when v3.3.1's 0.1585 was
# verified: the same edit-distance CER, ZWSP-stripped and raw, per-source
# breakdown, plus the word/sequence accuracy the assignment wants.
# =============================================================================
import collections
import difflib
import pandas as pd

ZWSP = "\u200b"


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for index, char in enumerate(a, 1):
        current = [index]
        for other, other_char in enumerate(b, 1):
            current.append(min(
                previous[other] + 1, current[other - 1] + 1,
                previous[other - 1] + (char != other_char),
            ))
        previous = current
    return previous[-1]


def cer(pred, truth):
    if not truth:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, truth) / len(truth)


@torch.no_grad()
def predict_all(model, loader):
    predictions = []
    model.eval()
    for images, flat_targets, target_lengths in loader:
        images = images.to(base.device)
        with base.autocast_context():
            logits = model(images)
        for row in logits:
            predictions.append(base.decode_predictions(row.unsqueeze(0), idx_to_char)[0])
    return predictions


def run_test_eval(ckpt_path, tag):
    # The checkpoint must be loaded into the architecture that produced it.
    model = (SimpleCustomCRNN(num_classes) if tag == "baseline"
             else base.HubCRNN(num_classes=num_classes)).to(base.device)
    state = torch.load(ckpt_path, map_location=base.device, weights_only=True)
    model.load_state_dict(state["model_state"])
    model.eval()
    preds = predict_all(model, test_loader)
    rows = []
    for prediction, index, truth in zip(preds, SPLIT["test"], test_texts):
        rows.append({
            "tag": tag,
            "index": index,
            "pred": prediction,
            "truth": unicodedata.normalize("NFC", str(truth)),
            "manual": bool(manual_flags[index]),
        })
    return rows

# test rows: 3 layers deep (baseline / main / per-source) so CELL 12 can reuse them
TEST_ROWS = {}
for tag, path in (("baseline", CKPT_DIR / "best_baseline_v6.pth"),
                  ("main", CKPT_DIR / "best_main_v6.pth")):
    if not path.exists():
        print(f"missing {path}; skipping {tag} evaluation")
        continue
    rows = run_test_eval(path, tag)
    TEST_ROWS[tag] = rows
    subsets = {
        "all": rows,
        "manual": [r for r in rows if r["manual"]],
        "nusa": [r for r in rows if not r["manual"]],
    }
    for label, subset in subsets.items():
        if not subset:
            continue
        errors = [cer(r["pred"].replace(ZWSP, ""), r["truth"].replace(ZWSP, ""))
                  for r in subset]
        exact = sum(1 for e in errors if e == 0) / len(errors)
        print(f"{tag:<8} {label:<7} n={len(subset):>3} CER={sum(errors) / len(errors):.4f} "
              f"seq_acc={exact:6.1%}", flush=True)

pd.DataFrame([r for rows in TEST_ROWS.values() for r in rows]).to_csv(
    OUT_DIR / "test_results_v6.csv", index=False, encoding="utf-8-sig")
print("test rows ->", OUT_DIR / "test_results_v6.csv")
''')

code(r'''
# =============================================================================
# CELL 12 - final metrics table, curves, error analysis
# =============================================================================
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


def metrics_table():
    rows = []
    for tag, row_list in TEST_ROWS.items():
        errors = [cer(r["pred"].replace(ZWSP, ""), r["truth"].replace(ZWSP, ""))
                  for r in row_list]
        rows.append({
            "model": tag,
            "CER": f"{sum(errors) / len(errors):.4f}",
            "char_acc": f"{(1 - sum(errors) / len(errors)) * 100:.2f}%",
            "seq_acc": f"{sum(1 for e in errors if e == 0) / len(errors) * 100:.2f}%",
            "n": len(errors),
        })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT_DIR / "metrics_v6.csv", index=False)


def error_grid(rows_main, rows_baseline, path=OUT_DIR / "error_analysis_v6.png"):
    """Worst 3 and best 3 test lines: image, ground truth, both predictions."""
    errors = [cer(r["pred"], r["truth"]) for r in rows_main]
    picks = sorted(range(len(rows_main)), key=lambda i: -errors[i])[:3] +             sorted(range(len(rows_main)), key=lambda i: errors[i])[:3]

    cell_w, cell_h, pad, text_w = 512, 64, 12, 720
    canvas = Image.new("RGB", (cell_w + text_w + 3 * pad, len(picks) * (cell_h + pad) + pad),
                       (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for row, index in enumerate(picks):
        sample = rows_main[index]
        line = np.asarray(base.fit_to_canvas(
            np.asarray(Image.open(real_images[sample["index"]]).convert("L")),
            base.IMAGE_HEIGHT, base.IMAGE_WIDTH))
        baseline_pred = next((r["pred"] for r in rows_baseline
                              if r["index"] == sample["index"]), "")
        y = pad + row * (cell_h + pad)
        canvas.paste(Image.fromarray(np.stack([line] * 3, axis=2)), (pad, y))
        draw.text((cell_w + 2 * pad, y + 2),
                  'GT  : ' + sample['truth'] + chr(10) +
                  'main: ' + sample['pred'] + chr(10) +
                  'base: ' + baseline_pred,
                  fill=(20, 20, 20))
    canvas.save(path)
    print("error analysis ->", path)


metrics_table()
if TEST_ROWS.get("main") and TEST_ROWS.get("baseline"):
    error_grid(TEST_ROWS["main"], TEST_ROWS["baseline"])
print("\nartifacts in:", OUT_DIR)
print("  split        : split_v6.json / test_indices_v6.json")
print("  checkpoints  :", CKPT_DIR)
''')

# ---------------------------------------------------------------------------
# assemble and write the notebook
# ---------------------------------------------------------------------------
def build():
    cells = []
    for cell_type, source in CELLS:
        cells.append({
            "cell_type": cell_type,
            "metadata": {},
            "source": source.splitlines(keepends=True),
        })
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} ({len(CELLS)} cells, "
          f"{sum(len(b) for _, b in CELLS) // 1024} KB)")


if __name__ == "__main__":
    build()
