"""Write data/splits/split_v6_3.json -- the frozen 75/10/15 split.

Run once. The notebook recomputes the split from seed 2026 and asserts that the
result equals this file, so the file is the record of what was used.

    python scripts/make_split_v6_3.py
"""

import json
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "inferences" / "notebook_v6_3" / "engine"
OUT = ROOT / "data" / "splits" / "split_v6_3.json"

SEED = 2026
TRAIN_FRAC, VAL_FRAC = 0.75, 0.10


def text_level_split(texts, train_frac, val_frac, seed):
    groups = {}
    for index, text in enumerate(texts):
        groups.setdefault(unicodedata.normalize("NFC", str(text)), []).append(index)

    keys = sorted(groups)
    order = np.random.default_rng(seed).permutation(len(keys))
    n_train = int(round(train_frac * len(keys)))
    n_val = int(round(val_frac * len(keys)))

    def expand(group_keys):
        return sorted(i for key in group_keys for i in groups[key])

    return {
        "train": expand([keys[i] for i in order[:n_train]]),
        "val": expand([keys[i] for i in order[n_train:n_train + n_val]]),
        "test": expand([keys[i] for i in order[n_train + n_val:]]),
        "keys": {
            "train": [keys[i] for i in order[:n_train]],
            "val": [keys[i] for i in order[n_train:n_train + n_val]],
            "test": [keys[i] for i in order[n_train + n_val:]],
        },
    }


def main():
    import sys

    sys.path.insert(0, str(ENGINE))
    import train as base  # the engine module the notebook uses

    base.DATA_DIR = ROOT / "data"
    base.REAL_CACHE_PATH = base.DATA_DIR / "real_javanese_cache.pkl"
    base.MANUAL_DATASET_DIR = base.DATA_DIR / "manual_label_dataset_v1"
    base.MANUAL_LABELS_PATH = base.MANUAL_DATASET_DIR / "labels.csv"
    base.MANUAL_IMAGES_DIR = base.MANUAL_DATASET_DIR / "images"

    images, texts = base.preload_real_dataset(rebuild=False)
    split = text_level_split(texts, TRAIN_FRAC, VAL_FRAC, SEED)

    record = {
        "seed": SEED,
        "unit": "unique_transcription",
        "ratios": [TRAIN_FRAC, VAL_FRAC, 1.0 - TRAIN_FRAC - VAL_FRAC],
        "counts": {name: len(split[name]) for name in ("train", "val", "test")},
        "indices": {name: split[name] for name in ("train", "val", "test")},
        "texts": {name: split["keys"][name] for name in ("train", "val", "test")},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"real lines: {len(texts)} | keys: "
          f"{sum(len(v) for v in split['keys'].values())}")
    print(f"counts: {record['counts']}")
    print("written ->", OUT)


if __name__ == "__main__":
    main()
