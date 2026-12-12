"""Write data/splits/split_v6_4.json -- the frozen 75/10/15 split for notebook v6.4.

The pool is every real line: NusaAksara (from the engine cache) + the manual v1
annotations + the manual v2 annotations (`manual_label_dataset_v2_dup_50`).
The split unit is the unique transcription, so one transcription never appears in
two splits, and the assignment only depends on the sorted set of transcriptions.

Run it once when the real-data pool changes on purpose. v6.5 and later reuse the
same file, so the held-out test lines stay held out.

    python scripts/make_split_v6_4.py
"""

import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ENGINE = ROOT / "inferences" / "notebook_v6_4" / "engine"
OUT = DATA_DIR / "splits" / "split_v6_4.json"

SEED = 2026
TRAIN_FRAC, VAL_FRAC = 0.75, 0.10
MANUAL_V2_DIR = DATA_DIR / "manual_label_dataset_v2_dup_50"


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
    sys.path.insert(0, str(ENGINE))
    import train as base  # the engine module the notebook uses

    base.DATA_DIR = DATA_DIR
    base.REAL_CACHE_PATH = DATA_DIR / "real_javanese_cache.pkl"
    base.MANUAL_DATASET_DIR = DATA_DIR / "manual_label_dataset_v1"
    base.MANUAL_LABELS_PATH = base.MANUAL_DATASET_DIR / "labels.csv"
    base.MANUAL_IMAGES_DIR = base.MANUAL_DATASET_DIR / "images"

    images, texts = base.preload_real_dataset(rebuild=False)
    texts = [unicodedata.normalize("NFC", str(t)) for t in texts]

    ditambah, dilewati = 0, 0
    if (MANUAL_V2_DIR / "labels.csv").exists():
        frame = pd.read_csv(MANUAL_V2_DIR / "labels.csv", encoding="utf-8-sig").fillna("")
        for row in frame.itertuples(index=False):
            nama = str(row.filename).strip()
            teks = unicodedata.normalize("NFC", str(row.text))
            if not nama or not teks.strip() or not (MANUAL_V2_DIR / "images" / nama).exists():
                dilewati += 1
                continue
            texts.append(teks)
            ditambah += 1
    print(f"manual v2: {ditambah} baris dipakai, {dilewati} dilewati")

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

    print(f"real lines: {len(texts)} | unique transcriptions: "
          f"{sum(len(v) for v in split['keys'].values())}")
    print(f"counts: {record['counts']}")
    print("written ->", OUT)


if __name__ == "__main__":
    main()
