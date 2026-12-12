"""Extend data/splits/split_v6_4.json in place when the real-data pool grows.

Why not just re-run make_split_v6_4.py: that script permutes the sorted set of
unique transcriptions from the seed. Adding one transcription changes the length
of the permutation, so *every* line gets a new assignment and the held-out test
lines v6.4 already reported on would move into train. That is exactly what
AGENTS.md forbids.

This script keeps every existing assignment and only places transcriptions that
are new to the pool, so:
  * the test set stays byte-for-byte the same set of lines;
  * ratios are restored towards 75/10/15 by filling whichever split is short;
  * new transcriptions never enter test, so the held-out set only ever shrinks
    in relative size, never changes membership.

    python scripts/extend_split_v6_4.py --dry-run
    python scripts/extend_split_v6_4.py
"""

import argparse
import itertools
import json
import sys
import unicodedata
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ENGINE = ROOT / "inferences" / "notebook_v6_4" / "engine"
SPLIT_FILE = DATA_DIR / "splits" / "split_v6_4.json"
MANUAL_V2_DIR = DATA_DIR / "manual_label_dataset_v2_dup_50"

TRAIN_FRAC, VAL_FRAC = 0.75, 0.10
SPLITS = ("train", "val", "test")


def norm(text):
    return unicodedata.normalize("NFC", str(text))


def load_pool():
    """Every real line, in the same order the notebook builds it."""
    sys.path.insert(0, str(ENGINE))
    import train as base

    base.DATA_DIR = DATA_DIR
    base.REAL_CACHE_PATH = DATA_DIR / "real_javanese_cache.pkl"
    base.MANUAL_DATASET_DIR = DATA_DIR / "manual_label_dataset_v1"
    base.MANUAL_LABELS_PATH = base.MANUAL_DATASET_DIR / "labels.csv"
    base.MANUAL_IMAGES_DIR = base.MANUAL_DATASET_DIR / "images"

    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        _, texts = base.preload_real_dataset(rebuild=False)
    texts = [norm(t) for t in texts]

    frame = pd.read_csv(MANUAL_V2_DIR / "labels.csv", encoding="utf-8-sig").fillna("")
    for row in frame.itertuples(index=False):
        name, text = str(row.filename).strip(), norm(row.text)
        if name and text.strip() and (MANUAL_V2_DIR / "images" / name).exists():
            texts.append(text)
    return texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    texts = load_pool()
    groups = {}
    for index, text in enumerate(texts):
        groups.setdefault(text, []).append(index)

    record = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    assigned = {name: set(record["texts"][name]) for name in SPLITS}
    known = set().union(*assigned.values())

    new_keys = sorted(set(groups) - known)
    missing = known - set(groups)
    if missing:
        raise SystemExit(
            f"{len(missing)} transkrip hilang dari pool (data terhapus?): "
            f"{sorted(missing)[:5]} -- perbaiki datanya dulu, jangan ubah split")

    print(f"baris pool        : {len(texts)}")
    print(f"transkrip unik    : {len(groups)}")
    print(f"transkrip baru    : {len(new_keys)} {new_keys}")
    print(f"transkrip hilang  : {len(missing)}")

    # Isi kekurangan tiap split supaya rasio kembali ke target, TANPA menambah
    # transkrip ke test: set uji harus tetap terdiri dari baris yang sama.
    total_keys = len(groups)
    target = {"train": round(TRAIN_FRAC * total_keys),
              "val": round(VAL_FRAC * total_keys)}
    deficit = {name: max(0, target[name] - len(assigned[name]))
               for name in ("train", "val")}
    print(f"target transkrip  : train {target['train']} val {target['val']} "
          f"(sisanya test)")
    print(f"kekurangan        : train {deficit['train']} val {deficit['val']}")

    order = np.random.default_rng(record["seed"]).permutation(len(new_keys))
    placed = {}
    for pos in order:
        key = new_keys[pos]
        pilih = "train"
        if deficit["val"] > 0 and deficit["train"] == 0:
            pilih = "val"
        elif deficit["val"] > 0 and deficit["train"] > 0:
            # isi bergantian sesuai proporsi target train:val = 75:10
            pilih = "val" if (deficit["train"] / max(deficit["val"], 1)) < 7.5 else "train"
        if pilih in ("train", "val"):
            deficit[pilih] -= 1
        assigned[pilih].add(key)
        placed[key] = pilih

    # Indeks dihitung ulang dari pool, jadi urutannya selalu cocok dengan notebook.
    indices = {name: sorted(i for key in assigned[name] for i in groups[key])
               for name in SPLITS}
    keys_sorted = {name: sorted(assigned[name]) for name in SPLITS}

    # --- pemeriksaan kebocoran, dijalankan sebelum berkas ditulis -----------
    semua = [i for name in SPLITS for i in indices[name]]
    assert sorted(semua) == list(range(len(texts))), "ada baris pool yang belum masuk / dobel"
    for satu, dua in itertools.combinations(SPLITS, 2):
        irisan = assigned[satu] & assigned[dua]
        assert not irisan, f"bocor: {satu} dan {dua} berbagi {len(irisan)} transkrip"
    assert assigned["test"] == set(record["texts"]["test"]), (
        "set uji berubah; ini melanggar aturan split beku")

    counts = {name: len(indices[name]) for name in SPLITS}
    total = sum(counts.values())
    print(f"\nbaris per split   : {counts}")
    print("rasio             : " + " ".join(
        f"{name} {counts[name] / total:.1%}" for name in SPLITS))
    print(f"set uji tetap {len(assigned['test'])} transkrip (tidak berubah)")

    riwayat = record.get("history", [])
    riwayat.append({
        "tanggal": date.today().isoformat(),
        "perubahan": "pool bertambah",
        "baris_pool": len(texts),
        "transkrip_baru": {key: placed[key] for key in new_keys},
        "catatan": "transkrip uji tidak berubah; data baru tidak pernah masuk test",
        "counts_sebelum": record["counts"],
        "counts_sesudah": counts,
    })

    updated = {
        "seed": record["seed"],
        "unit": "unique_transcription",
        "ratios": [TRAIN_FRAC, VAL_FRAC, 1.0 - TRAIN_FRAC - VAL_FRAC],
        "counts": counts,
        "indices": indices,
        "texts": keys_sorted,
        "history": riwayat,
    }

    if args.dry_run:
        print("\n(dry-run, berkas tidak ditulis)")
        return

    cadangan = SPLIT_FILE.with_name("split_v6_4_sebelum_ekstensi.json")
    if not cadangan.exists():
        cadangan.write_text(SPLIT_FILE.read_text(encoding="utf-8"), encoding="utf-8")
        print("cadangan berkas lama:", cadangan.name)

    SPLIT_FILE.write_text(json.dumps(updated, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print("ditulis ->", SPLIT_FILE)


if __name__ == "__main__":
    main()
