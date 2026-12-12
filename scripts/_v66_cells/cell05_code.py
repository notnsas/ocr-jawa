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

cache_images, cache_texts = base.preload_real_dataset(rebuild=False)
manual_count = 0
if base.REAL_CACHE_PATH.exists():
    with open(base.REAL_CACHE_PATH, "rb") as file:
        manual_count = len(pickle.load(file).get("manual_files", []))

real_images = list(cache_images)
real_texts = [unicodedata.normalize("NFC", str(text)) for text in cache_texts]
real_source = (["nusa"] * (len(real_images) - manual_count)
               + ["manual_v1"] * manual_count)
print(f"cache: {len(real_images)} baris ({manual_count} manual v1, "
      f"{len(real_images) - manual_count} NusaAksara)")

# --- anotasi manual v2 (folder terpisah, satu labels.csv) --------------------
from PIL import Image

MANUAL_V2_DIR = DATA_DIR / "manual_label_dataset_v2_dup_50"
MANUAL_V2_LABELS = MANUAL_V2_DIR / "labels.csv"
MANUAL_V2_IMAGES = MANUAL_V2_DIR / "images"

v2_dipakai, v2_dilewati = 0, []
if MANUAL_V2_LABELS.exists():
    frame_v2 = pd.read_csv(MANUAL_V2_LABELS, encoding="utf-8-sig").fillna("")
    for row in frame_v2.itertuples(index=False):
        nama = str(row.filename).strip()
        teks = unicodedata.normalize("NFC", str(row.text))
        berkas = MANUAL_V2_IMAGES / nama
        if not nama or not teks.strip() or not berkas.exists():
            v2_dilewati.append(nama or "(tanpa nama)")
            continue
        real_images.append(str(berkas))
        real_texts.append(teks)
        real_source.append("manual_v2")
        v2_dipakai += 1
    print(f"manual v2: {v2_dipakai} baris dipakai"
          + (f", {len(v2_dilewati)} dilewati (berkas/teks tidak ada)"
             if v2_dilewati else ""))
else:
    print("manual v2: folder tidak ditemukan, dilewati")

for nama_sumber in ("nusa", "manual_v1", "manual_v2"):
    print(f"  sumber {nama_sumber:<9}: {real_source.count(nama_sumber):>4} baris")
manual_flags = [sumber.startswith("manual") for sumber in real_source]
print(f"total baris nyata: {len(real_images)} | transkrip unik: "
      f"{len(set(real_texts))}")

# Dump the cached real lines to PNG once and pass paths from here on. A
# DataLoader worker has to receive the dataset by pickle; shipping 1,032 PIL
# images to every worker exhausted RAM and Windows killed the workers
# ("DataLoader worker exited unexpectedly"). Paths are a few kilobytes.
_FAST = Path("C:/Users/ramap/fast_dataset")
REAL_PNG_DIR = ((_FAST / "real_lines_v6_4") if _FAST.exists()
                else (OUT_DIR / "real_lines"))
REAL_PNG_DIR.mkdir(parents=True, exist_ok=True)
for index, image in enumerate(real_images):
    target = REAL_PNG_DIR / f"line_{index:05d}.png"
    if target.exists():
        continue
    if isinstance(image, str):
        Image.open(image).convert("L").save(target)
    else:
        image.convert("L").save(target)
real_images = [str(REAL_PNG_DIR / f"line_{index:05d}.png")
               for index in range(len(real_images))]
print(f"real lines written as PNG: {REAL_PNG_DIR}")