"""Render a visual preview of the v6.4.1 real-data augmentation.

Writes one PNG grid: the clean crop, every operation applied alone, and a few
samples of the full pipeline. Used to sanity-check the augmentation by eye.

    python scripts/preview_augment_v6_4_1.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "inferences" / "notebook_v6_4" / "engine"))

import train as base  # noqa: E402
import train_v3_3 as v33  # noqa: E402

OUT = ROOT / "inferences" / "notebook_v6_4_1" / "augment_preview.png"
CELL = ROOT / "scripts" / "_v641_new" / "cell03b_augment.py"
IMAGES = ROOT / "data" / "manual_label_dataset_v2_dup_50" / "images"
CONFIG = {"seed": 2026, "aug_nyata": "kuat"}


def jalankan_sel_augmentasi():
    """Jalankan sel augmentasi apa adanya, di namespace sendiri."""
    import contextlib
    import io

    namespace = {"CONFIG": CONFIG, "v33": v33}
    cell = CELL.read_text(encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(cell, str(CELL), "exec"), namespace)
    return namespace


def pas_kanvas(gray, h=64, w=512):
    return base.fit_to_canvas(gray, h, w)


def main():
    ns = jalankan_sel_augmentasi()
    pipeline = ns["AUG_KUAT"]
    fungsi_sendiri = {
        "tipe_x": ns["tipe_x"], "coretan": ns["coretan"], "garis_acak": ns["garis_acak"],
        "basah": ns["basah"], "bayangan_keras": ns["bayangan_keras"],
        "cahaya_tidak_rata": ns["cahaya_tidak_rata"], "tinta_tebal": ns["tinta_tebal"],
        "resolusi_hilang": ns["resolusi_hilang"],
    }

    sumber = [IMAGES / "266.jpg", IMAGES / "269.jpg", IMAGES / "273.jpg"]
    crops = []
    for path in sumber:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            crops.append((path.name, pas_kanvas(gray)))
    print("citra uji:", [name for name, _ in crops])

    baris = []
    label_kiri = ["asli"] + list(fungsi_sendiri) + \
                 ["Rotate", "Affine", "Perspective", "Jpeg", "MotionBlur", "Pipeline"]
    for _ in label_kiri:
        baris.append([])

    for baris_idx, (nama, crop) in enumerate(crops):
        kolom = [crop.copy()]
        for fungsi in fungsi_sendiri.values():
            kolom.append(fungsi(crop.copy()))
        rng = np.random.default_rng(1)
        kolom.append(ns["_A"].Rotate(limit=4, border_mode=cv2.BORDER_CONSTANT,
                                     fill=255, p=1)(image=crop)["image"])
        kolom.append(ns["_A"].Affine(rotate=(-4, 4), shear={"x": (-6, 6)},
                                     border_mode=cv2.BORDER_CONSTANT,
                                     fill=255, p=1)(image=crop)["image"])
        kolom.append(ns["_A"].Perspective(scale=(0.02, 0.07), fit_output=False,
                                          border_mode=cv2.BORDER_CONSTANT,
                                          fill=255, p=1)(image=crop)["image"])
        kolom.append(ns["_A"].ImageCompression(quality_range=(35, 40), p=1)
                     (image=crop)["image"])
        kolom.append(ns["_A"].MotionBlur(blur_limit=(3, 5), p=1)(image=crop)["image"])
        kolom.append(cv2.resize(pipeline(image=crop)["image"], (512, 64)))

        for i, img in enumerate(kolom):
            baris[i].append(img)

    # Susun grid: 3 citra x 16 baris. Skala 2x supaya goresan terlihat.
    skala = 2
    tinggi_baris = 64 * skala + 22
    lebar_kolom = 512 * skala + 8
    kanvas = np.full((tinggi_baris * len(label_kiri), lebar_kolom * len(crops) + 190),
                     255, dtype=np.uint8)
    kanvas = cv2.cvtColor(kanvas, cv2.COLOR_GRAY2BGR)
    for r, label in enumerate(label_kiri):
        y = r * tinggi_baris + 18
        cv2.putText(kanvas, label, (6, y + 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, 0, 1, cv2.LINE_AA)
        for c in range(len(crops)):
            img = baris[r][c]
            img = cv2.resize(img, (512 * skala, 64 * skala),
                             interpolation=cv2.INTER_NEAREST)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            x0 = 180 + c * lebar_kolom
            kanvas[y:y + 64 * skala, x0:x0 + 512 * skala] = img
            cv2.rectangle(kanvas, (x0, y), (x0 + 512 * skala, y + 64 * skala),
                          (200, 200, 200), 1)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), kanvas)
    print("preview ->", OUT, kanvas.shape)

    # Berapa banyak citra nyata yang sama sekali tidak tersentuh?
    bersih, total = 0, 0
    for path in sorted(IMAGES.glob("*.jpg"))[:200]:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        crop = pas_kanvas(gray)
        hasil = pipeline(image=crop)["image"]
        total += 1
        bersih += int(np.array_equal(hasil, crop))
    print(f"citra tanpa perubahan sama sekali: {bersih}/{total} "
          f"({bersih / max(total, 1):.1%})")


if __name__ == "__main__":
    main()
