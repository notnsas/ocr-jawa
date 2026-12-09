"""Preview the photo-realism augmentation (option C) on real and synthetic lines.

Writes a contact sheet (original next to 4 augmented variants) and a timestamped
log so progress is visible while it runs.

    D:\\anaconda3\\envs\\deeplearning\\python.exe scripts\\photo_aug_demo.py
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from photo_aug import augment_photo_line, load_background_bank  # noqa: E402

LOG_PATH = ROOT / "log" / "photo_aug_demo.log"


def log(message):
    line = f"[{datetime.now():%H:%M:%S}] {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def main():
    parser = argparse.ArgumentParser(description="Preview photo augmentation.")
    parser.add_argument("--real", type=int, default=8, help="Real line crops to show.")
    parser.add_argument("--synth", type=int, default=8, help="Synthetic lines to show.")
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args()

    LOG_PATH.parent.mkdir(exist_ok=True)
    out_dir = ROOT / "inferences" / "photo_aug"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    log(f"start: {args.real} real + {args.synth} synthetic x {args.variants} variants")
    backgrounds = load_background_bank(ROOT / "data" / "backgrounds", limit=40)
    log(f"background bank: {len(backgrounds)} photos")

    manual_dir = ROOT / "data" / "manual_label_dataset_v1" / "images"
    real_paths = sorted(manual_dir.glob("*.png"))[: args.real]
    log(f"real crops: {len(real_paths)} from {manual_dir.name}")

    v3_dir = ROOT / "data" / "javanese_synthetic_dataset_v3"
    v3_labels = pd.read_csv(v3_dir / "labels.csv", encoding="utf-8-sig")
    sample = v3_labels.sample(min(args.synth, len(v3_labels)), random_state=args.seed)
    synth_paths = [v3_dir / "images" / name for name in sample["filename"]]
    log(f"synthetic crops: {len(synth_paths)} from {v3_dir.name}")

    rows = []
    for label, paths in (("real", real_paths), ("synth", synth_paths)):
        for index, path in enumerate(paths):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                log(f"skip unreadable {path.name}")
                continue
            image = cv2.resize(image, (512, 64), interpolation=cv2.INTER_AREA)
            tiles = [image]
            for variant in range(args.variants):
                started = time.perf_counter()
                augmented = augment_photo_line(image, rng, strength=args.strength,
                                               background_bank=backgrounds)
                tiles.append(augmented)
                log(f"{label}/{path.name} v{variant + 1}: "
                    f"ink_mean {image[image < 200].mean():.0f} -> "
                    f"{augmented[augmented < 200].mean():.0f} | "
                    f"{1000 * (time.perf_counter() - started):.1f} ms")
            rows.append(tiles)

    if not rows:
        log("nothing generated")
        return

    columns = 1 + args.variants
    sheet = np.full((len(rows) * 64, columns * 512), 255, np.uint8)
    for r, tiles in enumerate(rows):
        for c, tile in enumerate(tiles):
            sheet[r * 64:(r + 1) * 64, c * 512:(c + 1) * 512] = tile
    grid_path = out_dir / "grid.png"
    cv2.imwrite(str(grid_path), sheet)
    log(f"wrote grid: {grid_path} ({sheet.shape[1]}x{sheet.shape[0]})")

    for r, tiles in enumerate(rows):
        for c, tile in enumerate(tiles[1:], start=1):
            cv2.imwrite(str(out_dir / f"row{r:02d}_v{c}.png"), tile)
    log(f"wrote {sum(len(t) - 1 for t in rows)} individual variants to {out_dir}")


if __name__ == "__main__":
    main()
