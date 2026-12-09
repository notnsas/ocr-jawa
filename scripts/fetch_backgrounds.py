"""Download varied background photos into data/backgrounds.

Used by train.replace_background so augmentation samples hundreds of photos
offline instead of 4 picsum grabs at import time. Picsum exposes stable ids
(picsum.photos/id/<n>/1600/1200), so this list is reproducible; existing files
are skipped, which makes the script resumable.

    D:\\anaconda3\\envs\\deeplearning\\python.exe scripts\\fetch_backgrounds.py --count 200
"""

import argparse
import io
import time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "backgrounds"
URL = "https://picsum.photos/id/{id}/1280/960"


def main():
    parser = argparse.ArgumentParser(description="Fetch background photos.")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--start-id", type=int, default=10)
    parser.add_argument("--max-id", type=int, default=1084)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    saved = skipped = failed = 0
    image_id = args.start_id

    while saved < args.count and image_id <= args.max_id:
        target = args.out / f"bg_{image_id:04d}.jpg"
        if target.exists():
            skipped += 1
            image_id += 1
            continue

        for attempt in range(args.retries + 1):
            try:
                response = requests.get(URL.format(id=image_id), timeout=args.timeout)
                if response.status_code != 200:
                    break
                image = Image.open(io.BytesIO(response.content)).convert("RGB")
                if min(image.size) < 200:
                    break
                image.save(target, quality=92)
                saved += 1
                print(f"[{saved}/{args.count}] id={image_id} {image.size}")
                break
            except Exception as error:
                if attempt == args.retries:
                    failed += 1
                    print(f"skip id={image_id}: {type(error).__name__}")
                else:
                    time.sleep(1.5)
        image_id += 1

    print(f"\nsaved={saved} skipped_existing={skipped} failed={failed} -> {args.out}")


if __name__ == "__main__":
    main()
