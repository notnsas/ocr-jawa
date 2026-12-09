"""Turn SyntheticDoc renders back into labelled line crops.

A render is a photo of a page at an angle, so a line's bounding box is not an
axis-aligned rectangle in the image. The renderer also writes a UV map (page
coordinate per pixel: U in red, V in green), which lets us unproject every
rendered pixel back into page space. Cropping the known page-space line boxes
from that unprojected page therefore yields straight, correctly-labelled lines.

Labels come from page_0001.layout.json, written when the page was composed, so
they are exact by construction.

    D:\\anaconda3\\envs\\deeplearning\\python.exe scripts\\synthdoc_to_lines.py
"""

import argparse
import json
import os
from pathlib import Path

# This OpenCV build ships with the EXR codec switched off by default.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RENDER_DIR = ROOT / "third_party" / "SyntheticDoc" / "generation" / "rendering"
RENDERS = RENDER_DIR / "renders"
LAYOUT = RENDER_DIR / "documents" / "aksara" / "page_0001.layout.json"
OUT_DIR = ROOT / "inferences" / "synthdoc_lines"
LINE_W, LINE_H = 512, 64


def unproject(render, uv, page_w, page_h, flip_v):
    """Inverse-map the render into page space via its UV map.

    Scattering render pixels into the page leaves holes (the page is sampled
    more densely than the render), which washes the text out. Instead we build a
    coordinate field: for every page pixel, the render pixel that produced it.
    Holes in that field are filled from the nearest valid neighbour
    (distanceTransform labels), then cv2.remap samples the render once.
    """
    # cv2 hands EXR back as BGR: R holds U, G holds V, B is the constant 1.0.
    u = uv[:, :, 2].astype(np.float32)
    v = uv[:, :, 1].astype(np.float32)
    valid = (u + v) > 0.001

    px = np.clip((u * (page_w - 1)).round().astype(np.int32), 0, page_w - 1)
    py = np.clip(((1.0 - v if flip_v else v) * (page_h - 1)).round().astype(np.int32),
                 0, page_h - 1)

    ys, xs = np.nonzero(valid)
    map_x = np.full((page_h, page_w), -1.0, np.float32)
    map_y = np.full((page_h, page_w), -1.0, np.float32)
    map_x[py[ys, xs], px[ys, xs]] = xs.astype(np.float32)
    map_y[py[ys, xs], px[ys, xs]] = ys.astype(np.float32)

    known = map_x >= 0
    if not known.any():
        return np.full((page_h, page_w, 3), 255, np.uint8), known

    # Nearest valid coordinate for every hole, via distance-transform labels.
    _, labels = cv2.distanceTransformWithLabels(
        (~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    flat_index = labels.ravel()
    order = np.zeros(flat_index.max() + 1, np.int32)
    ys_all, xs_all = np.nonzero(known)
    order[labels[known]] = np.arange(len(ys_all))

    source_rows = np.full(map_x.size, -1, np.int32)
    source_cols = np.full(map_x.size, -1, np.int32)
    source_rows[known.ravel()] = ys_all
    source_cols[known.ravel()] = xs_all
    take = order[flat_index]
    take[take == 0] = -1

    filled_x = np.where(known.ravel(), map_x.ravel(),
                        xs_all[np.maximum(take, 0)]).astype(np.float32)
    filled_y = np.where(known.ravel(), map_y.ravel(),
                        ys_all[np.maximum(take, 0)]).astype(np.float32)

    page = cv2.remap(render, filled_x.reshape(page_h, page_w),
                     filled_y.reshape(page_h, page_w),
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Coverage of a line = how much of it was actually seen, so close the
    # scatter gaps before measuring.
    dense = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((9, 9), np.uint8)).astype(bool)
    return page, dense


def pick_flip(render, uv, page_w, page_h):
    """Choose the V orientation that maps more rendered pixels onto the page."""
    u = uv[:, :, 2].astype(np.float32)
    v = uv[:, :, 1].astype(np.float32)
    valid = (u + v) > 0.001
    scores = {}
    for flip in (False, True):
        py = np.clip(((1.0 - v if flip else v) * (page_h - 1)).round().astype(np.int32),
                     0, page_h - 1)
        px = np.clip((u * (page_w - 1)).round().astype(np.int32), 0, page_w - 1)
        unique = len(np.unique(py[valid] * page_w + px[valid]))
        scores[flip] = unique
    return max(scores, key=scores.get)


def read_exr(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise SystemExit(f"Could not read {path} (OpenCV built without EXR support?)")
    if image.dtype != np.float32:
        image = image.astype(np.float32) / 65535.0
    return image


def main():
    parser = argparse.ArgumentParser(description="Crop labelled lines from renders.")
    parser.add_argument("--min-coverage", type=float, default=0.5,
                        help="Skip lines whose page area was mostly occluded.")
    parser.add_argument("--source", choices=["render", "albedo"], default="render")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N renders.")
    args = parser.parse_args()

    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    page_w, page_h = layout["page_size"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    folders = sorted(p for p in RENDERS.iterdir() if p.is_dir() and p.name.isdigit())
    if args.limit:
        folders = folders[: args.limit]
    if not folders:
        raise SystemExit(f"No renders in {RENDERS}")

    rows = []
    for folder in folders:
        render_path = folder / f"{args.source}.png"
        uv_path = folder / "uv_inverse.exr"
        if not render_path.exists() or not uv_path.exists():
            print(f"skip {folder.name}: missing {args.source}.png or uv_inverse.exr")
            continue

        render = cv2.imread(str(render_path), cv2.IMREAD_COLOR)
        uv = read_exr(uv_path)
        flip = pick_flip(render, uv, page_w, page_h)
        page, hit = unproject(render, uv, page_w, page_h, flip)
        cv2.imwrite(str(OUT_DIR / f"page_{folder.name}.png"), page)

        for index, line in enumerate(layout["lines"]):
            x0, y0, x1, y1 = line["rect_px"]
            x0, x1 = max(0, x0 - 4), min(page_w, x1 + 4)
            y0, y1 = max(0, y0 - 3), min(page_h, y1 + 3)
            coverage = float(hit[y0:y1, x0:x1].mean()) if y1 > y0 and x1 > x0 else 0.0
            if coverage < args.min_coverage:
                continue
            crop = page[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (LINE_W, LINE_H), interpolation=cv2.INTER_AREA)
            name = f"{folder.name}_line{index:02d}.png"
            cv2.imwrite(str(OUT_DIR / name), crop)
            rows.append({"filename": name, "text": line["text"],
                         "render": folder.name, "coverage": round(coverage, 3),
                         "flip_v": flip})

    frame = pd.DataFrame(rows)
    if len(frame):
        frame.to_csv(OUT_DIR / "labels.csv", index=False, encoding="utf-8-sig")
        print(f"crops: {len(frame)} from {len(folders)} renders -> {OUT_DIR}")
        print(f"lines per render: {frame.groupby('render').size().to_dict()}")
        print(f"mean coverage: {frame['coverage'].mean():.2f}")
    else:
        print("no crops produced")


if __name__ == "__main__":
    main()
