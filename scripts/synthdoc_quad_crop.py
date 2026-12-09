"""Cut realistic (warp-kept) labelled line crops out of a SyntheticDoc render.

The rectified crops look flat because they undo the paper curl; the plain
bounding-box crops look photographed but swallow neighbouring lines. This takes
the middle path: each line's rectangle is carried into the render as a proper
four-corner quad, and only the projective tilt is removed - the curl, shading and
paper texture inside the quad survive.

The page -> render mapping is recovered exactly:
  uv_inverse.exr gives (u, v) per rendered pixel; an affine found by registering
  the reconstruction against the known source page turns page coordinates into
  unwrap coordinates. A KD-tree over (u, v) then answers "which render pixel
  shows this page point" for any point, including the rect corners.

    D:\\anaconda3\\envs\\deeplearning\\python.exe scripts\\synthdoc_quad_crop.py --render 0000116
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import synthdoc_bbox as base

ROOT = Path(__file__).resolve().parent.parent
RENDER_DIR = ROOT / "third_party" / "SyntheticDoc" / "generation" / "rendering"
LAYOUT = RENDER_DIR / "documents" / "aksara" / "page_0001.layout.json"
LINE_W, LINE_H = 512, 64


def build_lookup(u, v):
    """KD-tree over the valid (u, v) samples, plus the pixel each belongs to."""
    valid = (u + v) > 0.001
    ys, xs = np.nonzero(valid)
    points = np.stack([u[ys, xs], v[ys, xs]], axis=1).astype(np.float64)
    return cKDTree(points), xs, ys


def page_to_render(tree, xs, ys, points_uv):
    _, index = tree.query(np.asarray(points_uv, np.float64))
    return np.stack([xs[index], ys[index]], axis=1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Warp-kept quad crops.")
    parser.add_argument("--render", type=str, default="0000116",
                        help="Render folder name, or 'all'.")
    parser.add_argument("--out", type=Path, default=ROOT / "inferences" / "synthdoc_quad")
    parser.add_argument("--margin", type=float, default=0.35,
                        help="Fraction of the rect height added above and below, so ascenders "
                             "and descenders stay inside the crop.")
    args = parser.parse_args()

    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    page_w, page_h = layout["page_size"]
    source_page = cv2.imread(str(LAYOUT.parent / "page_0001.png"), cv2.IMREAD_GRAYSCALE)
    v3_images = ROOT / "data" / "javanese_synthetic_dataset_v3" / "images"
    args.out.mkdir(parents=True, exist_ok=True)

    folders = sorted(p for p in (RENDER_DIR / "renders").iterdir()
                     if p.is_dir() and p.name.isdigit())
    if args.render != "all":
        folders = [p for p in folders if p.name.endswith(args.render)]

    rows = []
    for folder in folders:
        render_path, uv_path = folder / "render.png", folder / "uv_inverse.exr"
        if not render_path.exists() or not uv_path.exists():
            continue
        render = cv2.imread(str(render_path), cv2.IMREAD_COLOR)
        if render is None:
            continue
        u, v = base.read_uv(uv_path)

        # 1) calibrate page space against the known page
        raw, rx, ry = base.scatter(render, u, v, page_w, page_h)
        raw, _, _ = base.fill_holes(raw, rx, ry)
        warp, score = base.estimate_affine(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), source_page)
        if warp is None or score < 0.35:
            print(f"{folder.name}: skipped (ECC {score:.2f})")
            continue

        # 2) lookup structure for page -> render
        tree, xs, ys = build_lookup(u, v)

        kept = 0
        for index, line in enumerate(layout["lines"]):
            x0, y0, x1, y1 = line["rect_px"]
            pad = (y1 - y0) * args.margin
            corners = np.float32([
                [x0, y0 - pad], [x1, y0 - pad], [x1, y1 + pad], [x0, y1 + pad],
            ])
            # page -> unwrap space -> (u, v)
            unwrapped = corners @ warp[:, :2].T + warp[:, 2]
            uv_points = np.stack([unwrapped[:, 0] / (page_w - 1),
                                  unwrapped[:, 1] / (page_h - 1)], axis=1)
            quad = page_to_render(tree, xs, ys, uv_points)

            dst = np.float32([[0, 0], [LINE_W, 0], [LINE_W, LINE_H], [0, LINE_H]])
            matrix = cv2.getPerspectiveTransform(quad, dst)
            crop = cv2.warpPerspective(render, matrix, (LINE_W, LINE_H),
                                       flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_REPLICATE)
            name = f"{folder.name}_q{index:02d}.png"
            cv2.imwrite(str(args.out / name), crop)
            rows.append({"filename": name, "text": line["text"], "render": folder.name,
                         "quad_render": [[round(float(px), 1), round(float(py), 1)]
                                         for px, py in quad]})
            kept += 1
        print(f"{folder.name}: ECC {score:.2f} -> {kept} quad crops")

    if rows:
        pd.DataFrame(rows).to_csv(args.out / "quad_crops.csv", index=False,
                                  encoding="utf-8-sig")
        print(f"{len(rows)} warped crops -> {args.out}")


if __name__ == "__main__":
    main()
