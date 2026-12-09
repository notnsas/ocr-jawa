"""Rectify a SyntheticDoc render into page space and cut labelled line crops.

How the geometry is recovered (the same construction the document-unwarping
datasets use):
  1. reconstruct the page from uv_inverse.exr (per-pixel UV) with an identity
     mapping - this lands in "unwrap space", which differs from page space by an
     unknown affine,
  2. estimate that affine by registering the reconstruction against the known
     source page (cv2.findTransformECC, MOTION_AFFINE),
  3. scatter the render through the corrected UVs into real page space, keeping
     for every page pixel the render pixel it came from,
  4. crop each line rect (known from the layout) and report its bounding box in
     render coordinates.

    D:\\anaconda3\\envs\\deeplearning\\python.exe scripts\\synthdoc_bbox.py
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # EXR codec is off by default

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RENDER_DIR = ROOT / "third_party" / "SyntheticDoc" / "generation" / "rendering"
LAYOUT = RENDER_DIR / "documents" / "aksara" / "page_0001.layout.json"
OUT_DIR = ROOT / "inferences" / "synthdoc_bbox"
LINE_W, LINE_H = 512, 64


def read_uv(path):
    uv = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if uv is None:
        raise SystemExit(f"cannot read {path}")
    if uv.dtype != np.float32:
        uv = uv.astype(np.float32) / 65535.0
    # cv2 returns EXR as BGR: R = U, G = V, B = constant 1.0
    return uv[:, :, 2], uv[:, :, 1]


def scatter(render, u, v, page_w, page_h, affine=None):
    """Scatter render pixels into page space; return image + source-pixel maps."""
    valid = (u + v) > 0.001
    base = np.stack([u * (page_w - 1), (1.0 - v) * (page_h - 1)], axis=-1)
    if affine is not None:
        flat = base.reshape(-1, 2)
        mapped = flat @ affine[:, :2].T + affine[:, 2]
        base = mapped.reshape(page_h, page_w, 2) if base.shape[0] == page_h else \
            mapped.reshape(base.shape)
    px = np.clip(base[..., 0].round().astype(np.int32), 0, page_w - 1)
    py = np.clip(base[..., 1].round().astype(np.int32), 0, page_h - 1)

    page = np.full((page_h, page_w, 3), 255, np.uint8)
    src_x = np.full((page_h, page_w), -1, np.int32)
    src_y = np.full((page_h, page_w), -1, np.int32)

    ys, xs = np.nonzero(valid)
    page[py[ys, xs], px[ys, xs]] = render[ys, xs]
    src_x[py[ys, xs], px[ys, xs]] = xs
    src_y[py[ys, xs], px[ys, xs]] = ys
    return page, src_x, src_y


def fill_holes(page, src_x, src_y):
    """Nearest-neighbour fill for page pixels no render pixel landed on."""
    known = src_x >= 0
    if known.all():
        return page, src_x, src_y
    _, labels = cv2.distanceTransformWithLabels(
        (~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys_all, xs_all = np.nonzero(known)
    order = np.zeros(labels.max() + 1, np.int32)
    order[labels[known]] = np.arange(len(ys_all))
    take = order[labels.ravel()]
    take[take == 0] = -1
    nearest_y, nearest_x = ys_all[np.maximum(take, 0)], xs_all[np.maximum(take, 0)]

    page = page.copy()
    for channel in range(3):
        values = page[:, :, channel].ravel().copy()
        filled = np.where(known.ravel(), values, values[nearest_y * page.shape[1] + nearest_x])
        page[:, :, channel] = filled.reshape(page.shape[:2])
    # Propagate the *render* coordinates recorded at the nearest known page pixel.
    # (Using the page indices here silently produced page-space boxes.)
    known_flat = known.ravel()
    recorded_x = src_x.ravel().copy()
    recorded_y = src_y.ravel().copy()
    src_x = np.where(known_flat, recorded_x,
                     recorded_x[nearest_y * page.shape[1] + nearest_x]).astype(np.int32)
    src_y = np.where(known_flat, recorded_y,
                     recorded_y[nearest_y * page.shape[1] + nearest_x]).astype(np.int32)
    return page, src_x.reshape(page.shape[:2]), src_y.reshape(page.shape[:2])


def estimate_affine(reconstruction, source_page):
    """Affine mapping page coordinates -> reconstruction coordinates."""
    template = source_page.astype(np.float32) / 255.0
    target = reconstruction.astype(np.float32) / 255.0
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7)
    try:
        score, warp = cv2.findTransformECC(template, target, warp, cv2.MOTION_AFFINE,
                                          criteria, None, 5)
    except cv2.error as error:
        print(f"  ECC failed: {error}")
        return None, 0.0
    return warp, float(score)


def main():
    parser = argparse.ArgumentParser(description="Rectify renders into page space.")
    parser.add_argument("--renders", type=Path, default=RENDER_DIR / "renders")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--min-corr", type=float, default=0.4)
    parser.add_argument("--pad", type=int, default=14,
                        help="Page-space padding around each line box, so a curled "
                             "word cannot fall outside the crop.")
    args = parser.parse_args()

    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    page_w, page_h = layout["page_size"]
    source_page = cv2.imread(str(LAYOUT.parent / "page_0001.png"), cv2.IMREAD_GRAYSCALE)
    v3_images = ROOT / "data" / "javanese_synthetic_dataset_v3" / "images"
    args.out.mkdir(parents=True, exist_ok=True)

    folders = sorted(p for p in args.renders.iterdir() if p.is_dir() and p.name.isdigit())
    if not folders:
        raise SystemExit(f"no renders in {args.renders}")

    all_rows = []
    for folder in folders[: args.limit]:
        render_path, uv_path = folder / "render.png", folder / "uv_inverse.exr"
        if not render_path.exists() or not uv_path.exists():
            continue
        render = cv2.imread(str(render_path), cv2.IMREAD_COLOR)
        if render is None:
            continue
        u, v = read_uv(uv_path)

        # 1) identity reconstruction, just to calibrate against the known page
        raw, raw_x, raw_y = scatter(render, u, v, page_w, page_h)
        raw, _, _ = fill_holes(raw, raw_x, raw_y)
        raw_gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)

        # 2) affine page -> unwrap space
        warp, score = estimate_affine(raw_gray, source_page)
        print(f"{folder.name}: ECC score {score:.3f}")
        if warp is None:
            continue
        inverse = cv2.invertAffineTransform(warp)

        # 3) scatter again through the corrected UVs
        page, src_x, src_y = scatter(render, u, v, page_w, page_h, affine=inverse)
        page, src_x, src_y = fill_holes(page, src_x, src_y)
        rectified = args.out / f"page_{folder.name}.png"
        cv2.imwrite(str(rectified), page)
        print(f"  rectified page -> {rectified}")

        # 4) cut the known line rects, keep only crops that verify
        crops, boxes = [], []
        for index, line in enumerate(layout["lines"]):
            x0, y0, x1, y1 = line["rect_px"]
            p = args.pad
            inner = page[y0:y1, x0:x1]                     # scored against the source line
            crop = page[max(0, y0 - p):y1 + p, max(0, x0 - p):x1 + p]
            if crop.size == 0 or inner.size == 0:
                continue
            source = cv2.imread(str(v3_images / line["source_image"]), cv2.IMREAD_GRAYSCALE)

            def norm(image):
                image = cv2.resize(image, (LINE_W, LINE_H)).astype(np.float32)
                image = (255.0 - image) / 255.0
                return (image - image.mean()) / (image.std() + 1e-6)

            corr = float((norm(cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)) * norm(source)).mean())
            if corr < args.min_corr:
                continue

            # bounding box of this line in render coordinates
            region_x = src_x[max(0, y0 - p):y1 + p, max(0, x0 - p):x1 + p]
            region_y = src_y[max(0, y0 - p):y1 + p, max(0, x0 - p):x1 + p]
            bx0, by0 = int(region_x.min()), int(region_y.min())
            bx1, by1 = int(region_x.max()), int(region_y.max())

            crop = cv2.resize(crop, (LINE_W, LINE_H), interpolation=cv2.INTER_AREA)
            name = f"{folder.name}_line{index:02d}.png"
            cv2.imwrite(str(args.out / name), crop)
            crops.append((name, line["text"]))
            boxes.append({
                "render": folder.name,
                "crop": name,
                "text": line["text"],
                "corr": round(corr, 3),
                "bbox_xywh_render": [bx0, by0, bx1 - bx0, by1 - by0],
            })

        print(f"  kept {len(boxes)}/{len(layout['lines'])} lines "
              f"(mean corr {np.mean([b['corr'] for b in boxes]) if boxes else 0:.2f})")
        all_rows.extend(boxes)

        sheet = np.full((LINE_H * min(len(crops), 14), LINE_W), 255, np.uint8)
        for row, (name, _) in enumerate(crops[:14]):
            sheet[row * LINE_H:(row + 1) * LINE_H] = cv2.imread(str(args.out / name),
                                                               cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(args.out / f"crops_{folder.name}.png"), sheet)

    if all_rows:
        pd.DataFrame(all_rows).to_csv(args.out / "boxes.csv", index=False, encoding="utf-8-sig")
        (args.out / "boxes.json").write_text(json.dumps(all_rows, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
        print(f"\n{len(all_rows)} labelled crops + bounding boxes -> {args.out}")
    else:
        print("no crops passed verification")



if __name__ == "__main__":
    main()
