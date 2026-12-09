"""Crop labelled lines out of a SyntheticDoc page render.

The renderer re-unwraps the mesh, so uv_inverse.exr no longer holds page
coordinates and cannot be used for this. Instead we locate the paper in the
render (it is the bright, largest region), take its four corners, and build a
homography from page space to the render. Each line rectangle from
page_0001.layout.json is then warped to a straight 512x64 crop.

Labels come from the layout written when the page was composed, so they are
exact by construction; the verification step correlates each crop against its
source line to prove the geometry is right.

    D:\\anaconda3\\envs\\deeplearning\\python.exe scripts\\synthdoc_crop.py
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RENDER_DIR = ROOT / "third_party" / "SyntheticDoc" / "generation" / "rendering"
LAYOUT = RENDER_DIR / "documents" / "aksara" / "page_0001.layout.json"
OUT_DIR = ROOT / "inferences" / "synthdoc_lines"
LINE_W, LINE_H = 512, 64


def paper_corners(gray, debug_path=None):
    """Find the four corners of the page: brightest large region, then hull."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # The page is bright; keep the largest bright component and fill its holes
    # (the text punches holes that would otherwise distort the hull).
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == largest).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.05 * gray.size:
        return None

    # Four corners from the convex hull, ordered tl, tr, br, bl.
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    quad = None
    for factor in (0.02, 0.03, 0.05, 0.08, 0.12):
        approx = cv2.approxPolyDP(hull, factor * perimeter, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        rect = cv2.minAreaRect(contour)
        quad = cv2.boxPoints(rect).astype(np.float32)

    # Order tl, tr, br, bl: split into the two highest and two lowest points,
    # then take left/right within each pair (correct for mild rotation).
    ordered = quad[np.argsort(quad[:, 1])]
    top, bottom = ordered[:2], ordered[2:]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    quad = np.float32([tl, tr, br, bl])

    if debug_path is not None:
        canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.polylines(canvas, [quad.astype(np.int32)], True, (0, 0, 255), 3)
        for i, point in enumerate(quad):
            cv2.circle(canvas, tuple(point.astype(int)), 6, (0, 255, 0), -1)
            cv2.putText(canvas, str(i), tuple(point.astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
        cv2.imwrite(str(debug_path), canvas)
    return quad


def crop_lines(render, quad, page_w, page_h, lines, min_size=24):
    page_rect = np.float32([[0, 0], [page_w, 0], [page_w, page_h], [0, page_h]])
    to_render = cv2.getPerspectiveTransform(page_rect, quad)

    crops = []
    for index, line in enumerate(lines):
        x0, y0, x1, y1 = line["rect_px"]
        if x1 - x0 < min_size or y1 - y0 < min_size:
            continue
        src = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        points = cv2.perspectiveTransform(src.reshape(-1, 1, 2), to_render).reshape(4, 2)
        dst = np.float32([[0, 0], [LINE_W, 0], [LINE_W, LINE_H], [0, LINE_H]])
        matrix = cv2.getPerspectiveTransform(points, dst)
        crop = cv2.warpPerspective(render, matrix, (LINE_W, LINE_H),
                                   flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
        crops.append((index, crop, line["text"], points))
    return crops


def correlate(crop_gray, source_gray):
    def norm(image):
        image = cv2.resize(image, (LINE_W, LINE_H)).astype(np.float32)
        image = (255.0 - image) / 255.0
        return (image - image.mean()) / (image.std() + 1e-6)
    return float((norm(crop_gray) * norm(source_gray)).mean())


def main():
    parser = argparse.ArgumentParser(description="Crop labelled lines from page renders.")
    parser.add_argument("--renders", type=Path, default=RENDER_DIR / "renders")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min-corr", type=float, default=0.25,
                        help="Reject crops that do not match their source line.")
    parser.add_argument("--debug", action="store_true", help="Draw the detected corners.")
    args = parser.parse_args()

    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    page_w, page_h = layout["page_size"]
    args.out.mkdir(parents=True, exist_ok=True)
    v3_images = ROOT / "data" / "javanese_synthetic_dataset_v3" / "images"

    folders = sorted(p for p in args.renders.iterdir() if p.is_dir() and p.name.isdigit())
    if args.limit:
        folders = folders[: args.limit]
    if not folders:
        raise SystemExit(f"no renders in {args.renders}")

    rows = []
    for folder in folders:
        render_path = folder / "render.png"
        if not render_path.exists():
            continue
        render = cv2.imread(str(render_path), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(render, cv2.COLOR_BGR2GRAY)
        debug_path = args.out / f"corners_{folder.name}.png" if args.debug else None
        quad = paper_corners(gray, debug_path)
        if quad is None:
            print(f"skip {folder.name}: paper not found")
            continue

        kept = 0
        for index, crop, text, _points in crop_lines(render, quad, page_w, page_h,
                                                     layout["lines"]):
            source = cv2.imread(str(v3_images / layout["lines"][index]["source_image"]),
                                cv2.IMREAD_GRAYSCALE)
            score = correlate(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), source)
            if score < args.min_corr:
                continue
            name = f"{folder.name}_line{index:02d}.png"
            cv2.imwrite(str(args.out / name), crop)
            rows.append({"filename": name, "text": text, "render": folder.name,
                         "corr": round(score, 3)})
            kept += 1
        print(f"{folder.name}: kept {kept}/{len(layout['lines'])} lines")

    frame = pd.DataFrame(rows)
    if len(frame):
        frame.to_csv(args.out / "labels.csv", index=False, encoding="utf-8-sig")
        print(f"\ncrops: {len(frame)}  mean corr: {frame['corr'].mean():.2f}  -> {args.out}")
    else:
        print("no crops passed verification")


if __name__ == "__main__":
    main()
