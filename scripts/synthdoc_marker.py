"""Crop curl-kept, correctly labelled lines out of a SyntheticDoc render.

The page is rendered twice with the same mesh, the same camera and the same roll, so the two
passes are geometrically identical (the normal and UV maps come out bit-for-bit equal):

  * pass A: the photo, already on disk.
  * pass B: the same page with every line rectangle filled in one marker colour.

The marker regions bend with the paper, so a region's bounding box already spans the whole
curled line - a sagging middle or a lifted end is inside the box by construction, which no
four-corner box can promise. Lines are separated by connectivity and identified by their
vertical order, which removes any colour-coding ambiguity.

    D:\\anaconda3\\envs\\deeplearning\\python.exe scripts\\synthdoc_marker.py --sample 116
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RENDER_DIR = ROOT / "third_party" / "SyntheticDoc" / "generation" / "rendering"
LAYOUT = RENDER_DIR / "documents" / "aksara" / "page_0001.layout.json"
BLENDER = Path("D:/BlenderDL/blender-4.5.9-windows-x64/blender.exe")
OUT = ROOT / "inferences" / "synthdoc_marker"
LINE_W, LINE_H = 512, 64
MARKER_RGB = (255, 0, 0)


def build_marker_page(path, layout, pad=-4):
    width, height = layout["page_size"]
    page = np.full((height, width, 3), 255, np.uint8)
    red, green, blue = MARKER_RGB
    for line in layout["lines"]:
        x0, y0, x1, y1 = line["rect_px"]
        page[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = (blue, green, red)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), page)
    return path


def render_marker(marker_path, mesh_path, background, sample_id, camera_metadata=None):
    output_dir = RENDER_DIR / "renders_marker"
    command = [
        str(BLENDER), "--background", "--python", "single_sample_renderer.py", "--",
        "--mesh-path", str(mesh_path),
        "--document-path", str(marker_path),
        "--background-path", str(background),
        "--output-dir", str(output_dir),
        "--sample-id", str(sample_id),
    ]
    if camera_metadata is not None:
        command += ["--camera-metadata", str(camera_metadata)]
    print(f"  rendering marker pass (sample {sample_id}) ...")
    result = subprocess.run(command, cwd=str(RENDER_DIR), capture_output=True, text=True)
    folder = output_dir / f"{sample_id:07d}"
    if not (folder / "render.png").exists():
        tail = "\n".join(result.stdout.splitlines()[-6:]) or result.stderr[-400:]
        raise SystemExit(f"marker render failed for sample {sample_id}\n{tail}")
    return folder / "render.png"


def marker_blobs(marker_bgr, min_area=200):
    """One connected blob per marked line, ordered top to bottom."""
    hsv = cv2.cvtColor(marker_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = (((hue < 12) | (hue > 168)) & (sat > 90) & (val > 40)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    blobs = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < min_area:
            continue
        # Two rects that touch in page space merge into one blob and would cost a line, so cut
        # a tall blob wherever a band of rows is almost empty.
        rows = (labels[y:y + h, x:x + w] == index).sum(axis=1)
        empty = rows < max(4, 0.08 * rows.max())
        segments, start = [], 0
        for offset in range(1, len(empty) + 1):
            if offset == len(empty) or (empty[offset] and not empty[start]):
                pass
        runs, run_start = [], None
        for offset, is_empty in enumerate(empty):
            if is_empty and run_start is None:
                run_start = offset
            elif not is_empty and run_start is not None:
                runs.append((run_start, offset))
                run_start = None
        cuts = [r for r in runs if 3 <= (r[1] - r[0]) and r[0] > 2 and r[1] < len(empty) - 2]
        bounds = [0] + [int((a + b) / 2) for a, b in cuts] + [h]
        for top, bottom in zip(bounds[:-1], bounds[1:]):
            if bottom - top < 6:
                continue
            piece = labels[y + top:y + bottom, x:x + w] == index
            area_piece = int(piece.sum())
            if area_piece < min_area // 2:
                continue
            cols = np.nonzero(piece.any(axis=0))[0]
            blobs.append({"bbox": [int(x + cols.min()), int(y + top),
                                   int(cols.max() - cols.min() + 1), int(bottom - top)],
                          "area": area_piece,
                          "cy": float(y + top + (bottom - top) / 2),
                          "cx": float(x + cols.mean())})
    blobs.sort(key=lambda b: b["cy"])
    return blobs


def main():
    parser = argparse.ArgumentParser(description="Marker-pass cropping.")
    parser.add_argument("--sample", type=int, default=116)
    parser.add_argument("--mesh", type=str, default=None)
    parser.add_argument("--pad", type=int, default=6, help="Pixel padding on the photo crop.")
    parser.add_argument("--skip-render", action="store_true",
                        help="Reuse an existing marker render.")
    args = parser.parse_args()

    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    marker_path = RENDER_DIR / "documents" / "aksara_marker" / "page_marker.png"
    build_marker_page(marker_path, layout)

    meta_path = RENDER_DIR / "renders" / f"{args.sample:07d}" / "metadata.json"
    if args.mesh is not None:
        mesh_path = RENDER_DIR / "meshes" / "family" / f"{args.mesh}.obj"
    elif meta_path.exists():
        mesh_path = Path(json.loads(meta_path.read_text())["files"]["mesh"])
    else:
        mesh_path = RENDER_DIR / "meshes" / "family" / f"{args.sample % 8:05d}.obj"
    background = RENDER_DIR / "backgrounds" / "marker_grey"
    photo_path = RENDER_DIR / "renders" / f"{args.sample:07d}" / "render.png"
    if not photo_path.exists():
        raise SystemExit(f"photo render missing: {photo_path}")

    marker_render = RENDER_DIR / "renders_marker" / f"{args.sample:07d}" / "render.png"
    if not (args.skip_render and marker_render.exists()):
        marker_render = render_marker(marker_path, mesh_path, background, args.sample,
                                      camera_metadata=meta_path if meta_path.exists() else None)

    marker = cv2.imread(str(marker_render), cv2.IMREAD_COLOR)
    photo = cv2.imread(str(photo_path), cv2.IMREAD_COLOR)
    if photo.shape[:2] != marker.shape[:2]:
        raise SystemExit(f"size mismatch photo {photo.shape} vs marker {marker.shape}")

    blobs = marker_blobs(marker)
    lines = sorted(layout["lines"], key=lambda l: (l["rect_px"][1] + l["rect_px"][3]) / 2)
    print(f"  {len(blobs)} marker regions vs {len(lines)} layout lines")
    if len(blobs) != len(lines):
        print("  WARNING: count mismatch; pairing by rank from the top anyway")

    OUT.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    for rank, blob in enumerate(blobs):
        x, y, w, h = blob["bbox"]
        p = args.pad
        crop = photo[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
        blob["bbox"] = [int(x), int(y), int(w), int(h)]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (LINE_W, LINE_H), interpolation=cv2.INTER_AREA)
        line = lines[rank] if rank < len(lines) else {"text": "", "rect_px": None}
        name = f"{args.sample:07d}_r{rank:02d}.png"
        cv2.imwrite(str(OUT / name), crop)
        rows.append({"crop": name, "rank": rank, "text": line["text"],
                     "bbox_xywh_render": [x, y, w, h], "render": f"{args.sample:07d}",
                     "area": blob["area"]})
        tiles.append((rank, crop))

    if not rows:
        raise SystemExit("no regions detected")

    sheet = np.full((26 + len(tiles) * (LINE_H + 6), LINE_W + 80), 255, np.uint8)
    cv2.putText(sheet, f"sample {args.sample} - marker crops ({len(tiles)} lines)",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
    for row, (rank, crop) in enumerate(tiles):
        y = 26 + row * (LINE_H + 6)
        cv2.putText(sheet, f"{rank:02d}", (8, y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    0, 1, cv2.LINE_AA)
        sheet[y:y + LINE_H, 80:80 + LINE_W] = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sheet_path = OUT / f"marker_sheet_{args.sample:07d}.png"
    cv2.imwrite(str(sheet_path), sheet)

    annotated = photo.copy()
    for row in rows:
        x, y, w, h = row["bbox_xywh_render"]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 220, 0), 2)
        cv2.putText(annotated, str(row["rank"]), (x + 3, max(12, y + 13)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
    cv2.imwrite(str(OUT / f"boxes_marker_{args.sample:07d}.png"), annotated)

    pd.DataFrame(rows).to_csv(OUT / f"marker_crops_{args.sample:07d}.csv", index=False,
                              encoding="utf-8-sig")
    print(f"  crops -> {OUT}")
    print(f"  sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
