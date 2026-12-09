"""Build the three assets a SyntheticDoc render needs, from our own material.

SyntheticDoc ships no assets (meshes need ARCSim, backgrounds come from ETH), so:
  * document page  -> composed from our aksara line images
  * mesh           -> curved paper sheet (.obj + UVs) generated here, standing in
                      for the ARCSim simulation output
  * background     -> one of our photos as the PBR base colour

    python scripts\\make_synthdoc_assets.py
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RENDER_DIR = ROOT / "third_party" / "SyntheticDoc" / "generation" / "rendering"

PAGE_W_M, PAGE_H_M = 0.210, 0.297  # A4


def make_page(out_path, rows=14, seed=3, width=1024, height=1448):
    """Compose a page of aksara lines from the v3 synthetic crops."""
    v3_dir = ROOT / "data" / "javanese_synthetic_dataset_v3"
    labels = pd.read_csv(v3_dir / "labels.csv", encoding="utf-8-sig")
    picks = labels.sample(min(rows, len(labels)), random_state=seed)

    page = np.full((height, width), 255, np.uint8)
    top = int(height * 0.08)
    line_h = int((height * 0.84) / max(1, len(picks)))
    rng = np.random.default_rng(seed)

    layout = []
    for index, name in enumerate(picks["filename"]):
        line = cv2.imread(str(v3_dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        if line is None:
            continue
        target_w = int(width * rng.uniform(0.72, 0.88))
        line = cv2.resize(line, (target_w, max(8, int(line_h * 0.62))),
                          interpolation=cv2.INTER_AREA)
        left = int(rng.uniform(0.06, 0.10) * width)
        y = top + index * line_h
        page[y:y + line.shape[0], left:left + line.shape[1]] = np.minimum(
            page[y:y + line.shape[0], left:left + line.shape[1]], line
        )
        layout.append({
            "text": str(picks["text"].iloc[index]),
            "source_image": str(name),
            "rect_px": [int(left), int(y), int(left + line.shape[1]), int(y + line.shape[0])],
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), page)
    return out_path, len(picks), layout


def make_mesh(out_path, nu=56, nv=78, seed=5, amp_range=(0.030, 0.055),
              sheet=(PAGE_W_M, PAGE_H_M)):
    """Curved sheet with a fold, exported as OBJ with UVs (ARCSim stand-in)."""
    rng = np.random.default_rng(seed)
    amp = rng.uniform(*amp_range)           # how far the sheet bends (metres)
    scale_h = sheet[1] / PAGE_H_M
    fold = rng.uniform(0.010, 0.020) * scale_h
    fold_x = rng.uniform(0.35, 0.65)

    verts, uvs, faces = [], [], []
    for j in range(nv + 1):
        v = j / nv
        for i in range(nu + 1):
            u = i / nu
            x = (u - 0.5) * sheet[0]
            y = (v - 0.5) * sheet[1]
            z = amp * math.sin(math.pi * u) * math.sin(math.pi * v * 0.8)
            z += 0.20 * amp * (u - 0.5)          # slight overall tilt
            z += 0.35 * amp * math.sin(math.pi * v)  # lift one long edge
            z += fold * math.exp(-((u - fold_x) ** 2) / (2 * 0.035 ** 2)) * math.sin(math.pi * v)
            z += 0.0020 * scale_h * math.sin(6.0 * math.pi * u) * math.sin(4.0 * math.pi * v)
            verts.append((x, y, z))
            uvs.append((u, v))

    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i + 1
            b = a + 1
            c = a + nu + 2
            d = a + nu + 1
            faces.append((a, d, c, b))  # wind so normals face +Z (up)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        file.write("# curved aksara page sheet (stand-in for an ARCSim mesh)\n")
        for x, y, z in verts:
            file.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            file.write(f"vt {u:.6f} {v:.6f}\n")
        for face in faces:
            file.write("f " + " ".join(f"{idx}/{idx}" for idx in face) + "\n")
    return out_path, len(verts)


SLIP_W_M, SLIP_H_M = 0.240, 0.030  # 8:1, the model canvas aspect


def make_slip_documents(out_dir, count=8, seed=11):
    """One line per sheet, with margins so it reads as paper, not a tight strip."""
    v3_dir = ROOT / "data" / "javanese_synthetic_dataset_v3"
    labels = pd.read_csv(v3_dir / "labels.csv", encoding="utf-8-sig")
    picks = labels.sample(min(count, len(labels)), random_state=seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, name in enumerate(picks["filename"]):
        line = cv2.imread(str(v3_dir / "images" / name), cv2.IMREAD_GRAYSCALE)
        if line is None:
            continue
        sheet = np.full((64, 512), 255, np.uint8)
        inner_w, inner_h = 436, 54
        resized = cv2.resize(line, (inner_w, inner_h), interpolation=cv2.INTER_AREA)
        top = (64 - inner_h) // 2
        left = (512 - inner_w) // 2
        sheet[top:top + inner_h, left:left + inner_w] = np.minimum(
            sheet[top:top + inner_h, left:left + inner_w], resized)
        target = out_dir / f"slip_{index:04d}.png"
        cv2.imwrite(str(target), sheet)
        rows.append({"document": target.name, "text": str(picks["text"].iloc[index]),
                     "source_image": str(name)})

    pd.DataFrame(rows).to_csv(out_dir / "labels.csv", index=False, encoding="utf-8-sig")
    return len(rows)


def make_background(out_dir, seed=1, size=1024):
    """One photo, downscaled, used as the PBR base colour."""
    photos = sorted((ROOT / "data" / "backgrounds").glob("*.jpg"))
    if not photos:
        raise SystemExit("No photos in data/backgrounds")
    rng = np.random.default_rng(seed)
    photo = photos[int(rng.integers(0, len(photos)))]
    image = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "basecolor.jpg"
    cv2.imwrite(str(target), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return target, photo.name


def main():
    parser = argparse.ArgumentParser(description="Build SyntheticDoc input assets.")
    parser.add_argument("--rows", type=int, default=14)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--meshes", type=int, default=8, help="How many meshes to generate.")
    parser.add_argument("--slip", action="store_true",
                        help="Build line-proportioned sheet meshes + one-line documents.")
    args = parser.parse_args()

    page, n_lines, layout = make_page(RENDER_DIR / "documents" / "aksara" / "page_0001.png",
                                      rows=args.rows, seed=args.seed)
    layout_path = page.with_suffix(".layout.json")
    layout_path.write_text(json.dumps({"page_size": [1024, 1448], "lines": layout},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"document page: {page} ({n_lines} lines) + {layout_path.name}")

    if args.slip:
        for index in range(args.meshes):
            mesh, n_verts = make_mesh(
                RENDER_DIR / "meshes" / "slip" / f"{index:05d}.obj",
                seed=200 + index, amp_range=(0.002, 0.006),
                nu=120, nv=18, sheet=(SLIP_W_M, SLIP_H_M),
            )
            print(f"slip mesh {index:02d}: {mesh.name} ({n_verts} verts)")
        n = make_slip_documents(RENDER_DIR / "documents" / "slip", count=args.meshes)
        print(f"slip documents: {n} in {RENDER_DIR / 'documents' / 'slip'}")
    else:
        for index in range(args.meshes):
            mesh, n_verts = make_mesh(
                RENDER_DIR / "meshes" / "family" / f"{index:05d}.obj", seed=100 + index
            )
            print(f"mesh {index:02d}: {mesh.name} ({n_verts} verts)")

    base, source = make_background(RENDER_DIR / "backgrounds" / "photo_table")
    print(f"background: {base} (from {source})")


if __name__ == "__main__":
    main()
