"""Draw the detected line boxes back onto the page render for eyeball checking.

    python scripts\\annotate_boxes.py
"""

import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
BBOX_DIR = ROOT / "inferences" / "synthdoc_bbox"
RENDERS = ROOT / "third_party" / "SyntheticDoc" / "generation" / "rendering" / "renders"


def main():
    boxes = json.loads((BBOX_DIR / "boxes.json").read_text(encoding="utf-8"))
    by_render = {}
    for row in boxes:
        by_render.setdefault(row["render"], []).append(row)

    for render_id, rows in by_render.items():
        render_path = RENDERS / render_id / "render.png"
        render = cv2.imread(str(render_path), cv2.IMREAD_COLOR)
        if render is None:
            print(f"skip {render_id}")
            continue

        canvas = render.copy()
        for index, row in enumerate(rows):
            x, y, w, h = row["bbox_xywh_render"]
            colour = (0, 220, 0) if row["corr"] >= 0.6 else (0, 165, 255)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(canvas, f"{index} {row['corr']:.2f}", (x + 2, max(12, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)

        out = BBOX_DIR / f"boxes_on_render_{render_id}.png"
        cv2.imwrite(str(out), canvas)
        print(f"{render_id}: {len(rows)} boxes -> {out.name}")


if __name__ == "__main__":
    main()
