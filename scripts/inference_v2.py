"""Line-level Aksara Jawa inference.

EasyOCR is used only to propose text components. Components on the same
handwritten row are grouped into one line crop before CRNN recognition.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inference import DEVICE, load_model, recognize


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "best_aksara_jawa_final_v2.pth"
DEFAULT_VOCAB = ROOT / "models" / "vocab_v2.json"
DEFAULT_OUTPUT = ROOT / "inferences" / "ocr_result_v2.png"


def detect_components(image):
    try:
        import easyocr
    except ImportError as error:
        raise RuntimeError(
            "EasyOCR is required. Install it with: "
            "D:\\anaconda3\\envs\\deeplearning\\python.exe -m pip install easyocr"
        ) from error

    reader = easyocr.Reader(["en"], gpu=DEVICE.type == "cuda")
    return reader.readtext(image, detail=1, paragraph=False)


def group_line_boxes(detections, image_shape):
    """Group detector components by handwritten row, not by character."""
    height, width = image_shape[:2]
    components = []
    for points, _text, confidence in detections:
        polygon = np.asarray(points, dtype=np.int32)
        x, y, box_width, box_height = cv2.boundingRect(polygon)
        if box_width < max(12, int(width * 0.008)):
            continue
        if box_height < max(8, int(height * 0.015)):
            continue
        components.append(
            {
                "x0": x,
                "y0": y,
                "x1": x + box_width,
                "y1": y + box_height,
                "center_y": y + box_height / 2,
                "height": box_height,
                "confidence": float(confidence),
            }
        )

    components.sort(key=lambda item: (item["center_y"], item["x0"]))
    lines = []
    for component in components:
        matching_line = None
        best_distance = float("inf")
        for line in lines:
            distance = abs(component["center_y"] - line["center_y"])
            allowed = 0.55 * max(component["height"], line["height"])
            if distance <= allowed and distance < best_distance:
                matching_line = line
                best_distance = distance

        if matching_line is None:
            lines.append(
                {
                    "x0": component["x0"],
                    "y0": component["y0"],
                    "x1": component["x1"],
                    "y1": component["y1"],
                    "center_y": component["center_y"],
                    "height": component["height"],
                    "confidence": component["confidence"],
                    "count": 1,
                }
            )
        else:
            matching_line["x0"] = min(matching_line["x0"], component["x0"])
            matching_line["y0"] = min(matching_line["y0"], component["y0"])
            matching_line["x1"] = max(matching_line["x1"], component["x1"])
            matching_line["y1"] = max(matching_line["y1"], component["y1"])
            matching_line["center_y"] = (
                matching_line["center_y"] * matching_line["count"]
                + component["center_y"]
            ) / (matching_line["count"] + 1)
            matching_line["height"] = max(
                matching_line["height"], component["height"]
            )
            matching_line["confidence"] = min(
                matching_line["confidence"], component["confidence"]
            )
            matching_line["count"] += 1

    return sorted(lines, key=lambda line: (line["y0"], line["x0"]))


def draw_label(canvas, x, y, text):
    if not text:
        text = "[empty]"
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", max(22, min(42, canvas.width // 38)))
    except OSError:
        font = ImageFont.load_default()
    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    draw.rectangle((left, top, right + 5, bottom + 3), fill="white")
    draw.text((x + 2, y + 1), text, fill="black", font=font)


def annotate(image_path, output_path, model_path, vocab_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    model, idx_to_char = load_model(model_path, vocab_path)
    detections = detect_components(image)
    lines = group_line_boxes(detections, image.shape)
    if not lines:
        raise RuntimeError("No usable handwritten text lines were detected.")

    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    outputs = []
    for index, line in enumerate(lines, 1):
        line_width = line["x1"] - line["x0"]
        line_height = line["y1"] - line["y0"]
        pad_x = max(10, int(line_width * 0.02))
        pad_y = max(10, int(line_height * 0.25))
        x0 = max(0, line["x0"] - pad_x)
        y0 = max(0, line["y0"] - pad_y)
        x1 = min(image.shape[1], line["x1"] + pad_x)
        y1 = min(image.shape[0], line["y1"] + pad_y)

        aksara_text, latin_text = recognize(model, idx_to_char, image[y0:y1, x0:x1])
        outputs.append(latin_text)

        draw = ImageDraw.Draw(canvas)
        draw.rectangle((x0, y0, x1, y1), outline=(0, 180, 0), width=3)
        draw_label(canvas, x0, max(0, y0 - 48), latin_text)
        print(
            f"Line {index}: CRNN Aksara={aksara_text!r} | "
            f"Latin={latin_text!r} | detector confidence={line['confidence']:.3f}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    print(f"CRNN Latin output: {' '.join(outputs)}")
    print(f"Annotated line image saved to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect handwritten Aksara Jawa lines and recognize them with the CRNN."
    )
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    annotate(args.image, args.output, args.model, args.vocab)

