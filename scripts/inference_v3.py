"""Prompted line detection with Grounding DINO Tiny and CRNN recognition."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from inference import DEVICE, load_model, recognize


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "best_aksara_jawa_final_v2.pth"
DEFAULT_VOCAB = ROOT / "models" / "vocab_v2.json"
DEFAULT_OUTPUT = ROOT / "inferences" / "ocr_result_v3.png"
GROUNDING_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
DEFAULT_PROMPT = "handwritten Aksara Jawa sentence line."


def detect_lines(image, prompt, box_threshold, text_threshold):
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError as error:
        raise RuntimeError(
            "Grounding DINO requires transformers. Install it with: "
            "D:\\anaconda3\\envs\\deeplearning\\python.exe -m pip install transformers"
        ) from error

    detector_device = DEVICE
    detector_dtype = (
        torch.float16 if detector_device.type == "cuda" else torch.float32
    )
    processor = AutoProcessor.from_pretrained(GROUNDING_MODEL_ID)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(
        GROUNDING_MODEL_ID
    ).to(detector_device)
    detector.eval()

    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil_image, text=prompt, return_tensors="pt")
    if detector_device.type == "cuda":
        detector = detector.half()
    inputs = {
        key: (
            value.to(
                device=detector_device,
                dtype=detector_dtype if value.is_floating_point() else value.dtype,
            )
            if hasattr(value, "to")
            else value
        )
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = detector(**inputs)

    result = processor.post_process_grounded_object_detection(
        outputs,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[pil_image.size[::-1]],
    )[0]

    boxes = result["boxes"].detach().cpu().numpy()
    scores = result["scores"].detach().cpu().numpy()
    labels = result.get("text_labels", result.get("labels", []))

    detections = []
    for index, box in enumerate(boxes):
        x0, y0, x1, y1 = np.round(box).astype(int).tolist()
        x0 = max(0, min(image.shape[1] - 1, x0))
        y0 = max(0, min(image.shape[0] - 1, y0))
        x1 = max(x0 + 1, min(image.shape[1], x1))
        y1 = max(y0 + 1, min(image.shape[0], y1))
        if (x1 - x0) < 30 or (y1 - y0) < 12:
            continue
        detections.append(
            {
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "score": float(scores[index]),
                "label": str(labels[index]) if index < len(labels) else prompt,
            }
        )

    del detector, processor, outputs, inputs
    if detector_device.type == "cuda":
        torch.cuda.empty_cache()
    return sorted(detections, key=lambda item: (item["y0"], item["x0"]))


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


def annotate(image_path, output_path, model_path, vocab_path, prompt, box_threshold, text_threshold):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    detections = detect_lines(image, prompt, box_threshold, text_threshold)
    if not detections:
        raise RuntimeError(
            "Grounding DINO found no matching lines. Try prompt "
            "'handwritten text line' or lower --box-threshold."
        )

    model, idx_to_char = load_model(model_path, vocab_path)
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    outputs = []
    for index, detection in enumerate(detections, 1):
        x0, y0 = detection["x0"], detection["y0"]
        x1, y1 = detection["x1"], detection["y1"]
        width, height = x1 - x0, y1 - y0
        pad_x = max(8, int(width * 0.02))
        pad_y = max(10, int(height * 0.20))
        crop_x0 = max(0, x0 - pad_x)
        crop_y0 = max(0, y0 - pad_y)
        crop_x1 = min(image.shape[1], x1 + pad_x)
        crop_y1 = min(image.shape[0], y1 + pad_y)

        aksara_text, latin_text = recognize(
            model, idx_to_char, image[crop_y0:crop_y1, crop_x0:crop_x1]
        )
        outputs.append(latin_text)

        draw = ImageDraw.Draw(canvas)
        draw.rectangle((x0, y0, x1, y1), outline=(0, 180, 0), width=3)
        draw_label(canvas, x0, max(0, y0 - 48), latin_text)
        print(
            f"Line {index}: CRNN Aksara={aksara_text!r} | Latin={latin_text!r} | "
            f"DINO score={detection['score']:.3f} | label={detection['label']!r}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    print(f"CRNN Latin output: {' '.join(outputs)}")
    print(f"Annotated image saved to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Use a text prompt to detect Aksara Jawa lines, then recognize them with CRNN."
    )
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--box-threshold", type=float, default=0.22)
    parser.add_argument("--text-threshold", type=float, default=0.15)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    annotate(
        args.image,
        args.output,
        args.model,
        args.vocab,
        args.prompt,
        args.box_threshold,
        args.text_threshold,
    )

