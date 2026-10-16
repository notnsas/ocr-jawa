"""Inference for the v4 three-tier (top/mid/bottom) CRNN.

Same CLI shape as inference.py: EasyOCR detects text regions, then each
crop goes through the tiered model (synchronized tuple decode ->
recombine -> Latin transliteration) instead of the single-head CRNN.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from inference import (
    DEVICE,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    draw_label,
    fit_line,
    prepare_detections,
    preprocess_crop,
    transliterate,
)
from train_v4 import TieredParseqCRNN, decode_tier_batch, recombine, reverse_vocabs


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "models_v4" / "best_aksara_jawa_v4.pth"
DEFAULT_VOCAB = ROOT / "models" / "models_v4" / "tier_vocabs_v4.json"
DEFAULT_OUTPUT = ROOT / "inferences" / "ocr_result_v4.png"


def num_classes(vocab):
    return max(vocab.values()) + 1


def load_model_4(model_path, vocab_path):
    with open(vocab_path, encoding="utf-8") as file:
        vocabs = json.load(file)
    rev = reverse_vocabs(vocabs)
    model = TieredParseqCRNN(
        num_classes(vocabs["top"]),
        num_classes(vocabs["mid"]),
        num_classes(vocabs["bot"]),
    ).to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocabs, rev


def recognize_4(model, rev, image, decode="midgated"):
    """Recognize one EasyOCR crop with the tiered model."""
    gray = preprocess_crop(image)
    prepared = fit_line(gray)
    rgb = cv2.cvtColor(prepared, cv2.COLOR_GRAY2RGB)
    tensor = (
        transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
            ]
        )(Image.fromarray(rgb))
        .unsqueeze(0)
        .to(DEVICE)
    )
    with torch.inference_mode():
        log_top, log_mid, log_bot = model(tensor)
    triples = decode_tier_batch(
        log_top.cpu(), log_mid.cpu(), log_bot.cpu(), mode=decode
    )[0]
    aksara_text = recombine(
        [(rev["mid"][m], rev["top"][t], rev["bot"][b]) for t, m, b in triples]
    )
    return aksara_text, transliterate(aksara_text)


def annotate(image_path, output_path, model_path, vocab_path, decode):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    try:
        import easyocr
    except ImportError as error:
        raise RuntimeError(
            "EasyOCR is required for text-region detection. Install it with: "
            "D:\\anaconda3\\envs\\deeplearning\\python.exe -m pip install easyocr"
        ) from error

    model, vocabs, rev = load_model_4(model_path, vocab_path)
    _ = vocabs
    reader = easyocr.Reader(["en"], gpu=DEVICE.type == "cuda")
    detections = reader.readtext(image, detail=1, paragraph=False)
    regions = prepare_detections(detections, image.shape)
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    annotated_lines = []

    if not regions:
        raise RuntimeError(
            "EasyOCR found no usable text regions. Try a tighter crop or improve image contrast."
        )

    for region_index, region in enumerate(regions, 1):
        x0, y0 = region["x0"], region["y0"]
        x1, y1 = region["x1"], region["y1"]
        width, height = x1 - x0, y1 - y0
        pad_x = max(5, int(width * 0.04))
        pad_y = max(8, int(height * 0.20))
        x0 = max(0, x0 - pad_x)
        y0 = max(0, y0 - pad_y)
        x1 = min(image.shape[1], x1 + pad_x)
        y1 = min(image.shape[0], y1 + pad_y)

        aksara_text, latin_text = recognize_4(model, rev, image[y0:y1, x0:x1], decode)
        annotated_lines.append(latin_text)
        draw_label(canvas, (x0, max(0, y0 - 52)), latin_text or "[empty]")
        print(
            f"Region {region_index}: tiered Aksara={aksara_text!r} | "
            f"Latin={latin_text!r} | EasyOCR detector confidence={region['confidence']:.3f}"
        )

    print(f"Tiered Latin output: {' '.join(annotated_lines)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    print(f"Annotated image saved to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run three-tier v4 OCR with Latin annotations."
    )
    parser.add_argument("--image", required=True, type=Path, help="Input image path.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Tiered checkpoint path.",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=DEFAULT_VOCAB,
        help="Tier vocabs JSON path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Annotated output image path.",
    )
    parser.add_argument(
        "--decode-mode",
        default="midgated",
        choices=("joint", "midgated"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    annotate(args.image, args.output, args.model, args.vocab, args.decode_mode)
