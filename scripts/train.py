import argparse
import io
import json
import math
import os
import pickle
import shutil
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2

cv2.setNumThreads(0)

import numpy as np
import pandas as pd
import requests
import torch
from datasets import load_dataset
from PIL import Image
from PIL import ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

import albumentations as A
import Levenshtein

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the Javanese OCR model from the notebook pipeline."
    )
    parser.add_argument(
        "--skip-optuna",
        action="store_true",
        help="Skip the Optuna sweep and use default LR/weight decay.",
    )
    parser.add_argument(
        "--stage3-only",
        action="store_true",
        help="Skip Optuna and Stages 1-2; resume directly from the Stage 3 checkpoint.",
    )
    parser.add_argument(
        "--stage2-only",
        action="store_true",
        help="Skip Optuna and Stage 1; load the Stage 1 checkpoint and run Stage 2 onward.",
    )
    parser.add_argument(
        "--optuna-trials",
        type=int,
        default=8,
        help="Number of Optuna trials to run when enabled.",
    )
    parser.add_argument(
        "--test-small-data",
        action="store_true",
        help="Use a tiny subset for quick smoke tests.",
    )
    parser.add_argument(
        "--small-limit",
        type=int,
        default=50,
        help="Number of samples to keep in test-small-data mode.",
    )
    parser.add_argument(
        "--rebuild-v2-data",
        action="store_true",
        help="Rebuild the cached v2 synthetic and real datasets.",
    )
    return parser.parse_args()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 64
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 512
DATA_LOADER_WORKERS = 2
MODEL_DIR = ROOT / "models"

DATA_DIR = ROOT / "data"
SYNTH_CSV = DATA_DIR / "javanese_synthetic_dataset" / "labels.csv"
SYNTH_IMG_DIR = DATA_DIR / "javanese_synthetic_dataset" / "images"
SYNTH_V2_DIR = DATA_DIR / "javanese_synthetic_dataset_v2"
SYNTH_V2_IMG_DIR = SYNTH_V2_DIR / "images"
SYNTH_V2_CSV = SYNTH_V2_DIR / "labels.csv"
REAL_CACHE_PATH = DATA_DIR / "real_javanese_cache.pkl"
MANUAL_DATASET_DIR = DATA_DIR / "manual_label_dataset_v1"
MANUAL_LABELS_PATH = MANUAL_DATASET_DIR / "labels.csv"
MANUAL_IMAGES_DIR = MANUAL_DATASET_DIR / "images"
VOCAB_SAVE_PATH = MODEL_DIR / "vocab_v2.json"
JAVANESE_FONT_PATH = DATA_DIR / "javanese_fonts" / "NotoSansJavanese-Regular.ttf"
REAL_ASPECT_MEAN = 9.28
REAL_ASPECT_STD = 3.12

CKPT_PHASE1 = MODEL_DIR / "checkpoint_phase1_v2.pth"
CKPT_PHASE2 = MODEL_DIR / "checkpoint_phase2_v2.pth"
CKPT_PHASE3 = MODEL_DIR / "best_aksara_jawa_final_v2.pth"


def build_or_load_vocab(synth_csv, real_texts_list):
    all_texts = []
    if Path(synth_csv).exists():
        synth_df = pd.read_csv(synth_csv, encoding="utf-8-sig")
        all_texts.extend(
            [unicodedata.normalize("NFC", str(t)) for t in synth_df["text"].dropna()]
        )

    if real_texts_list is not None:
        all_texts.extend(
            [unicodedata.normalize("NFC", str(t)) for t in real_texts_list]
        )

    unique_chars = sorted(list(set("".join(all_texts))))
    char_to_idx = {char: idx + 1 for idx, char in enumerate(unique_chars)}
    idx_to_char = {idx: char for char, idx in char_to_idx.items()}

    with open(VOCAB_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(char_to_idx, f, ensure_ascii=False, indent=2)

    num_classes = len(char_to_idx) + 1
    print(
        f"Unified Vocab built: {len(char_to_idx)} chars | Total classes: {num_classes}"
    )
    return char_to_idx, idx_to_char, num_classes


def fit_to_canvas(image, target_height=IMAGE_HEIGHT, target_width=IMAGE_WIDTH):
    """Resize without distortion and pad with white pixels to the model canvas."""
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("L"))
    else:
        image = np.asarray(image)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    source_height, source_width = image.shape[:2]
    scale = min(target_height / source_height, target_width / source_width)
    resized_width = max(1, min(target_width, round(source_width * scale)))
    resized_height = max(1, min(target_height, round(source_height * scale)))
    resized = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_AREA
    )
    canvas = np.full((target_height, target_width), 255, dtype=np.uint8)
    y_offset = (target_height - resized_height) // 2
    canvas[y_offset : y_offset + resized_height, :resized_width] = resized
    return canvas


def split_javanese_clusters(text):
    """Keep each base glyph together with its following sandhangan/pangkon."""
    javanese_marks = {
        "\uA981",
        "\uA982",
        "\uA983",
        "\uA9B3",
        "\uA9B4",
        "\uA9B6",
        "\uA9B8",
        "\uA9BA",
        "\uA9BC",
        "\uA9BD",
        "\uA9BE",
        "\uA9BF",
        "\uA9C0",
    }
    clusters = []
    current = ""
    for char in unicodedata.normalize("NFC", text):
        is_mark = (
            unicodedata.category(char) in {"Mn", "Mc"}
            or char in javanese_marks
        )
        if char == " ":
            if current:
                clusters.append(current)
                current = ""
            clusters.append(" ")
        elif is_mark:
            if current:
                current += char
        else:
            if current:
                clusters.append(current)
            current = char
    if current:
        clusters.append(current)
    return clusters


def prepare_synthetic_v2(rebuild=False, target_count=None):
    if SYNTH_V2_CSV.exists() and SYNTH_V2_IMG_DIR.exists() and not rebuild:
        print(f"Loading cached v2 synthetic dataset: {SYNTH_V2_DIR}")
        return

    print(f"Preparing v2 synthetic dataset at {SYNTH_V2_DIR}...")
    if SYNTH_V2_DIR.exists():
        shutil.rmtree(SYNTH_V2_DIR)
    SYNTH_V2_IMG_DIR.mkdir(parents=True, exist_ok=True)
    source_df = pd.read_csv(SYNTH_CSV, encoding="utf-8-sig")
    rng = np.random.default_rng(2026)
    corpus_clusters = []
    for text in source_df["text"].dropna():
        corpus_clusters.extend(split_javanese_clusters(str(text)))
        corpus_clusters.append(" ")
    font_cache = {}
    measure_image = Image.new("L", (1, 1))
    measure_draw = ImageDraw.Draw(measure_image)

    def get_font(size):
        if size not in font_cache:
            font_cache[size] = ImageFont.truetype(str(JAVANESE_FONT_PATH), size)
        return font_cache[size]

    def render_text_line(target_width, font_size, start):
        font = get_font(font_size)
        selected = []
        width = 0
        index = start % len(corpus_clusters)
        while width < target_width:
            selected.append(corpus_clusters[index])
            index = (index + 1) % len(corpus_clusters)
            candidate = "".join(selected)
            bbox = measure_draw.textbbox((0, 0), candidate, font=font)
            width = bbox[2] - bbox[0]
        text = "".join(selected).strip()
        if not text:
            raise ValueError("Synthetic text generation produced an empty label.")
        bbox = measure_draw.textbbox((0, 0), text, font=font)
        padding = 6
        image = Image.new(
            "L",
            (bbox[2] - bbox[0] + padding * 2, bbox[3] - bbox[1] + padding * 2),
            255,
        )
        ImageDraw.Draw(image).text(
            (padding - bbox[0], padding - bbox[1]), text, font=font, fill=0
        )
        return np.asarray(image), text

    rows = []
    sample_count = target_count or len(source_df)
    for index in range(sample_count):
        width_group = rng.choice(
            ["short", "medium", "full_line"], p=[0.30, 0.45, 0.25]
        )
        if width_group == "short":
            target_width = int(rng.integers(45, 121))
        elif width_group == "medium":
            target_width = int(rng.integers(121, 281))
        else:
            target_width = int(rng.integers(400, IMAGE_WIDTH - 8))

        font_size = int(
            rng.integers(34, 47) if width_group == "full_line" else rng.integers(42, 57)
        )
        rendered, text = render_text_line(
            target_width, font_size, (index * 17) % len(source_df)
        )

        # Preserve glyph proportions while varying the occupied height.
        is_full_line = width_group == "full_line"
        target_height = int(rng.integers(50, 61)) if is_full_line else int(rng.integers(42, 61))
        source_height, source_width = rendered.shape[:2]
        if is_full_line:
            # Full-line examples must occupy the model canvas horizontally.
            scale = (IMAGE_WIDTH - 4) / source_width
            while source_height * scale > IMAGE_HEIGHT - 2 and font_size > 24:
                font_size -= 2
                rendered, text = render_text_line(target_width, font_size, index * 17)
                source_height, source_width = rendered.shape[:2]
                scale = (IMAGE_WIDTH - 4) / source_width
        else:
            scale = min(target_height / source_height, target_width / source_width)
        resized_width = max(1, round(source_width * scale))
        resized_height = max(1, round(source_height * scale))
        combined = cv2.resize(
            rendered,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA,
        )
        if is_full_line and resized_height > IMAGE_HEIGHT - 2:
            resized_height = IMAGE_HEIGHT - 2
            combined = cv2.resize(
                combined,
                (resized_width, resized_height),
                interpolation=cv2.INTER_AREA,
            )
        if is_full_line:
            ink_columns = np.where(np.any(combined < 245, axis=0))[0]
            if len(ink_columns) > 0:
                combined = combined[:, ink_columns[0] : ink_columns[-1] + 1]
                combined = cv2.resize(
                    combined,
                    (IMAGE_WIDTH - 4, combined.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
                resized_width = IMAGE_WIDTH - 4
                resized_height = combined.shape[0]

        canvas = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 255, dtype=np.uint8)
        if is_full_line:
            left_margin = max(0, (IMAGE_WIDTH - resized_width) // 2)
        else:
            left_margin = int(rng.integers(0, min(13, IMAGE_WIDTH - resized_width + 1)))
        top_margin = (IMAGE_HEIGHT - resized_height) // 2
        right_edge = min(IMAGE_WIDTH, left_margin + resized_width)
        canvas[
            top_margin : top_margin + resized_height,
            left_margin:right_edge,
        ] = combined[:, : right_edge - left_margin]
        filename = f"synth_v2_{index:06d}.png"
        cv2.imwrite(str(SYNTH_V2_IMG_DIR / filename), canvas)
        rows.append({"filename": filename, "text": text})
    pd.DataFrame(rows).to_csv(SYNTH_V2_CSV, index=False, encoding="utf-8-sig")
    print(f"Prepared {len(rows)} v2 synthetic images.")


BACKGROUND_DIR = DATA_DIR / "backgrounds"
BACKGROUND_PHOTO_PROB = 0.75  # how often a photo (vs paper noise) is used


def load_backgrounds():
    """Background photos from data/backgrounds (offline + deterministic).

    Falls back to a few picsum.photos grabs only when the folder is empty, so
    training stays reproducible on a machine with no internet.
    """
    images = []
    if BACKGROUND_DIR.exists():
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for path in sorted(BACKGROUND_DIR.glob(pattern)):
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    images.append(image)
    if images:
        print(f"Backgrounds: {len(images)} photos from {BACKGROUND_DIR}")
        return images

    print(f"Backgrounds: {BACKGROUND_DIR} is empty; using paper texture only.")
    return images


demo_bgs = load_backgrounds()


def generate_paper_texture(w, h):
    bg = np.ones((h, w), dtype=np.float32) * np.random.uniform(200, 240)
    noise = np.random.randint(0, 40, (h, w))
    bg = np.clip(bg - noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(bg, (3, 3), 0)


def replace_background(image, **kwargs):
    h, w = image.shape[:2]
    if np.random.rand() < BACKGROUND_PHOTO_PROB and len(demo_bgs) > 0:
        bg = demo_bgs[np.random.randint(0, len(demo_bgs))]
        bg_h, bg_w = bg.shape[:2]
        if bg_h > h and bg_w > w:
            y = np.random.randint(0, bg_h - h)
            x = np.random.randint(0, bg_w - w)
            bg = bg[y : y + h, x : x + w]
        else:
            bg = cv2.resize(bg, (w, h))
    else:
        bg = generate_paper_texture(w, h)

    img_float = image.astype(np.float32) / 255.0
    return (bg.astype(np.float32) * img_float).astype(np.uint8)


def add_ruled_lines(image, **kwargs):
    img_copy = image.copy()
    h, w = img_copy.shape[:2]
    num_lines = np.random.randint(1, 4)
    for _ in range(num_lines):
        y = np.random.randint(0, h)
        cv2.line(img_copy, (0, y), (w, y), 120, np.random.randint(1, 3))
    return img_copy


def add_crumple_lighting(image, **kwargs):
    h, w = image.shape[:2]
    noise_size = (max(1, w // 15), max(1, h // 15))
    noise = np.random.normal(200, 40, (noise_size[1], noise_size[0])).astype(np.float32)
    noise = cv2.resize(
        cv2.GaussianBlur(noise, (5, 5), 0), (w, h), interpolation=cv2.INTER_CUBIC
    )
    shadow_mask = np.clip(noise / 255.0, 0.5, 1.1)

    img_float = image.astype(np.float32) * shadow_mask
    return np.clip(img_float, 0, 255).astype(np.uint8)


def gauss_noise(std_px_low, std_px_high, p):
    """Version-safe Gaussian noise: albumentations 2.x dropped var_limit."""
    major = int(A.__version__.split(".")[0])
    if major >= 2:
        return A.GaussNoise(
            std_range=(std_px_low / 255.0, std_px_high / 255.0), p=p
        )
    return A.GaussNoise(
        var_limit=(std_px_low ** 2, std_px_high ** 2), p=p
    )


albu_transform = A.Compose(
    [
        A.Lambda(image=replace_background, p=0.6),
        A.Lambda(image=add_ruled_lines, p=0.25),
        A.Lambda(image=add_crumple_lighting, p=0.45),
        A.OneOf(
            [
                A.GridDistortion(
                    num_steps=4,
                    distort_limit=0.1,
                    border_mode=cv2.BORDER_REPLICATE,
                    p=1.0,
                ),
                A.Perspective(scale=(0.03, 0.1), fit_output=False, p=1.0),
            ],
            p=0.35,
        ),
        A.GaussianBlur(blur_limit=3, p=0.2),
        gauss_noise(3.0, 5.0, p=0.3),
    ]
)

real_finetune_transform = A.Compose(
    [
        A.Lambda(image=replace_background, p=0.2),
        A.Lambda(image=add_crumple_lighting, p=0.2),
        A.GaussianBlur(blur_limit=3, p=0.1),
        gauss_noise(2.0, 4.0, p=0.1),
    ]
)


class NusaAksaraJavaneseDataset(Dataset):
    def __init__(
        self,
        images,
        texts,
        char_to_idx,
        img_height=32,
        img_width=1024,
        apply_aug=False,
        aug_transform=albu_transform,
    ):
        self.images = images
        self.texts = texts
        self.char_to_idx = char_to_idx
        self.apply_aug = apply_aug
        self.aug_transform = aug_transform
        self.img_height = img_height
        self.img_width = img_width

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        raw_img = self.images[idx]

        if isinstance(raw_img, (str, Path)):
            raw_img = Image.open(raw_img)

        if isinstance(raw_img, Image.Image):
            img_np = np.array(raw_img.convert("L"))
        elif isinstance(raw_img, np.ndarray):
            if raw_img.ndim == 3:
                if raw_img.shape[2] == 3:
                    img_np = cv2.cvtColor(raw_img, cv2.COLOR_RGB2GRAY)
                elif raw_img.shape[2] == 4:
                    img_np = cv2.cvtColor(raw_img, cv2.COLOR_RGBA2GRAY)
                else:
                    img_np = raw_img[:, :, 0].copy()
            else:
                img_np = raw_img.copy()
        else:
            raise TypeError(f"Unsupported image type: {type(raw_img)!r}")

        img_np = fit_to_canvas(img_np, self.img_height, self.img_width)

        if self.apply_aug:
            img_np = self.aug_transform(image=img_np)["image"]

        pil_img = Image.fromarray(img_np, mode="L").convert("RGB")
        image_tensor = self.transform(pil_img)

        text = unicodedata.normalize("NFC", str(self.texts[idx]))
        target = [self.char_to_idx[char] for char in text if char in self.char_to_idx]
        return image_tensor, torch.tensor(target, dtype=torch.long), len(target)


def collate_fn(batch):
    images, targets, target_lengths = zip(*batch)
    images = torch.stack(images, 0)
    target_lengths = torch.tensor(target_lengths, dtype=torch.long)
    flat_targets = torch.cat(targets)
    return images, flat_targets, target_lengths


class HubCRNN(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        print("Loading pre-trained CRNN from baudm/parseq...")
        self.crnn = torch.hub.load("baudm/parseq", "crnn", pretrained=True)
        self
        in_features = self.crnn.model.rnn[1].linear.in_features
        self.crnn.model.rnn[1].linear = torch.nn.Linear(
            in_features=in_features, out_features=num_classes
        )

    def forward(self, X):
        features = self.crnn.model.cnn(X)
        features = torch.nn.functional.adaptive_avg_pool2d(features, (1, None))
        features = features.squeeze(2).permute(0, 2, 1)
        x = self.crnn.model.rnn(features)
        return torch.nn.functional.log_softmax(x, dim=2)


def calculate_cer(preds, targets):
    total_cer = 0.0
    for p, t in zip(preds, targets):
        if len(t) == 0:
            continue
        distance = Levenshtein.distance(p, t)
        total_cer += distance / len(t)
    return total_cer / len(preds) if preds else 0.0


def decode_predictions(predictions, idx_to_char, blank_idx=0):
    pred_indices = torch.argmax(predictions, dim=2)
    decoded_strings = []
    for i in range(pred_indices.size(0)):
        decoded_chars = []
        prev_idx = -1
        for current_index in pred_indices[i].tolist():
            if current_index != prev_idx and current_index != blank_idx:
                decoded_chars.append(idx_to_char.get(current_index, ""))
            prev_idx = current_index
        decoded_strings.append("".join(decoded_chars))
    return decoded_strings


def decode_targets(targets, target_lengths, idx_to_char):
    decoded_strings = []
    start_index = 0
    for length in target_lengths:
        sequence = targets[start_index : start_index + length].tolist()
        decoded_strings.append("".join([idx_to_char.get(idx, "") for idx in sequence]))
        start_index += length
    return decoded_strings


def save_checkpoint(model, optimizer, epoch, best_cer, filename, scheduler=None):
    torch.save(
        {
            "epoch": epoch,
            "best_cer": best_cer,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict() if optimizer else None,
            "scheduler_state": scheduler.state_dict() if scheduler else None,
        },
        filename,
    )


def load_checkpoint(model, optimizer, filename, scheduler=None):
    if os.path.exists(filename):
        print(f"Resuming from crash! Loading checkpoint: {filename}")
        ckpt = torch.load(filename, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if optimizer and ckpt["optimizer_state"]:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if scheduler and ckpt.get("scheduler_state"):
            scheduler.load_state_dict(ckpt["scheduler_state"])
        return ckpt["epoch"], ckpt["best_cer"]
    return 1, float("inf")


class EarlyStopping:
    def __init__(self, patience=25, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_metric):
        if self.best_score is None:
            self.best_score = val_metric
        elif val_metric > self.best_score - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_metric
            self.counter = 0


loss_fn = torch.nn.CTCLoss(blank=0, zero_infinity=True)
grad_scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")


def autocast_context():
    return torch.autocast(device_type=device.type, enabled=(device.type == "cuda"))


def train_one_epoch(model, dataloader, optimizer, idx_to_char, pbar_desc="Training"):
    model.train()
    total_loss, total_cer = 0.0, 0.0
    pbar = tqdm(dataloader, desc=pbar_desc, leave=False)

    time_data_fetch = 0.0
    time_forward = 0.0
    time_backward = 0.0
    time_metrics = 0.0

    batch_start = time.time()

    for images, flat_targets, target_lengths in pbar:
        data_fetch_end = time.time()
        time_data_fetch += data_fetch_end - batch_start

        images, flat_targets = images.to(device), flat_targets.to(device)
        target_lengths = target_lengths.to(device)

        optimizer.zero_grad()

        t0_fwd = time.time()
        with autocast_context():
            preds = model(images)
            preds_permuted = preds.permute(1, 0, 2)

            T, B, _ = preds_permuted.shape
            dynamic_input_lengths = torch.full(
                size=(B,), fill_value=T, dtype=torch.long, device=device
            )

            loss = loss_fn(
                preds_permuted.float(),
                flat_targets,
                dynamic_input_lengths,
                target_lengths,
            )
        if not torch.isfinite(loss):
            print(f"Skipping non-finite loss in {pbar_desc}: {loss.item()}")
            optimizer.zero_grad(set_to_none=True)
            batch_start = time.time()
            continue
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        time_forward += time.time() - t0_fwd

        t0_bwd = time.time()
        grad_scaler.scale(loss).backward()
        grad_scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        grad_scaler.step(optimizer)
        grad_scaler.update()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        time_backward += time.time() - t0_bwd

        t0_metrics = time.time()
        total_loss += loss.item()
        pred_strs = decode_predictions(preds, idx_to_char)
        true_strs = decode_targets(flat_targets, target_lengths, idx_to_char)
        batch_cer = calculate_cer(pred_strs, true_strs)
        total_cer += batch_cer
        time_metrics += time.time() - t0_metrics

        pbar.set_postfix({"Loss": f"{loss.item():.4f}", "CER": f"{batch_cer:.4f}"})
        batch_start = time.time()

    print(
        f"\n[Epoch Profile] Data Fetch: {time_data_fetch:.2f}s | Forward: {time_forward:.2f}s | Backward: {time_backward:.2f}s | Metrics: {time_metrics:.2f}s"
    )

    return total_loss / len(dataloader), total_cer / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, idx_to_char):
    model.eval()
    total_loss, total_cer = 0.0, 0.0

    time_data_fetch = 0.0
    time_forward = 0.0
    time_metrics = 0.0

    batch_start = time.time()

    for images, flat_targets, target_lengths in dataloader:
        data_fetch_end = time.time()
        time_data_fetch += data_fetch_end - batch_start

        images, flat_targets = images.to(device), flat_targets.to(device)
        target_lengths = target_lengths.to(device)

        t0_fwd = time.time()
        with autocast_context():
            preds = model(images)
            preds_permuted = preds.permute(1, 0, 2)

            T, B, _ = preds_permuted.shape
            dynamic_input_lengths = torch.full(
                size=(B,), fill_value=T, dtype=torch.long, device=device
            )

            loss = loss_fn(
                preds_permuted.float(),
                flat_targets,
                dynamic_input_lengths,
                target_lengths,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        time_forward += time.time() - t0_fwd

        t0_metrics = time.time()
        total_loss += loss.item()
        pred_strs = decode_predictions(preds, idx_to_char)
        true_strs = decode_targets(flat_targets, target_lengths, idx_to_char)
        total_cer += calculate_cer(pred_strs, true_strs)
        time_metrics += time.time() - t0_metrics

        batch_start = time.time()

    print(
        f"[Eval Profile] Data Fetch: {time_data_fetch:.2f}s | Forward: {time_forward:.2f}s | Metrics: {time_metrics:.2f}s"
    )

    return total_loss / len(dataloader), total_cer / len(dataloader)


def load_manual_dataset():
    if not MANUAL_LABELS_PATH.exists():
        return [], []

    manual_df = pd.read_csv(MANUAL_LABELS_PATH, encoding="utf-8-sig").fillna("")
    manual_images = []
    manual_texts = []
    missing_files = []
    for row in manual_df.itertuples(index=False):
        filename = str(row.filename).strip()
        text = unicodedata.normalize("NFC", str(row.text))
        image_path = MANUAL_IMAGES_DIR / filename
        if not image_path.exists():
            missing_files.append(filename)
            continue
        if not text.strip():
            print(f"Skipping manually labeled image with empty text: {image_path}")
            continue
        try:
            with Image.open(image_path) as image:
                manual_images.append(image.convert("RGB").copy())
            manual_texts.append(text)
        except (OSError, ValueError) as error:
            print(f"Skipping unreadable manually labeled image {image_path}: {error}")

    if missing_files:
        print(
            f"Warning: {len(missing_files)} manual label rows have no image: "
            + ", ".join(missing_files)
        )
    print(f"Loaded {len(manual_images)} manually labeled real images.")
    return manual_images, manual_texts


def manual_dataset_signature():
    if not MANUAL_LABELS_PATH.exists():
        return []
    manual_df = pd.read_csv(MANUAL_LABELS_PATH, encoding="utf-8-sig").fillna("")
    return [
        str(filename).strip()
        for filename in manual_df["filename"]
        if (MANUAL_IMAGES_DIR / str(filename).strip()).exists()
    ]


def save_real_cache(image_list, text_list, manual_files=None):
    with open(REAL_CACHE_PATH, "wb") as file:
        pickle.dump(
            {
                "images": image_list,
                "texts": text_list,
                "manual_files": manual_files or [],
            },
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )


def preload_real_dataset(rebuild=False):
    if REAL_CACHE_PATH.exists() and not rebuild:
        print(f"Loading cached real dataset: {REAL_CACHE_PATH}")
        with open(REAL_CACHE_PATH, "rb") as file:
            cached = pickle.load(file)
        if isinstance(cached, dict):
            current_manual_files = manual_dataset_signature()
            if cached.get("manual_files") == current_manual_files:
                return cached["images"], cached["texts"]
            print("Manual dataset changed; rebuilding the real-data cache.")
        else:
            current_manual_files = manual_dataset_signature()
            image_list, text_list = cached
            manual_images, manual_texts = load_manual_dataset()
            image_list.extend(manual_images)
            text_list.extend(manual_texts)
            save_real_cache(image_list, text_list, current_manual_files)
            return image_list, text_list

    print("Loading NusaAksara dataset from Hugging Face...")
    ds = load_dataset("NusaAksara/NusaAksara", "default")
    jav_ds = ds["train"].filter(lambda x: x["language_label"] == "jav")
    print(f"Total Javanese samples: {len(jav_ds)}")

    print("Preloading and caching images into memory concurrently...")

    def process_item(item):
        try:
            image_data = item["image"]

            if isinstance(image_data, str):
                if image_data.startswith("http://") or image_data.startswith(
                    "https://"
                ):
                    response = requests.get(image_data, timeout=10)
                    response.raise_for_status()
                    image = Image.open(io.BytesIO(response.content)).convert("RGB")
                else:
                    image = Image.open(image_data).convert("RGB")
            elif isinstance(image_data, dict) and "path" in image_data:
                path = image_data["path"]
                if path.startswith("http://") or path.startswith("https://"):
                    response = requests.get(path, timeout=10)
                    response.raise_for_status()
                    image = Image.open(io.BytesIO(response.content)).convert("RGB")
                else:
                    image = Image.open(path).convert("RGB")
            elif hasattr(image_data, "convert"):
                image = image_data.convert("RGB")
            else:
                if isinstance(image_data, dict) and "bytes" in image_data:
                    image = Image.open(io.BytesIO(image_data["bytes"])).convert("RGB")
                else:
                    image = Image.fromarray(np.uint8(image_data)).convert("RGB")

            return image, item["transcription"]
        except Exception as e:
            print(f"Error loading image: {e}")
            return None, None

    image_list = []
    text_list = []
    max_workers = 16

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_item, item) for item in jav_ds]
        for i, future in enumerate(as_completed(futures)):
            img, txt = future.result()
            if img is not None and txt is not None:
                image_list.append(img)
                text_list.append(txt)

            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(jav_ds)} images...")

    manual_images, manual_texts = load_manual_dataset()
    image_list.extend(manual_images)
    text_list.extend(manual_texts)
    save_real_cache(image_list, text_list, manual_dataset_signature())
    print(f"âœ… Successfully preloaded and cached {len(image_list)} images!")
    return image_list, text_list


def run_optuna(num_classes, synth_loader, idx_to_char, trials=8):
    try:
        import optuna
    except ImportError:
        print("Optuna is not installed. Using default hyperparameters.")
        return 1e-3, 1e-4

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)

        temp_model = HubCRNN(num_classes=num_classes).to(device)
        optimizer = torch.optim.AdamW(
            temp_model.parameters(), lr=lr, weight_decay=weight_decay
        )

        max_epochs = 3
        cer = float("inf")
        for epoch in range(max_epochs):
            _, cer = train_one_epoch(
                temp_model,
                synth_loader,
                optimizer,
                idx_to_char,
                f"Optuna Trial {trial.number} - Epoch {epoch}",
            )
            trial.report(cer, epoch)
            if trial.should_prune():
                print(
                    f"Trial {trial.number} pruned at epoch {epoch} (CER: {cer:.4f} was too high)."
                )
                raise optuna.exceptions.TrialPruned()
        return cer

    print("\n" + "=" * 50)
    print("STARTING FAST OPTUNA TUNING")
    print("=" * 50)

    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=trials)

    print("\n" + "=" * 50)
    print("OPTUNA TUNING COMPLETE")
    print("=" * 50)
    print(f"Best CER: {study.best_trial.value:.4f}")
    print("Best Hyperparameters:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")

    return study.best_trial.params["lr"], study.best_trial.params["weight_decay"]


def main():
    args = parse_args()

    if args.test_small_data:
        print("!!! RUNNING IN SMALL DATA TEST MODE !!!")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    prepare_synthetic_v2(rebuild=args.rebuild_v2_data)
    image_list, text_list = preload_real_dataset(rebuild=args.rebuild_v2_data)

    if args.test_small_data:
        image_list = image_list[: args.small_limit]
        text_list = text_list[: args.small_limit]

    print("Building vocab...")
    t0 = time.time()
    char_to_idx, idx_to_char, num_classes = build_or_load_vocab(SYNTH_CSV, text_list)
    print(f"-> Vocab built in {time.time() - t0:.2f}s")

    print("Initializing model...")
    t0 = time.time()
    model = HubCRNN(num_classes=num_classes).to(device)
    print(f"-> Model initialized in {time.time() - t0:.2f}s")

    print("Loading synthetic dataset...")
    t0 = time.time()
    synth_df = pd.read_csv(SYNTH_V2_CSV, encoding="utf-8-sig")
    synth_img_paths = [str(SYNTH_V2_IMG_DIR / f) for f in synth_df["filename"]]
    synth_texts = synth_df["text"].tolist()

    if args.test_small_data:
        synth_img_paths, synth_texts = (
            synth_img_paths[: args.small_limit],
            synth_texts[: args.small_limit],
        )
    print(f"-> Variables loaded in {time.time() - t0:.2f}s")

    print("Creating datasets and dataloaders...")
    t0 = time.time()
    synth_dataset = NusaAksaraJavaneseDataset(
        synth_img_paths,
        synth_texts,
        char_to_idx,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        apply_aug=True,
    )
    synth_loader_workers = 0 if args.stage2_only else DATA_LOADER_WORKERS
    synth_loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "collate_fn": collate_fn,
        "pin_memory": device.type == "cuda",
        "num_workers": synth_loader_workers,
        "persistent_workers": synth_loader_workers > 0,
    }
    synth_loader = DataLoader(synth_dataset, shuffle=True, **synth_loader_kwargs)

    # Real samples are cached PIL images. On Windows, spawned workers pickle
    # those images and import NumPy/OpenCV again, which can exhaust memory.
    real_loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "collate_fn": collate_fn,
        "pin_memory": device.type == "cuda",
        "num_workers": 0,
        "persistent_workers": False,
    }

    split_rng = np.random.default_rng(2026)
    split_indices = split_rng.permutation(len(image_list))
    train_size = int(0.85 * len(split_indices))
    train_indices = split_indices[:train_size]
    val_indices = split_indices[train_size:]
    real_train_imgs = [image_list[index] for index in train_indices]
    real_train_txt = [text_list[index] for index in train_indices]
    real_val_imgs = [image_list[index] for index in val_indices]
    real_val_txt = [text_list[index] for index in val_indices]

    real_train_dataset = NusaAksaraJavaneseDataset(
        real_train_imgs,
        real_train_txt,
        char_to_idx,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        apply_aug=True,
    )
    real_val_dataset = NusaAksaraJavaneseDataset(
        real_val_imgs,
        real_val_txt,
        char_to_idx,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        apply_aug=False,
    )

    real_train_loader = DataLoader(
        real_train_dataset, shuffle=True, **real_loader_kwargs
    )
    real_val_loader = DataLoader(
        real_val_dataset, shuffle=False, **real_loader_kwargs
    )
    real_finetune_dataset = NusaAksaraJavaneseDataset(
        real_train_imgs,
        real_train_txt,
        char_to_idx,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        apply_aug=True,
        aug_transform=real_finetune_transform,
    )
    real_finetune_loader = DataLoader(
        real_finetune_dataset, shuffle=True, **real_loader_kwargs
    )
    print(f"-> Dataloaders setup in {time.time() - t0:.2f}s")

    if args.stage3_only:
        if not CKPT_PHASE3.exists():
            raise FileNotFoundError(f"Stage 3 checkpoint not found: {CKPT_PHASE3}")
        best_lr, best_wd = 1e-3, 1e-4
        print("Skipping Optuna and Stages 1-2. Resuming directly from Stage 3.")
    elif args.stage2_only:
        if not CKPT_PHASE1.exists():
            raise FileNotFoundError(
                f"Stage 1 checkpoint not found: {CKPT_PHASE1}. "
                "Run Stage 1 first or use a complete training run."
            )
        best_lr, best_wd = 1e-3, 1e-4
        print("Skipping Optuna and Stage 1. Resuming directly from Stage 2.")
    elif args.skip_optuna:
        best_lr, best_wd = 1e-3, 1e-4
        print(f"Skipping Optuna. Using defaults: lr={best_lr}, weight_decay={best_wd}")
    else:
        best_lr, best_wd = run_optuna(
            num_classes=num_classes,
            synth_loader=synth_loader,
            idx_to_char=idx_to_char,
            trials=args.optuna_trials,
        )

    print("\n" + "=" * 50)
    print("STAGE 1: Synthetic Pre-training")
    print("=" * 50)
    optim_synth = torch.optim.AdamW(
        model.parameters(), lr=best_lr, weight_decay=best_wd
    )
    synth_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim_synth,
        mode="min",
        factor=0.5,
        patience=2,
        threshold=0.001,
        min_lr=1e-6,
    )
    early_stopper = EarlyStopping(patience=7, min_delta=0.002)

    start_epoch, best_cer = load_checkpoint(
        model, optim_synth, str(CKPT_PHASE1), synth_scheduler
    )
    if args.stage3_only or args.stage2_only:
        start_epoch = 1000

    for epoch in range(start_epoch, 1000):
        t0 = time.time()
        loss, cer = train_one_epoch(
            model, synth_loader, optim_synth, idx_to_char, f"Stage 1 - Epoch {epoch}"
        )
        epoch_time = time.time() - t0
        print(
            f"Synth Epoch {epoch:03d} | Time: {epoch_time:.2f}s | Loss: {loss:.4f} | Train CER: {cer:.4f}"
        )

        synth_scheduler.step(cer)
        current_lr = optim_synth.param_groups[0]["lr"]
        print(f"Stage 1 learning rate: {current_lr:.2e}")

        if cer < best_cer:
            best_cer = cer
            save_checkpoint(
                model,
                optim_synth,
                epoch,
                best_cer,
                str(CKPT_PHASE1),
                synth_scheduler,
            )

        early_stopper(cer)
        if early_stopper.early_stop:
            print(f"Early stopping triggered at Epoch {epoch}. Moving to Stage 2...")
            break

    print("\n" + "=" * 50)
    print("STAGE 2: Real Data Head Alignment (CNN Backbone Frozen)")
    print("=" * 50)

    for param in model.crnn.model.cnn.parameters():
        param.requires_grad = False

    optim_head = torch.optim.AdamW(
        [{"params": model.crnn.model.rnn.parameters()}], lr=0.0003, weight_decay=1e-4
    )

    head_early_stopper = EarlyStopping(patience=25, min_delta=0.005)
    start_epoch, best_val_cer = load_checkpoint(model, optim_head, str(CKPT_PHASE2))
    if args.stage3_only:
        start_epoch = 1000

    for epoch in range(start_epoch, 1000):
        t0 = time.time()
        t_loss, t_cer = train_one_epoch(
            model,
            real_train_loader,
            optim_head,
            idx_to_char,
            f"Stage 2 - Epoch {epoch}",
        )
        v_loss, v_cer = evaluate(model, real_val_loader, idx_to_char)
        epoch_time = time.time() - t0

        saved_tag = ""
        if v_cer < best_val_cer:
            best_val_cer = v_cer
            save_checkpoint(model, optim_head, epoch, best_val_cer, str(CKPT_PHASE2))
            saved_tag = " -> [SAVED STAGE 2 CHECKPOINT]"

        print(
            f"Stage 2 Epoch {epoch:03d} | Time: {epoch_time:.2f}s | Train CER: {t_cer:.4f} | Val CER: {v_cer:.4f}{saved_tag}"
        )

        head_early_stopper(v_cer)
        if head_early_stopper.early_stop:
            print(f"Stage 2 Head Aligned at Epoch {epoch}. Moving to Stage 3...")
            break

    print("\n" + "=" * 50)
    print("STAGE 3: Real Data Full Fine-Tuning (Backbone Unfrozen)")
    print("=" * 50)

    for param in model.crnn.model.cnn.parameters():
        param.requires_grad = True

    optim_all = torch.optim.AdamW(
        [
            {"params": model.crnn.model.cnn.parameters(), "lr": 2e-5},
            {"params": model.crnn.model.rnn.parameters(), "lr": 1e-4},
        ],
        weight_decay=1e-4,
    )
    finetune_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim_all,
        mode="min",
        factor=0.5,
        patience=5,
        threshold=0.001,
        min_lr=[1e-6, 1e-6],
    )

    final_early_stopper = EarlyStopping(patience=100, min_delta=0.002)
    start_epoch, final_best_cer = load_checkpoint(
        model, optim_all, str(CKPT_PHASE3), finetune_scheduler
    )

    for epoch in range(start_epoch, 1000):
        t0 = time.time()
        t_loss, t_cer = train_one_epoch(
            model,
            real_finetune_loader,
            optim_all,
            idx_to_char,
            f"Stage 3 - Epoch {epoch}",
        )
        v_loss, v_cer = evaluate(model, real_val_loader, idx_to_char)
        epoch_time = time.time() - t0

        finetune_scheduler.step(v_cer)
        current_lrs = [group["lr"] for group in optim_all.param_groups]
        print(
            f"Stage 3 learning rates: CNN={current_lrs[0]:.2e}, RNN={current_lrs[1]:.2e}"
        )

        saved_tag = ""
        if v_cer < final_best_cer:
            final_best_cer = v_cer
            save_checkpoint(
                model,
                optim_all,
                epoch,
                final_best_cer,
                str(CKPT_PHASE3),
                finetune_scheduler,
            )
            saved_tag = " -> [SAVED FINAL BEST MODEL]"

        print(
            f"Stage 3 Epoch {epoch:03d} | Time: {epoch_time:.2f}s | Train CER: {t_cer:.4f} | Val CER: {v_cer:.4f}{saved_tag}"
        )

        final_early_stopper(v_cer)
        if final_early_stopper.early_stop:
            print("Early stopping triggered! Training Complete.")
            break

    print(f"\nFinal Best Validation CER: {final_best_cer:.4f}")
    print(f"Best model saved to: {CKPT_PHASE3}")


if __name__ == "__main__":
    main()

