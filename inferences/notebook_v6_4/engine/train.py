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

ROOT = Path(os.environ.get("NB_ROOT", Path.cwd())).resolve()  # exported by the notebook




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
