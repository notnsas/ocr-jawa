"""Full synthetic training followed by head-only real-data fine-tuning using MobileCLIP2."""

import argparse
import contextlib
from datetime import datetime
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader

import train as base

# --- V3.2 PATH UPDATES ---
# --- OVERRIDE SYNTHETIC DATA PATHS TO NVMe C: DRIVE ---
fast_dir = Path(r"C:\Users\ramap\fast_dataset\javanese_synthetic_dataset_v2")

# Point to the images subfolder
base.SYNTH_V2_IMG_DIR = fast_dir / "images"

# Point to the CSV file inside the folder
# (IMPORTANT: Change "labels.csv" to whatever your CSV file is actually named!)
base.SYNTH_V2_CSV = fast_dir / "labels.csv"

# --- V3.2 PATH UPDATES ---
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "models_v3_2"
SYNTH_CHECKPOINT = MODEL_DIR / "checkpoint_synthetic_v3_2.pth"
REAL_CHECKPOINT = MODEL_DIR / "best_aksara_jawa_v3_2.pth"
SYNTH_LATEST_CHECKPOINT = MODEL_DIR / "latest_synthetic_v3_2.pth"
REAL_LATEST_CHECKPOINT = MODEL_DIR / "latest_real_v3_2.pth"
VOCAB_PATH = MODEL_DIR / "vocab_v3_2.json"

LIGHT_REAL_TRANSFORM = base.A.Compose(
    [
        base.A.Lambda(image=base.replace_background, p=0.05),
        base.A.Lambda(image=base.add_crumple_lighting, p=0.05),
        base.A.GaussianBlur(blur_limit=3, p=0.03),
        base.A.GaussNoise(var_limit=(2.0, 6.0), p=0.03),
    ]
)


# --- MOBILECLIP2 CRNN WRAPPER ---
class MobileCLIP2CRNN(nn.Module):
    """
    Adapts the MobileCLIP2 hybrid CNN-Transformer vision backbone for OCR.
    Extracts spatial features from the MCi tower and feeds them into a BiLSTM head.
    """

    def __init__(self, num_classes, hidden_size=256):
        super().__init__()

        try:
            import timm

            print("Loading genuine MobileCLIP weights via timm...")
            # Setting num_classes=0 and global_pool='' strips the standard image classifier head,
            # leaving us with the raw (B, C, H, W) spatial feature map needed for reading text sequences.
            self.cnn = timm.create_model(
                "hf_hub:apple/mobileclip_s0_timm",
                pretrained=True,
                num_classes=0,
                global_pool="",
            )

            # Dynamically grab the channel output size (usually 512 for S0)
            with torch.no_grad():
                dummy_out = self.cnn(torch.randn(1, 3, 224, 224))
            cnn_channels = dummy_out.shape[1]
        except ImportError:
            raise ImportError(
                "Oops! We need the 'timm' library to load the real MobileCLIP. Run: pip install timm"
            )

        # Standard CRNN recurrent head
        self.rnn = nn.LSTM(
            cnn_channels, hidden_size, bidirectional=True, batch_first=True
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # 1. Extract spatial features
        features = self.cnn(x)

        # Handle CNN feature map shape (B, C, H, W) -> (B, W, C)
        if len(features.shape) == 4:
            b, c, h, w = features.size()
            features = features.mean(dim=2) if h > 1 else features.squeeze(2)
            features = features.permute(0, 2, 1)

        # 2. Sequence modeling
        rnn_out, _ = self.rnn(features)

        # 3. Character classification
        output = self.fc(rnn_out)

        return output


def random_canvas_padding(image, **kwargs):
    if np.random.random() >= 0.45:
        return image
    height, width = image.shape[:2]
    scale = np.random.uniform(0.78, 1.15)
    resized = base.cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=base.cv2.INTER_AREA,
    )
    if resized.shape[1] <= width and resized.shape[0] <= height:
        canvas = np.full_like(image, 255)
        offset_x = np.random.randint(0, width - resized.shape[1] + 1)
        offset_y = np.random.randint(0, height - resized.shape[0] + 1)
        canvas[
            offset_y : offset_y + resized.shape[0],
            offset_x : offset_x + resized.shape[1],
        ] = resized
        return canvas

    max_x = max(0, resized.shape[1] - width)
    max_y = max(0, resized.shape[0] - height)
    crop_x = np.random.randint(0, max_x + 1)
    crop_y = np.random.randint(0, max_y + 1)
    return resized[crop_y : crop_y + height, crop_x : crop_x + width]


PADDED_SYNTH_TRANSFORM = base.A.Compose(
    [base.A.Lambda(image=random_canvas_padding, p=1.0), *base.albu_transform.transforms]
)
PADDED_REAL_TRANSFORM = base.A.Compose(
    [
        base.A.Lambda(image=random_canvas_padding, p=1.0),
        *LIGHT_REAL_TRANSFORM.transforms,
    ]
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune Aksara Jawa MobileCLIP2-CRNN on synthetic data, then real data."
    )
    parser.add_argument("--synthetic-epochs", type=int, default=0)
    parser.add_argument("--real-epochs", type=int, default=0)
    parser.add_argument("--synthetic-patience", type=int, default=8)
    parser.add_argument("--real-patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cnn-learning-rate", type=float, default=2e-5)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--real-cnn-learning-rate", type=float, default=1e-5)
    parser.add_argument("--real-head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--synthetic-count", type=int, default=150000)
    parser.add_argument("--manual-repeat", type=int, default=1)
    parser.add_argument("--plot-name", default="training_curves_v3_2.png")
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--start-from-pretrained", action="store_true")
    return parser.parse_args()


def load_vocab(real_texts):
    char_to_idx, idx_to_char, num_classes = base.build_or_load_vocab(
        base.SYNTH_CSV, real_texts
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(VOCAB_PATH, "w", encoding="utf-8") as file:
        json.dump(char_to_idx, file, ensure_ascii=False, indent=2)
    return char_to_idx, idx_to_char, num_classes


def load_cached_real_parts(rebuild):
    try:
        base.preload_real_dataset(rebuild=rebuild)
    except UnicodeEncodeError:
        if not base.REAL_CACHE_PATH.exists():
            raise
    with open(base.REAL_CACHE_PATH, "rb") as file:
        cached = pickle.load(file)

    if not isinstance(cached, dict):
        raise RuntimeError(
            "The real-data cache has the old format. Run with --rebuild-data first."
        )

    images = cached["images"]
    texts = cached["texts"]
    manual_count = len(cached.get("manual_files", []))
    if manual_count > len(images):
        raise RuntimeError("Manual-data count in cache exceeds cached image count.")

    if manual_count:
        return (
            images[:-manual_count],
            texts[:-manual_count],
            images[-manual_count:],
            texts[-manual_count:],
        )
    return images, texts, [], []


def configure_partial_unfreeze(model, block_count):
    """Freeze early CNN layers; keep the requested final layers trainable for MobileCLIP2."""
    cnn = model.cnn
    layer_names = [name for name, _ in cnn.named_children()]

    # Adjusted for typical vision transformer / hybrid stage names
    trainable_names = set(layer_names[-block_count:])
    trainable_description = f"last {block_count} MobileCLIP2 architectural blocks"

    for name, module in cnn.named_children():
        trainable = name in trainable_names
        for parameter in module.parameters():
            parameter.requires_grad = trainable

    for parameter in model.rnn.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    trainable_cnn = sum(p.numel() for p in cnn.parameters() if p.requires_grad)
    total_cnn = sum(p.numel() for p in cnn.parameters())
    print(
        f"Trainable CNN scope: {trainable_description} | "
        f"CNN parameters: {trainable_cnn:,}/{total_cnn:,}"
    )


def load_model_weights(model, checkpoint_path, start_from_pretrained):
    if start_from_pretrained or not checkpoint_path.exists():
        if checkpoint_path.exists():
            print(
                "Ignoring previous partial checkpoint; starting from MobileCLIP2 weights."
            )
        else:
            print("Starting from pretrained MobileCLIP2 weights.")
        return

    checkpoint = torch.load(
        checkpoint_path, map_location=base.device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state"], strict=False)
    print(f"Loaded partial-training checkpoint: {checkpoint_path}")


def make_loader(images, texts, char_to_idx, batch_size, apply_aug, aug_transform=None):
    dataset = base.NusaAksaraJavaneseDataset(
        images,
        texts,
        char_to_idx,
        base.IMAGE_HEIGHT,
        base.IMAGE_WIDTH,
        apply_aug=apply_aug,
        aug_transform=aug_transform or base.albu_transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=apply_aug,
        collate_fn=base.collate_fn,
        pin_memory=base.device.type == "cuda",
        num_workers=0,
        persistent_workers=False,
    )


def plot_training_history(histories, output_path):
    phases = list(histories)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    for phase in phases:
        history = histories[phase]
        epochs = range(1, len(history["train_loss"]) + 1)
        axes[0].plot(epochs, history["train_loss"], label=f"{phase} train")
        axes[0].plot(epochs, history["val_loss"], "--", label=f"{phase} val")
        axes[1].plot(epochs, history["train_cer"], label=f"{phase} train")
        axes[1].plot(epochs, history["val_cer"], "--", label=f"{phase} val")

    axes[0].set_title("CTC loss")
    axes[1].set_title("Character error rate")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Training curves saved to: {output_path}")


def load_synthetic_samples():
    # Hardcode the C: drive paths here
    fast_csv = Path(
        r"C:\Users\ramap\fast_dataset\javanese_synthetic_dataset_v2\labels.csv"
    )
    fast_img_dir = Path(
        r"C:\Users\ramap\fast_dataset\javanese_synthetic_dataset_v2\images"
    )

    if not fast_csv.exists():
        raise FileNotFoundError(f"Missing fast dataset: {fast_csv}")

    print(f"FORCING LOAD FROM NVMe: {fast_img_dir}")
    frame = pd.read_csv(fast_csv, encoding="utf-8-sig")
    images = [str(fast_img_dir / filename) for filename in frame["filename"]]
    return images, frame["text"].astype(str).tolist()


def make_optimizer(model, cnn_lr, head_lr):
    cnn_parameters = [p for p in model.cnn.parameters() if p.requires_grad]
    head_parameters = [p for p in model.rnn.parameters() if p.requires_grad] + [
        p for p in model.fc.parameters() if p.requires_grad
    ]

    parameter_groups = []
    if cnn_parameters:
        parameter_groups.append({"params": cnn_parameters, "lr": cnn_lr})
    if head_parameters:
        parameter_groups.append({"params": head_parameters, "lr": head_lr})
    return torch.optim.AdamW(
        parameter_groups,
        weight_decay=1e-4,
    )


def configure_full_network(model):
    for parameter in model.parameters():
        parameter.requires_grad = True
    print("Synthetic phase: full MobileCLIP2 CNN and recognition head trainable.")


def configure_head_only(model):
    for parameter in model.cnn.parameters():
        parameter.requires_grad = False
    for parameter in model.rnn.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    print("Real phase: MobileCLIP2 frozen; only BiLSTM/FC recognition head trainable.")


def train_phase(
    model,
    loader,
    optimizer,
    idx_to_char,
    epochs,
    checkpoint_path,
    validation_loader=None,
    monitor="loss",
    early_stopping_patience=8,
    latest_checkpoint_path=None,
    histories=None,
    phase_name=None,
    plot_path=None,
):
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        threshold=0.001,
        min_lr=1e-7,
    )
    best_metric = float("inf")
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_cer": [],
        "val_cer": [],
    }
    epochs_without_improvement = 0
    epoch = 0
    if latest_checkpoint_path is not None and latest_checkpoint_path.exists():
        checkpoint = torch.load(
            latest_checkpoint_path, map_location=base.device, weights_only=True
        )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        best_metric = checkpoint["best_metric"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]
        epoch = checkpoint["epoch"]
        history = checkpoint["history"]
        print(f"Resuming phase from epoch {epoch}: {latest_checkpoint_path}")
        if epochs_without_improvement >= early_stopping_patience:
            print(
                "Phase already reached early stopping at epoch; leaving it completed."
            )
            return history

    while epochs == 0 or epoch < epochs:
        epoch += 1

        # Custom mock object required since train_one_epoch likely expects `model.crnn`
        # We pass `model` directly but wrap it to act like the HubCRNN wrapper if needed by `base`.
        # Custom mock object required since train_one_epoch likely expects `model.crnn`
        # We pass `model` directly but wrap it to act like the HubCRNN wrapper if needed by `base`.
        class ModelWrapper(nn.Module):  # <-- ADDED nn.Module here
            def __init__(self, m):
                super().__init__()  # <-- ADDED super init here
                self.crnn = m

            def forward(self, x):
                return self.crnn(x)

        loss, train_cer = base.train_one_epoch(
            ModelWrapper(model) if not hasattr(model, "crnn") else model,
            loader,
            optimizer,
            idx_to_char,
            f"Phase - Epoch {epoch}",
        )

        if validation_loader is None:
            val_loss, val_cer = None, None
            metric = loss if monitor == "loss" else train_cer
        else:
            val_loss, val_cer = base.evaluate(
                ModelWrapper(model) if not hasattr(model, "crnn") else model,
                validation_loader,
                idx_to_char,
            )
            metric = val_loss if monitor == "loss" else val_cer

        history["train_loss"].append(loss)
        history["train_cer"].append(train_cer)
        history["val_loss"].append(val_loss if val_loss is not None else float("nan"))
        history["val_cer"].append(val_cer if val_cer is not None else float("nan"))

        if histories is not None and phase_name is not None:
            histories[phase_name] = history
            if plot_path is not None:
                plot_training_history(histories, plot_path)
        scheduler.step(metric)

        current_lr = "/".join(f"{group['lr']:.2e}" for group in optimizer.param_groups)
        message = f"Epoch {epoch:03d} | Loss: {loss:.4f} | Train CER: {train_cer:.4f}"
        if val_cer is not None:
            message += f" | Val CER: {val_cer:.4f}"
        print(message + f" | LR CNN/head: {current_lr}")

        improved = metric < best_metric - 1e-4
        if improved:
            best_metric = metric
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "best_metric": best_metric,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if latest_checkpoint_path is not None:
            torch.save(
                {
                    "epoch": epoch,
                    "best_metric": best_metric,
                    "epochs_without_improvement": epochs_without_improvement,
                    "history": history,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                },
                latest_checkpoint_path,
            )

        if not improved and epochs_without_improvement >= early_stopping_patience:
            print(f"Early stopping after epoch {epoch}.")
            break

    return history


def main():
    args = parse_args()
    if args.manual_repeat < 1:
        raise ValueError("--manual-repeat must be at least 1.")
    if args.synthetic_count < 1:
        raise ValueError("--synthetic-count must be at least 1.")
    if args.synthetic_epochs < 0 or args.real_epochs < 0:
        raise ValueError("Epoch limits must be 0 or greater.")
    if args.synthetic_patience < 1 or args.real_patience < 1:
        raise ValueError("Early-stopping patience values must be at least 1.")

    # MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # synthetic_rebuild = args.rebuild_data
    # if base.SYNTH_V2_CSV.exists() and not synthetic_rebuild:
    #     synthetic_rebuild = len(pd.read_csv(base.SYNTH_V2_CSV)) != args.synthetic_count
    # base.prepare_synthetic_v2(
    #     rebuild=synthetic_rebuild, target_count=args.synthetic_count
    # )

    real_train_images, real_train_texts, manual_images, manual_texts = (
        load_cached_real_parts(rebuild=args.rebuild_data)
    )
    all_real_texts = real_train_texts + manual_texts
    _, _, num_classes = load_vocab(all_real_texts)

    with open(VOCAB_PATH, encoding="utf-8") as file:
        char_to_idx = json.load(file)
    idx_to_char = {int(index): char for char, index in char_to_idx.items()}

    # Using the new MobileCLIP2 Backbone
    model = MobileCLIP2CRNN(num_classes=num_classes).to(base.device)

    load_model_weights(model, SYNTH_CHECKPOINT, args.start_from_pretrained)
    configure_full_network(model)

    synth_images, synth_texts = load_synthetic_samples()
    synth_split_rng = np.random.default_rng(2027)
    synth_indices = synth_split_rng.permutation(len(synth_images))
    synth_train_count = int(0.9 * len(synth_indices))
    synth_train_indices = synth_indices[:synth_train_count]
    synth_val_indices = synth_indices[synth_train_count:]

    synthetic_loader = make_loader(
        [synth_images[i] for i in synth_train_indices],
        [synth_texts[i] for i in synth_train_indices],
        char_to_idx,
        args.batch_size,
        apply_aug=True,
        aug_transform=PADDED_SYNTH_TRANSFORM,
    )
    synthetic_val_loader = make_loader(
        [synth_images[i] for i in synth_val_indices],
        [synth_texts[i] for i in synth_val_indices],
        char_to_idx,
        args.batch_size,
        apply_aug=False,
    )

    real_train_images = real_train_images + manual_images
    real_train_texts = real_train_texts + manual_texts

    split_rng = np.random.default_rng(2026)
    indices = split_rng.permutation(len(real_train_images))
    manual_start = len(real_train_images) - len(manual_images)
    train_count = int(0.85 * len(indices))
    train_indices = indices[:train_count]
    val_indices = indices[train_count:]

    manual_indices = train_indices[train_indices >= manual_start]
    manual_indices = np.repeat(manual_indices, args.manual_repeat)
    non_manual_train_indices = train_indices[train_indices < manual_start]
    train_indices = np.concatenate([non_manual_train_indices, manual_indices])

    real_train_loader = make_loader(
        [real_train_images[i] for i in train_indices],
        [real_train_texts[i] for i in train_indices],
        char_to_idx,
        args.batch_size,
        apply_aug=True,
        aug_transform=PADDED_REAL_TRANSFORM,
    )
    real_val_loader = make_loader(
        [real_train_images[i] for i in val_indices],
        [real_train_texts[i] for i in val_indices],
        char_to_idx,
        args.batch_size,
        apply_aug=False,
    )
    print(
        f"Real split: train={len(train_indices)} including manual={len(manual_indices)}; validation={len(val_indices)}"
    )

    synthetic_optimizer = make_optimizer(
        model, cnn_lr=args.cnn_learning_rate, head_lr=args.head_learning_rate
    )

    print("\nPHASE 1: Full-network synthetic fine-tuning (MobileCLIP2 Backbone)")
    histories = {}
    plot_path = MODEL_DIR / args.plot_name
    histories["Synthetic"] = train_phase(
        model,
        synthetic_loader,
        synthetic_optimizer,
        idx_to_char,
        args.synthetic_epochs,
        SYNTH_CHECKPOINT,
        validation_loader=synthetic_val_loader,
        monitor="loss",
        early_stopping_patience=args.synthetic_patience,
        latest_checkpoint_path=SYNTH_LATEST_CHECKPOINT,
        histories=histories,
        phase_name="Synthetic",
        plot_path=plot_path,
    )

    load_model_weights(model, SYNTH_CHECKPOINT, start_from_pretrained=False)
    configure_head_only(model)

    real_optimizer = make_optimizer(
        model, cnn_lr=args.real_cnn_learning_rate, head_lr=args.real_head_learning_rate
    )

    print("\nPHASE 2: Real head-only fine-tuning (MobileCLIP2 Frozen)")
    histories["Real"] = train_phase(
        model,
        real_train_loader,
        real_optimizer,
        idx_to_char,
        args.real_epochs,
        REAL_CHECKPOINT,
        validation_loader=real_val_loader,
        monitor="cer",
        early_stopping_patience=args.real_patience,
        latest_checkpoint_path=REAL_LATEST_CHECKPOINT,
        histories=histories,
        phase_name="Real",
        plot_path=plot_path,
    )

    plot_training_history(histories, plot_path)
    print(f"Best synthetic checkpoint: {SYNTH_CHECKPOINT}")
    print(f"Best real checkpoint: {REAL_CHECKPOINT}")


if __name__ == "__main__":
    log_dir = ROOT / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"log_model_v3_2_{datetime.now():%Y%m%d_%H%M%S}.txt"

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, text):
            for stream in self.streams:
                stream.write(text)
                stream.flush()

        def flush(self):
            for stream in self.streams:
                stream.flush()

    with log_path.open("a", encoding="utf-8") as log_file:
        with contextlib.redirect_stdout(Tee(__import__("sys").stdout, log_file)):
            with contextlib.redirect_stderr(Tee(__import__("sys").stderr, log_file)):
                print(f"Log file: {log_path}")
                main()
