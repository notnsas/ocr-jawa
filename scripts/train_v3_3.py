"""Joint mixed synthetic+real training with real-data oversampling.

Based on train_v3 (stock Parseq CRNN backbone, fully pretrained), but instead
of two sequential phases (synthetic full-network, then real head-only), this
trains on both sources at the same time in every batch.

Why oversample: ~150k synthetic vs ~1k real means plain concatenation gives
the real data <1% of each epoch, so the model would effectively ignore it.
We repeat the real training samples so each epoch contains approximately
``--real-ratio`` real samples, while keeping per-source augmentations
(synthetic gets the heavy aug, real gets the light aug).
"""

import argparse
import contextlib
import math
import re
from datetime import datetime
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from torch.utils.data import ConcatDataset, DataLoader

import train as base

# Stock Parseq CRNN backbone (same as train_v3 / train_v2): base.HubCRNN,
# fully pretrained from baudm/parseq. No custom backbone here.


ROOT = Path(__file__).resolve().parent.parent


def resolve_paths(version):
    """All output locations for a run version (e.g. "3.3", "3.3.1").

    Lets follow-up experiments (different real-ratio, LR, ...) write to
    their own folder instead of overwriting an earlier version.
    """
    if not re.fullmatch(r"[A-Za-z0-9._-]+", version):
        raise ValueError(
            f"Invalid --out-version {version!r}; use letters, digits, '.', '_' or '-'."
        )
    model_dir = ROOT / "models" / f"models_v{version}"
    return {
        "model_dir": model_dir,
        "best": model_dir / f"best_aksara_jawa_v{version}.pth",
        "latest": model_dir / f"latest_mixed_v{version}.pth",
        "vocab": model_dir / f"vocab_v{version}.json",
        "plot_default": f"training_curves_v{version}.png",
    }
LIGHT_REAL_TRANSFORM = base.A.Compose(
    [
        base.A.Lambda(image=base.replace_background, p=0.05),
        base.A.Lambda(image=base.add_crumple_lighting, p=0.05),
        base.A.GaussianBlur(blur_limit=3, p=0.03),
        base.A.GaussNoise(var_limit=(2.0, 6.0), p=0.03),
    ]
)


def random_canvas_padding(image, **kwargs):
    """Randomly zoom out with margins or zoom in with a random crop."""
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

    # Zoom-in samples are cropped from a random location, so edge sandhangan
    # are not always presented with a large fixed margin.
    max_x = max(0, resized.shape[1] - width)
    max_y = max(0, resized.shape[0] - height)
    crop_x = np.random.randint(0, max_x + 1)
    crop_y = np.random.randint(0, max_y + 1)
    return resized[crop_y : crop_y + height, crop_x : crop_x + width]


PADDED_SYNTH_TRANSFORM = base.A.Compose(
    [base.A.Lambda(image=random_canvas_padding, p=1.0), *base.albu_transform.transforms]
)
PADDED_REAL_TRANSFORM = base.A.Compose(
    [base.A.Lambda(image=random_canvas_padding, p=1.0), *LIGHT_REAL_TRANSFORM.transforms]
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Joint synthetic+real training with real oversampling."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=0,
        help="Maximum mixed epochs; 0 means unlimited while real validation improves.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Stop after this many validation checks without real-CER improvement.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cnn-learning-rate", type=float, default=2e-5)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--synth-csv",
        type=str,
        default=r"C:\Users\ramap\fast_dataset\javanese_synthetic_dataset_v2\labels.csv",
        help="Synthetic labels CSV (SSD). No data is ever regenerated.",
    )
    parser.add_argument(
        "--synth-img-dir",
        type=str,
        default=r"C:\Users\ramap\fast_dataset\javanese_synthetic_dataset_v2\images",
        help="Synthetic images folder (SSD).",
    )
    parser.add_argument(
        "--manual-repeat",
        type=int,
        default=1,
        help="Repeat manual training samples this many times; validation is never repeated.",
    )
    parser.add_argument(
        "--real-ratio",
        type=float,
        default=0.3,
        help="Target fraction of each mixed epoch that is real data "
        "(0 < ratio < 1). Real samples are repeated to reach it. "
        "0.2-0.3 is a safe start; 0.4 pushes harder on real; "
        "0.5 risks memorizing the small real set.",
    )
    parser.add_argument(
        "--out-version",
        type=str,
        default="3.3",
        help="Version tag for all outputs (models_v<VERSION>/, checkpoints, "
        "vocab, plot, log). Use e.g. 3.3.1 for a follow-up experiment so it "
        "does not overwrite the 3.3 files.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default="",
        help="Optional warm-start weights (e.g. models/models_v3.3/ "
        "best_aksara_jawa_v3.3.pth to continue from the 3.3 best under a new "
        "--out-version). Same stock-Parseq architecture, loaded "
        "strictly. Empty means start from fully pretrained Parseq weights.",
    )
    parser.add_argument(
        "--plot-name",
        default=None,
        help="Plot filename inside the version folder; "
        "defaults to training_curves_v<VERSION>.png.",
    )
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--start-from-pretrained", action="store_true")
    return parser.parse_args()


def load_vocab(real_texts, paths):
    char_to_idx, idx_to_char, num_classes = base.build_or_load_vocab(
        base.SYNTH_CSV, real_texts
    )
    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    with open(paths["vocab"], "w", encoding="utf-8") as file:
        json.dump(char_to_idx, file, ensure_ascii=False, indent=2)
    return char_to_idx, idx_to_char, num_classes


def load_cached_real_parts(rebuild):
    try:
        base.preload_real_dataset(rebuild=rebuild)
    except UnicodeEncodeError:
        # The cache is written before its completion marker; cp1252 terminals
        # can fail only while printing that Unicode marker.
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


def load_model_weights(model, checkpoint_path, start_from_pretrained):
    if start_from_pretrained or not checkpoint_path.exists():
        if checkpoint_path.exists():
            print("Ignoring previous partial checkpoint; starting from Parseq weights.")
        else:
            print("Starting from pretrained Parseq weights.")
        return

    checkpoint = torch.load(
        checkpoint_path, map_location=base.device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state"])
    print(f"Loaded partial-training checkpoint: {checkpoint_path}")


def load_init_weights(model, init_checkpoint):
    """Warm-start from an optional same-architecture checkpoint (e.g. v3.1)."""
    if not init_checkpoint:
        print("No --init-checkpoint given; starting from pretrained weights.")
        return
    init_path = Path(init_checkpoint)
    if not init_path.exists():
        raise FileNotFoundError(f"--init-checkpoint not found: {init_path}")
    checkpoint = torch.load(init_path, map_location=base.device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    print(f"Warm-started from init checkpoint: {init_path}")


def make_dataset(images, texts, char_to_idx, apply_aug, aug_transform):
    return base.NusaAksaraJavaneseDataset(
        images,
        texts,
        char_to_idx,
        base.IMAGE_HEIGHT,
        base.IMAGE_WIDTH,
        apply_aug=apply_aug,
        aug_transform=aug_transform,
    )


def make_loader(
    images,
    texts,
    char_to_idx,
    batch_size,
    apply_aug,
    aug_transform=None,
):
    dataset = make_dataset(
        images, texts, char_to_idx, apply_aug, aug_transform or base.albu_transform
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


def make_mixed_loader(
    synth_images,
    synth_texts,
    real_images,
    real_texts,
    char_to_idx,
    batch_size,
):
    """One loader sampling both sources every batch, each with its own aug."""
    synth_dataset = make_dataset(
        synth_images, synth_texts, char_to_idx, True, PADDED_SYNTH_TRANSFORM
    )
    real_dataset = make_dataset(
        real_images, real_texts, char_to_idx, True, PADDED_REAL_TRANSFORM
    )
    mixed = ConcatDataset([synth_dataset, real_dataset])
    return DataLoader(
        mixed,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=base.collate_fn,
        pin_memory=base.device.type == "cuda",
        num_workers=0,
        persistent_workers=False,
    )


def plot_training_history(history, output_path):
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="mixed train")
    axes[0].plot(epochs, history["val_loss"], "--", label="real val")
    axes[0].plot(epochs, history["synth_val_loss"], ":", label="synth val")
    axes[1].plot(epochs, history["train_cer"], label="mixed train")
    axes[1].plot(epochs, history["val_cer"], "--", label="real val")
    axes[1].plot(epochs, history["synth_val_cer"], ":", label="synth val")

    axes[0].set_title("CTC loss (joint synthetic+real training)")
    axes[1].set_title("Character error rate")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Training curves saved to: {output_path}")


def load_synthetic_samples(csv_path, img_dir):
    csv_path = Path(csv_path)
    img_dir = Path(img_dir)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing synthetic dataset: {csv_path}.")
    print(f"Loading synthetic data from SSD: {img_dir}")
    frame = pd.read_csv(csv_path, encoding="utf-8-sig")
    images = [str(img_dir / filename) for filename in frame["filename"]]
    return images, frame["text"].astype(str).tolist()


def make_optimizer(model, cnn_lr, head_lr):
    cnn_parameters = [
        parameter
        for parameter in model.crnn.model.cnn.parameters()
        if parameter.requires_grad
    ]
    head_parameters = [
        parameter
        for parameter in model.crnn.model.rnn.parameters()
        if parameter.requires_grad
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
    print("Mixed phase: full CNN and recognition head trainable.")


def train_phase(
    model,
    loader,
    optimizer,
    idx_to_char,
    epochs,
    checkpoint_path,
    real_val_loader=None,
    synth_val_loader=None,
    early_stopping_patience=10,
    latest_checkpoint_path=None,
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
        "synth_val_loss": [],
        "train_cer": [],
        "val_cer": [],
        "synth_val_cer": [],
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
                f"Phase already reached early stopping at epoch {epoch}; "
                "leaving it completed."
            )
            return history
    while epochs == 0 or epoch < epochs:
        epoch += 1
        loss, train_cer = base.train_one_epoch(
            model, loader, optimizer, idx_to_char, f"Mixed phase - Epoch {epoch}"
        )
        # Primary signal: real validation CER (early stopping monitors this).
        val_loss, val_cer = base.evaluate(model, real_val_loader, idx_to_char)
        # Secondary signal: synthetic validation, for diagnosing drift.
        synth_val_loss, synth_val_cer = base.evaluate(
            model, synth_val_loader, idx_to_char
        )
        metric = val_cer
        history["train_loss"].append(loss)
        history["train_cer"].append(train_cer)
        history["val_loss"].append(val_loss)
        history["val_cer"].append(val_cer)
        history["synth_val_loss"].append(synth_val_loss)
        history["synth_val_cer"].append(synth_val_cer)
        if plot_path is not None:
            plot_training_history(history, plot_path)
        scheduler.step(metric)
        current_lr = "/".join(
            f"{group['lr']:.2e}" for group in optimizer.param_groups
        )
        print(
            f"Epoch {epoch:03d} | Loss: {loss:.4f} | Train CER: {train_cer:.4f} | "
            f"Real val CER: {val_cer:.4f} | Synth val CER: {synth_val_cer:.4f} | "
            f"LR CNN/head: {current_lr}"
        )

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
        if not improved:
            if epochs_without_improvement >= early_stopping_patience:
                print(
                    f"Early stopping after epoch {epoch}: real validation CER did not "
                    f"improve for {early_stopping_patience} epochs."
                )
                break
    return history


def compute_real_repeat(n_synth, n_real_base, real_ratio):
    """How many times to tile the real set so the epoch hits real_ratio."""
    repeat = math.ceil(real_ratio * n_synth / ((1.0 - real_ratio) * n_real_base))
    return max(1, repeat)


def main():
    args = parse_args()
    if args.manual_repeat < 1:
        raise ValueError("--manual-repeat must be at least 1.")
    if args.epochs < 0:
        raise ValueError("Epoch limit must be 0 or greater.")
    if args.patience < 1:
        raise ValueError("Early-stopping patience must be at least 1.")
    if not 0.0 < args.real_ratio < 1.0:
        raise ValueError("--real-ratio must be strictly between 0 and 1.")
    paths = resolve_paths(args.out_version)
    best_checkpoint = paths["best"]
    latest_checkpoint = paths["latest"]
    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    print(f"Run version: v{args.out_version} | outputs: {paths['model_dir']}")
    # Synthetic data is used as-is from the SSD; never regenerated.
    real_train_images, real_train_texts, manual_images, manual_texts = (
        load_cached_real_parts(rebuild=args.rebuild_data)
    )
    all_real_texts = real_train_texts + manual_texts
    _, _, num_classes = load_vocab(all_real_texts, paths)
    with open(paths["vocab"], encoding="utf-8") as file:
        char_to_idx = json.load(file)
    idx_to_char = {int(index): char for char, index in char_to_idx.items()}

    model = base.HubCRNN(num_classes=num_classes).to(base.device)
    if latest_checkpoint.exists() and not args.start_from_pretrained:
        # Resume path: train_phase restores model+optimizer from latest.
        print(f"Will resume mixed training from: {latest_checkpoint}")
    else:
        load_init_weights(model, args.init_checkpoint)
    configure_full_network(model)

    # Same splits as v3_1 for comparability (seeds 2027 synth / 2026 real).
    synth_images, synth_texts = load_synthetic_samples(args.synth_csv, args.synth_img_dir)
    synth_split_rng = np.random.default_rng(2027)
    synth_indices = synth_split_rng.permutation(len(synth_images))
    synth_train_count = int(0.9 * len(synth_indices))
    synth_train_indices = synth_indices[:synth_train_count]
    synth_val_indices = synth_indices[synth_train_count:]
    synth_train_images = [synth_images[i] for i in synth_train_indices]
    synth_train_texts = [synth_texts[i] for i in synth_train_indices]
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
    base_real_images = [real_train_images[i] for i in train_indices]
    base_real_texts = [real_train_texts[i] for i in train_indices]
    real_val_loader = make_loader(
        [real_train_images[i] for i in val_indices],
        [real_train_texts[i] for i in val_indices],
        char_to_idx,
        args.batch_size,
        apply_aug=False,
    )
    print(
        f"Real split: base train={len(train_indices)} including manual={len(manual_indices)}; "
        f"validation={len(val_indices)} mixed NusaAksara/manual."
    )

    # Oversample real so the mixed epoch honours --real-ratio.
    real_repeat = compute_real_repeat(
        len(synth_train_images), len(base_real_images), args.real_ratio
    )
    real_train_rep_images = base_real_images * real_repeat
    real_train_rep_texts = base_real_texts * real_repeat
    epoch_total = len(synth_train_images) + len(real_train_rep_images)
    effective_ratio = len(real_train_rep_images) / epoch_total
    print(
        f"Mixed epoch: synth={len(synth_train_images)} + "
        f"real={len(real_train_rep_images)} (base {len(base_real_images)} x{real_repeat}) "
        f"= {epoch_total} | effective real ratio={effective_ratio:.3f} "
        f"(target {args.real_ratio:.3f})"
    )
    if real_repeat > 150:
        print(
            "WARNING: real repeat is very high; the model may memorize the small "
            "real set. Consider lowering --real-ratio to 0.2-0.3."
        )

    mixed_loader = make_mixed_loader(
        synth_train_images,
        synth_train_texts,
        real_train_rep_images,
        real_train_rep_texts,
        char_to_idx,
        args.batch_size,
    )

    optimizer = make_optimizer(
        model,
        cnn_lr=args.cnn_learning_rate,
        head_lr=args.head_learning_rate,
    )
    print("\nSingle phase: joint synthetic+real training (stock Parseq, full network)")
    print(f"~{args.batch_size * args.real_ratio:.0f}/{args.batch_size} samples per "
          f"batch are real on average.")
    plot_path = paths["model_dir"] / (args.plot_name or paths["plot_default"])
    history = train_phase(
        model,
        mixed_loader,
        optimizer,
        idx_to_char,
        args.epochs,
        best_checkpoint,
        real_val_loader=real_val_loader,
        synth_val_loader=synthetic_val_loader,
        early_stopping_patience=args.patience,
        latest_checkpoint_path=latest_checkpoint,
        plot_path=plot_path,
    )
    plot_training_history(history, plot_path)
    print(f"Best mixed checkpoint (real-CER): {best_checkpoint}")
    print(f"Resume checkpoint: {latest_checkpoint}")


if __name__ == "__main__":
    _pre_parser = argparse.ArgumentParser(add_help=False)
    _pre_parser.add_argument("--out-version", default="3.3")
    _known_version, _ = _pre_parser.parse_known_args()
    log_dir = ROOT / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = (
        log_dir / f"log_model_v{_known_version.out_version}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    )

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
