"""Two-phase partial-unfreeze training for the Aksara Jawa CRNN."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader

import train as base


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "models_v2.1"
SYNTH_CHECKPOINT = MODEL_DIR / "checkpoint_synthetic_partial_v2.pth"
REAL_CHECKPOINT = MODEL_DIR / "best_aksara_jawa_partial_v2.pth"
VOCAB_PATH = MODEL_DIR / "vocab_v2.json"
LIGHT_REAL_TRANSFORM = base.A.Compose(
    [
        base.A.Lambda(image=base.replace_background, p=0.05),
        base.A.Lambda(image=base.add_crumple_lighting, p=0.05),
        base.A.GaussianBlur(blur_limit=3, p=0.03),
        base.A.GaussNoise(var_limit=(2.0, 6.0), p=0.03),
    ]
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune Aksara Jawa CRNN on synthetic data, then real data."
    )
    parser.add_argument("--synthetic-epochs", type=int, default=40)
    parser.add_argument("--real-epochs", type=int, default=100)
    parser.add_argument(
        "--unfreeze-blocks",
        type=int,
        default=4,
        choices=(3, 4, 5, 10),
        help=(
            "Unfreeze the final 3/4/5 logical CNN stages, or the final "
            "10 CNN layers, in both phases."
        ),
    )
    parser.add_argument(
        "--unfreeze-layers",
        type=int,
        choices=(5, 10),
        help="Unfreeze exactly the final N named CNN layers and freeze the rest.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cnn-learning-rate", type=float, default=2e-5)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--real-cnn-learning-rate", type=float, default=1e-5)
    parser.add_argument("--real-head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--synthetic-count", type=int, default=150000)
    parser.add_argument(
        "--manual-repeat",
        type=int,
        default=1,
        help="Repeat manual training samples this many times; validation is never repeated.",
    )
    parser.add_argument("--plot-name", default="training_curves.png")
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


def configure_partial_unfreeze(model, block_count):
    """Freeze early CNN layers; keep the requested final layers trainable."""
    cnn = model.crnn.model.cnn
    layer_names = [name for name, _ in cnn.named_children()]
    if block_count == 10:
        trainable_names = set(layer_names[-10:])
        trainable_description = "last 10 CNN layers"
    else:
        stage_names = [
            {"conv0", "relu0", "pooling0"},
            {"conv1", "relu1", "pooling1"},
            {"conv2", "batchnorm2", "relu2", "conv3", "relu3", "pooling2"},
            {"conv4", "batchnorm4", "relu4", "conv5", "relu5", "pooling3"},
            {"conv6", "batchnorm6", "relu6"},
        ]
        trainable_names = set().union(*stage_names[-block_count:])
        trainable_description = f"last {block_count}/5 logical CNN stages"
    for name, module in cnn.named_children():
        trainable = name in trainable_names
        for parameter in module.parameters():
            parameter.requires_grad = trainable

    for parameter in model.crnn.model.rnn.parameters():
        parameter.requires_grad = True

    trainable_cnn = sum(
        parameter.numel()
        for parameter in cnn.parameters()
        if parameter.requires_grad
    )
    total_cnn = sum(parameter.numel() for parameter in cnn.parameters())
    print(
        f"Trainable CNN scope: {trainable_description} | "
        f"CNN parameters: {trainable_cnn:,}/{total_cnn:,}"
    )


def configure_exact_layer_unfreeze(model, layer_count):
    """Freeze every CNN module except the final exact number of modules."""
    cnn = model.crnn.model.cnn
    layer_names = [name for name, _ in cnn.named_children()]
    if layer_count > len(layer_names):
        raise ValueError(
            f"Cannot unfreeze {layer_count} CNN layers; model has only "
            f"{len(layer_names)} named layers."
        )
    trainable_names = set(layer_names[-layer_count:])
    for name, module in cnn.named_children():
        trainable = name in trainable_names
        for parameter in module.parameters():
            parameter.requires_grad = trainable

    for parameter in model.crnn.model.rnn.parameters():
        parameter.requires_grad = True

    trainable_cnn = sum(
        parameter.numel()
        for parameter in cnn.parameters()
        if parameter.requires_grad
    )
    total_cnn = sum(parameter.numel() for parameter in cnn.parameters())
    print(
        f"Trainable CNN scope: exact last {layer_count} named layers | "
        f"CNN parameters: {trainable_cnn:,}/{total_cnn:,}"
    )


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


def make_loader(
    images,
    texts,
    char_to_idx,
    batch_size,
    apply_aug,
    aug_transform=None,
):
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
    if not base.SYNTH_V2_CSV.exists():
        raise FileNotFoundError(
            f"Missing synthetic dataset: {base.SYNTH_V2_CSV}. "
            "Run train.py --rebuild-v2-data first."
        )
    frame = pd.read_csv(base.SYNTH_V2_CSV, encoding="utf-8-sig")
    images = [
        str(base.SYNTH_V2_IMG_DIR / filename) for filename in frame["filename"]
    ]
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
    return torch.optim.AdamW(
        [
            {"params": cnn_parameters, "lr": cnn_lr},
            {"params": head_parameters, "lr": head_lr},
        ],
        weight_decay=1e-4,
    )


def train_phase(
    model,
    loader,
    optimizer,
    idx_to_char,
    epochs,
    checkpoint_path,
    validation_loader=None,
    monitor="loss",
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
    for epoch in range(1, epochs + 1):
        loss, train_cer = base.train_one_epoch(
            model, loader, optimizer, idx_to_char, f"Partial phase - Epoch {epoch}"
        )
        if validation_loader is None:
            val_loss = None
            val_cer = None
            metric = loss if monitor == "loss" else train_cer
        else:
            val_loss, val_cer = base.evaluate(model, validation_loader, idx_to_char)
            metric = val_loss if monitor == "loss" else val_cer
        history["train_loss"].append(loss)
        history["train_cer"].append(train_cer)
        history["val_loss"].append(val_loss if val_loss is not None else float("nan"))
        history["val_cer"].append(val_cer if val_cer is not None else float("nan"))
        scheduler.step(metric)
        current_lr = "/".join(
            f"{group['lr']:.2e}" for group in optimizer.param_groups
        )
        message = (
            f"Epoch {epoch:03d} | Loss: {loss:.4f} | Train CER: {train_cer:.4f}"
        )
        if val_cer is not None:
            message += f" | Val CER: {val_cer:.4f}"
        print(message + f" | LR CNN/head: {current_lr}")

        if metric < best_metric:
            best_metric = metric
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
    return history


def main():
    args = parse_args()
    if args.manual_repeat < 1:
        raise ValueError("--manual-repeat must be at least 1.")
    if args.synthetic_count < 1:
        raise ValueError("--synthetic-count must be at least 1.")
    if args.unfreeze_layers is not None:
        global MODEL_DIR, SYNTH_CHECKPOINT, REAL_CHECKPOINT, VOCAB_PATH
        MODEL_DIR = ROOT / "models" / "models_v2.2"
        SYNTH_CHECKPOINT = MODEL_DIR / "checkpoint_synthetic_partial_v2.pth"
        REAL_CHECKPOINT = MODEL_DIR / "best_aksara_jawa_partial_v2.pth"
        VOCAB_PATH = MODEL_DIR / "vocab_v2.json"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    synthetic_rebuild = args.rebuild_data
    if base.SYNTH_V2_CSV.exists() and not synthetic_rebuild:
        synthetic_rebuild = len(pd.read_csv(base.SYNTH_V2_CSV)) != args.synthetic_count
    base.prepare_synthetic_v2(
        rebuild=synthetic_rebuild,
        target_count=args.synthetic_count,
    )
    real_train_images, real_train_texts, manual_images, manual_texts = (
        load_cached_real_parts(rebuild=args.rebuild_data)
    )
    all_real_texts = real_train_texts + manual_texts
    _, _, num_classes = load_vocab(all_real_texts)
    with open(VOCAB_PATH, encoding="utf-8") as file:
        char_to_idx = json.load(file)
    idx_to_char = {int(index): char for char, index in char_to_idx.items()}

    model = base.HubCRNN(num_classes=num_classes).to(base.device)
    load_model_weights(model, SYNTH_CHECKPOINT, args.start_from_pretrained)
    if args.unfreeze_layers is None:
        configure_partial_unfreeze(model, args.unfreeze_blocks)
    else:
        configure_exact_layer_unfreeze(model, args.unfreeze_layers)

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
        aug_transform=LIGHT_REAL_TRANSFORM,
    )
    real_val_loader = make_loader(
        [real_train_images[i] for i in val_indices],
        [real_train_texts[i] for i in val_indices],
        char_to_idx,
        args.batch_size,
        apply_aug=False,
    )
    print(
        f"Real split: train={len(train_indices)} including manual={len(manual_indices)}; "
        f"validation={len(val_indices)} mixed NusaAksara/manual."
    )

    synthetic_optimizer = make_optimizer(
        model,
        cnn_lr=args.cnn_learning_rate,
        head_lr=args.head_learning_rate,
    )
    print("\nPHASE 1: Synthetic partial fine-tuning")
    histories = {}
    histories["Synthetic"] = train_phase(
        model,
        synthetic_loader,
        synthetic_optimizer,
        idx_to_char,
        args.synthetic_epochs,
        SYNTH_CHECKPOINT,
        validation_loader=synthetic_val_loader,
        monitor="loss",
    )
    load_model_weights(model, SYNTH_CHECKPOINT, start_from_pretrained=False)
    if args.unfreeze_layers is None:
        configure_partial_unfreeze(model, args.unfreeze_blocks)
    else:
        configure_exact_layer_unfreeze(model, args.unfreeze_layers)

    real_optimizer = make_optimizer(
        model,
        cnn_lr=args.real_cnn_learning_rate,
        head_lr=args.real_head_learning_rate,
    )
    print("\nPHASE 2: Real partial fine-tuning")
    histories["Real"] = train_phase(
        model,
        real_train_loader,
        real_optimizer,
        idx_to_char,
        args.real_epochs,
        REAL_CHECKPOINT,
        validation_loader=real_val_loader,
        monitor="cer",
    )
    plot_training_history(histories, MODEL_DIR / args.plot_name)
    print(f"Best synthetic checkpoint: {SYNTH_CHECKPOINT}")
    print(f"Best real checkpoint: {REAL_CHECKPOINT}")


if __name__ == "__main__":
    main()

