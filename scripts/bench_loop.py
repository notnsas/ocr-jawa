"""Phase-by-phase timing of the training loop, to find what is not the GPU.

Runs the same data pipeline and model the notebook uses and reports, per config,
the median milliseconds spent in each phase of a step:

    fetch   - waiting for the DataLoader (worker/augmentation/disk)
    h2d     - host-to-device copy of images and targets
    fwd     - forward pass + CTC loss
    bwd     - backward + optimiser step
    metrics - argmax/decode + CER (the per-batch Python work)

    python scripts/bench_loop.py

Nothing is written and no checkpoints are touched.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NB_ROOT", os.getcwd())

import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as base  # noqa: E402
import train_v3_3 as v33  # noqa: E402

SYNTH = Path(r"C:\Users\ramap\fast_dataset\javanese_synthetic_dataset_v2")
STEPS = 20
WARMUP = 4


class BaselineCRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
        )
        self.rnn = nn.LSTM(256, 256, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        f = self.cnn(x)
        f = F.adaptive_avg_pool2d(f, (1, None)).squeeze(2).permute(0, 2, 1)
        out, _ = self.rnn(f)
        return F.log_softmax(self.fc(out), dim=2)


def build(batch, workers, pin, augment=True, cache_paths=None):
    frame = pd.read_csv(SYNTH / "labels.csv", encoding="utf-8-sig")
    n = len(frame) if cache_paths is None else min(len(frame), 60000)
    images = ([str(SYNTH / "images" / name) for name in frame["filename"]][:n])
    texts = frame["text"].astype(str).tolist()[:n]
    dataset = base.NusaAksaraJavaneseDataset(
        images, texts, CHAR_TO_IDX, 64, 512, apply_aug=augment,
        aug_transform=v33.PADDED_SYNTH_TRANSFORM,
    )
    loader = DataLoader(dataset, batch_size=batch, shuffle=True,
                        collate_fn=base.collate_fn, num_workers=workers,
                        pin_memory=pin, persistent_workers=workers > 0,
                        prefetch_factor=4 if workers else None)
    return loader


def bench(label, batch, workers, pin=False, augment=True, metrics=True):
    loader = build(batch, workers, pin, augment)
    model = BaselineCRNN(NUM_CLASSES).to(base.device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.cuda.amp.GradScaler(enabled=base.device.type == "cuda")

    phases = {"fetch": [], "h2d": [], "fwd": [], "bwd": [], "metrics": []}
    iterator = iter(loader)
    for step in range(STEPS + WARMUP):
        t0 = time.perf_counter()
        try:
            images, targets, lengths = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, targets, lengths = next(iterator)
        t1 = time.perf_counter()

        images = images.to(base.device, non_blocking=pin)
        targets = targets.to(base.device)
        lengths = lengths.to(base.device)
        if base.device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        optimiser.zero_grad()
        with base.autocast_context():
            logits = model(images)
            loss = crit(logits.permute(1, 0, 2).float(), targets,
                        torch.full((images.shape[0],), logits.shape[1],
                                   dtype=torch.long, device=base.device), lengths)
        if base.device.type == "cuda":
            torch.cuda.synchronize()
        t3 = time.perf_counter()

        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimiser)
        scaler.update()
        if base.device.type == "cuda":
            torch.cuda.synchronize()
        t4 = time.perf_counter()

        if metrics:
            pred = base.decode_predictions(logits, IDX_TO_CHAR)
            truth = base.decode_targets(targets, lengths, IDX_TO_CHAR)
            base.calculate_cer(pred, truth)
        t5 = time.perf_counter()

        if step >= WARMUP:
            phases["fetch"].append(t1 - t0)
            phases["h2d"].append(t2 - t1)
            phases["fwd"].append(t3 - t2)
            phases["bwd"].append(t4 - t3)
            phases["metrics"].append(t5 - t4)

    med = {k: statistics.median(v) * 1000 for k, v in phases.items()}
    total = sum(med.values())
    print(f"{label:<34} total {total:7.1f} ms | "
          + " | ".join(f"{k} {med[k]:6.1f}" for k in phases)
          + f" | steps/s {1000 / total:5.2f}")
    del model
    if base.device.type == "cuda":
        torch.cuda.empty_cache()
    return total


if __name__ == "__main__":
    frame = pd.read_csv(SYNTH / "labels.csv", encoding="utf-8-sig")
    CHAR_TO_IDX, IDX_TO_CHAR, NUM_CLASSES = base.build_or_load_vocab(
        SYNTH / "labels.csv", frame["text"].astype(str).tolist()[:200])
    print(f"device {base.device} | steps measured {STEPS} (after {WARMUP} warmup)\n")

    bench("workers=0  batch=64", 64, 0)
    bench("workers=4  batch=64", 64, 4)
    bench("workers=8  batch=64", 64, 8)
    bench("workers=4  batch=128", 128, 4)
    bench("workers=4  batch=64 pinmem", 64, 4, pin=True)
    bench("workers=4  batch=64 NO-AUG", 64, 4, augment=False)
    bench("workers=4  batch=64 NO-METRIC", 64, 4, metrics=False)


def bench_mixed(label, batch, workers, pin):
    """Exactly the notebook's loader: synth + real tiled to a 0.4 real ratio."""
    frame = pd.read_csv(SYNTH / "labels.csv", encoding="utf-8-sig")
    syn_images = [str(SYNTH / "images" / n) for n in frame["filename"]]
    syn_texts = frame["text"].astype(str).tolist()
    real_paths = sorted(str(p) for p in
                        (Path("inferences/notebook_v6/real_lines")).glob("line_*.png"))
    import pickle
    with open("data/real_javanese_cache.pkl", "rb") as fh:
        cache = pickle.load(fh)
    manual = len(cache.get("manual_files", []))
    real_texts = cache["texts"]
    idx = list(range(824))
    real_images = [real_paths[i] for i in idx]
    real_texts = [real_texts[i] for i in idx]
    repeat = v33.compute_real_repeat(len(syn_images), len(real_images), 0.4)
    mixed = v33.make_mixed_loader(syn_images, syn_texts,
                                  real_images * repeat, real_texts * repeat,
                                  CHAR_TO_IDX, batch)
    loader = DataLoader(mixed.dataset, batch_size=batch, shuffle=True,
                        collate_fn=base.collate_fn, num_workers=workers,
                        pin_memory=pin, persistent_workers=workers > 0,
                        prefetch_factor=4 if workers else None)
    model = BaselineCRNN(NUM_CLASSES).to(base.device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.cuda.amp.GradScaler(enabled=base.device.type == "cuda")
    phases = {k: [] for k in ("fetch", "h2d", "fwd", "bwd", "metrics")}
    it = iter(loader)
    for step in range(STEPS + WARMUP):
        t0 = time.perf_counter()
        try:
            images, targets, lengths = next(it)
        except StopIteration:
            it = iter(loader)
            images, targets, lengths = next(it)
        t1 = time.perf_counter()
        images = images.to(base.device, non_blocking=pin)
        targets = targets.to(base.device); lengths = lengths.to(base.device)
        if base.device.type == "cuda": torch.cuda.synchronize()
        t2 = time.perf_counter()
        optimiser.zero_grad()
        with base.autocast_context():
            logits = model(images)
            loss = crit(logits.permute(1, 0, 2).float(), targets,
                        torch.full((images.shape[0],), logits.shape[1], dtype=torch.long,
                                   device=base.device), lengths)
        if base.device.type == "cuda": torch.cuda.synchronize()
        t3 = time.perf_counter()
        scaler.scale(loss).backward(); scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimiser); scaler.update()
        if base.device.type == "cuda": torch.cuda.synchronize()
        t4 = time.perf_counter()
        base.calculate_cer(base.decode_predictions(logits, IDX_TO_CHAR),
                           base.decode_targets(targets, lengths, IDX_TO_CHAR))
        t5 = time.perf_counter()
        if step >= WARMUP:
            for key, value in zip(phases, (t1-t0, t2-t1, t3-t2, t4-t3, t5-t4)):
                phases[key].append(value)
    med = {k: statistics.median(v) * 1000 for k, v in phases.items()}
    total = sum(med.values())
    print(f"{label:<34} total {total:7.1f} ms | "
          + " | ".join(f"{k} {med[k]:6.1f}" for k in phases)
          + f" | steps/s {1000/total:5.2f}  ({len(loader)} steps/epoch)")
