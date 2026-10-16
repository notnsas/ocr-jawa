"""Three-tier (top/mid/bottom) Javanese OCR with joint mixed training.

Architecture: stock Parseq CNN backbone (fully pretrained) ->
AdaptiveAvgPool2d((3, None)) spatial bands (top/middle/bottom rows) ->
shared BiLSTM -> three independent CTC heads, one per tier.

Labels: each Javanese cluster (base char + its marks) decomposes into
(mid, top, bottom). Tiers use SPACE (id 1) where a cluster has no mark;
CTC blank is id 0. Multi-mark clusters (e.g. wulu+cecak) are combo
classes. All three tiers share the target length (#clusters), decoded
with a synchronized joint-blank rule and recombined to text.

Training reuses the v3.3 joint mixed synthetic+real recipe (same splits,
oversampled real, dual validation). Primary metric is the recombined
real-val string CER, directly comparable with v3.3/v3.3.1.
"""

import argparse
import contextlib
import math
import re
import unicodedata
from datetime import datetime
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from torchvision import transforms
from tqdm.auto import tqdm

import train as base


ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Tier definitions. Non-ASCII code points are written as escapes on purpose:
# a previous mojibake incident corrupted literal Javanese in source files.
# ---------------------------------------------------------------------------
TOP_SINGLES = ["\ua9b6", "\ua9bc", "\ua9ba", "\ua981", "\ua982"]
TOP_COMBOS = [
    ("\ua9b6", "\ua981"),
    ("\ua9bc", "\ua981"),
    ("\ua9bc", "\ua982"),
    ("\ua9ba", "\ua981"),
    ("\ua9b6", "\ua982"),
    ("\ua9ba", "\ua982"),
]
BOT_SINGLES = ["\ua9b8", "\ua9bd", "\ua9be", "\ua9bf"]
BOT_COMBOS = [("\ua9bf", "\ua9b8")]
TOP_SET = set(TOP_SINGLES)
BOT_SET = set(BOT_SINGLES)
TOP_TUPLES = [()] + [(c,) for c in TOP_SINGLES] + list(TOP_COMBOS)
BOT_TUPLES = [()] + [(c,) for c in BOT_SINGLES] + list(BOT_COMBOS)
# Lone ("\ua9bc", "\ua9bc") occurs once in the real corpus (label noise);
# normalize it to a single pepet and count occurrences.
DUP_TOP_NORMALIZE = {("\ua9bc", "\ua9bc"): ("\ua9bc",)}
TOP_TUPLE_SET = set(TOP_TUPLES)
BOT_TUPLE_SET = set(BOT_TUPLES)

CTC_BLANK = 0
TIER_SPACE = 1


def resolve_paths(version):
    """All output locations for a run version (e.g. "4", "4.1")."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", version):
        raise ValueError(
            f"Invalid --out-version {version!r}; use letters, digits, '.', '_' or '-'."
        )
    model_dir = ROOT / "models" / f"models_v{version}"
    return {
        "model_dir": model_dir,
        "best": model_dir / f"best_aksara_jawa_v{version}.pth",
        "latest": model_dir / f"latest_mixed_v{version}.pth",
        "vocab": model_dir / f"tier_vocabs_v{version}.json",
        "plot_default": f"training_curves_v{version}.png",
    }


def decompose(text, dup_counter=None):
    """Split NFC text into (mid_char, top_tuple, bot_tuple) clusters."""
    text = unicodedata.normalize("NFC", str(text))
    clusters = []
    cur = None  # [mid, top_list, bot_list]

    def flush():
        if cur is None:
            return
        mid, top, bot = cur[0], tuple(cur[1]), tuple(cur[2])
        if top in DUP_TOP_NORMALIZE:
            top = DUP_TOP_NORMALIZE[top]
            if dup_counter is not None:
                dup_counter[0] += 1
        if top not in TOP_TUPLE_SET:
            raise ValueError(f"Unknown top mark tuple {top!r} in {text!r}.")
        if bot not in BOT_TUPLE_SET:
            raise ValueError(f"Unknown bottom mark tuple {bot!r} in {text!r}.")
        clusters.append((mid, top, bot))

    for char in text:
        if char in TOP_SET or char in BOT_SET:
            if cur is None:
                cur = ["", [], []]  # pathological leading mark; mid = SPACE
            if char in TOP_SET:
                cur[1].append(char)
            else:
                cur[2].append(char)
            continue
        flush()
        cur = [char, [], []]
    flush()
    return clusters


def recombine(clusters):
    """Rebuild text from (mid_str, top_str, bot_str) clusters.

    Uses canonical tier order (mid, then top marks, then bottom marks).
    Javanese marks carry no canonical combining class, so source texts
    with bottom-before-top encounter order (e.g. base+cakra+wulu)
    normalize to base+wulu+cakra here. Predictions and targets are both
    compared in this canonical space, so the metric stays consistent;
    shaping engines render either order equivalently.
    """
    return "".join(mid + top + bot for mid, top, bot in clusters)


def build_tier_vocabs(synth_texts, real_texts):
    """Char/tuple -> id maps. Id 0 is CTC blank, 1 is tier SPACE."""
    mid_chars = set()
    for text in list(synth_texts) + list(real_texts):
        for mid, _, _ in decompose(text):
            if mid:
                mid_chars.add(mid)
    top_to_id = {"": TIER_SPACE}
    for single in TOP_SINGLES:
        top_to_id[single] = len(top_to_id) + 1
    for combo in TOP_COMBOS:
        top_to_id["".join(combo)] = len(top_to_id) + 1
    bot_to_id = {"": TIER_SPACE}
    for single in BOT_SINGLES:
        bot_to_id[single] = len(bot_to_id) + 1
    for combo in BOT_COMBOS:
        bot_to_id["".join(combo)] = len(bot_to_id) + 1
    mid_to_id = {"": TIER_SPACE}
    for char in sorted(mid_chars):
        mid_to_id[char] = len(mid_to_id) + 1
    return {"top": top_to_id, "mid": mid_to_id, "bot": bot_to_id}


def num_classes(vocab):
    return max(vocab.values()) + 1  # ids are dense from 1; 0 is blank


def clusters_to_ids(clusters, vocabs):
    top_ids, mid_ids, bot_ids = [], [], []
    for mid, top, bot in clusters:
        top_ids.append(vocabs["top"]["".join(top)])
        mid_ids.append(vocabs["mid"][mid])
        bot_ids.append(vocabs["bot"]["".join(bot)])
    return top_ids, mid_ids, bot_ids


def reverse_vocabs(vocabs):
    rev = {}
    for tier, mapping in vocabs.items():
        inv = {idx: key for key, idx in mapping.items()}
        inv[CTC_BLANK] = ""  # per-tier blanks inside triples emit nothing
        rev[tier] = inv
    return rev


class TieredParseqCRNN(nn.Module):
    """Parseq CNN -> 3 spatial bands -> shared BiLSTM -> 3 CTC heads."""

    def __init__(self, n_top, n_mid, n_bot, lstm_hidden=256):
        super().__init__()
        print("Loading pre-trained Parseq CNN backbone...")
        parseq = torch.hub.load("baudm/parseq", "crnn", pretrained=True)
        self.cnn = parseq.model.cnn
        del parseq
        with torch.no_grad():
            probe = self.cnn(
                torch.zeros(1, 3, base.IMAGE_HEIGHT, base.IMAGE_WIDTH)
            )
        _, feat_c, feat_h, feat_w = probe.shape
        print(
            f"Parseq CNN features: C={feat_c} H={feat_h} W={feat_w} "
            f"(bands pool to 3 rows, T={feat_w} steps)"
        )
        self.pool = nn.AdaptiveAvgPool2d((3, None))
        self.rnn = nn.LSTM(
            3 * feat_c,
            lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.head_top = nn.Linear(2 * lstm_hidden, n_top)
        self.head_mid = nn.Linear(2 * lstm_hidden, n_mid)
        self.head_bot = nn.Linear(2 * lstm_hidden, n_bot)

    def forward(self, images):
        feats = self.cnn(images)
        bands = self.pool(feats)  # (B, C, 3, W)
        seq = bands.reshape(bands.size(0), -1, bands.size(3)).permute(0, 2, 1)
        out, _ = self.rnn(seq)
        return (
            torch.nn.functional.log_softmax(self.head_top(out), dim=2),
            torch.nn.functional.log_softmax(self.head_mid(out), dim=2),
            torch.nn.functional.log_softmax(self.head_bot(out), dim=2),
        )


class TieredDataset(Dataset):
    """Precomputed tier-id sequences with per-source augmentation."""

    def __init__(self, images, tier_ids, apply_aug, aug_transform):
        self.images = images
        self.tier_ids = tier_ids  # list of (top, mid, bot) id lists
        self.apply_aug = apply_aug
        self.aug_transform = aug_transform
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        raw = self.images[idx]
        if isinstance(raw, (str, Path)):
            raw = base.Image.open(raw)
        if isinstance(raw, base.Image.Image):
            image = np.array(raw.convert("L"))
        elif isinstance(raw, np.ndarray):
            if raw.ndim == 3:
                if raw.shape[2] == 3:
                    image = base.cv2.cvtColor(raw, base.cv2.COLOR_RGB2GRAY)
                elif raw.shape[2] == 4:
                    image = base.cv2.cvtColor(raw, base.cv2.COLOR_RGBA2GRAY)
                else:
                    image = raw[:, :, 0].copy()
            else:
                image = raw.copy()
        else:
            raise TypeError(f"Unsupported image type: {type(raw)!r}")
        image = base.fit_to_canvas(image, base.IMAGE_HEIGHT, base.IMAGE_WIDTH)
        if self.apply_aug:
            image = self.aug_transform(image=image)["image"]
        gray = image if image.ndim == 2 else image[:, :, 0]
        pil_img = base.Image.fromarray(gray).convert("RGB")
        tensor = self.transform(pil_img)
        top, mid, bot = self.tier_ids[idx]
        length = len(mid)
        return (
            tensor,
            torch.tensor(top, dtype=torch.long),
            torch.tensor(mid, dtype=torch.long),
            torch.tensor(bot, dtype=torch.long),
            length,
        )


def collate_v4(batch):
    images, tops, mids, bots, lengths = zip(*batch)
    images = torch.stack(images, 0)
    return (
        images,
        torch.cat(tops),
        torch.cat(mids),
        torch.cat(bots),
        torch.tensor(lengths, dtype=torch.long),
    )


def collapse_joint(top_ids, mid_ids, bot_ids):
    """Reference rule: triple per step unless all-blank; collapse repeats."""
    seq = []
    prev = None
    for triple in zip(top_ids, mid_ids, bot_ids):
        key = 0 if triple == (0, 0, 0) else triple
        if key != 0 and key != prev:
            seq.append(key)
        prev = key
    return seq


def collapse_sequence(top_ids, mid_ids, bot_ids, mode="midgated"):
    """Decode one id-triple stream with the chosen rule."""
    if mode == "midgated":
        return _collapse_midgated(
            list(top_ids), list(mid_ids), list(bot_ids)
        )
    return collapse_joint(top_ids, mid_ids, bot_ids)


def decode_tier_batch(log_top, log_mid, log_bot, mode="midgated"):
    """Tier-triple decode. Modes:

    joint: emit a triple per timestep unless all-blank; collapse only
        identical consecutive triples (reference rule).
    midgated: group timesteps by MID identity; first non-blank/non-SPACE
        mark wins per tier; all-blank timesteps are boundaries. Fixes
        jitter-split repeats and cross-tier emission offsets.
    """
    pred_t = log_top.argmax(dim=-1).tolist()
    pred_m = log_mid.argmax(dim=-1).tolist()
    pred_b = log_bot.argmax(dim=-1).tolist()
    decoded = []
    for t_ids, m_ids, b_ids in zip(pred_t, pred_m, pred_b):
        decoded.append(collapse_sequence(t_ids, m_ids, b_ids, mode=mode))
    return decoded


def _collapse_midgated(top_ids, mid_ids, bot_ids):
    """Group adjacent steps by MID; first real mark wins per tier.

    A mark arriving before its base opens a mid-less run that adopts the
    base when it lands; all-blank steps are boundaries. Genuine repeats
    without a blank gap collapse like standard CTC.
    """
    seq = []
    cur_mid = None
    cur_top = TIER_SPACE
    cur_bot = TIER_SPACE
    open_run = False

    def flush():
        if open_run and cur_mid not in (None, CTC_BLANK):
            seq.append((cur_top, cur_mid, cur_bot))

    for tv, mv, bv in zip(top_ids, mid_ids, bot_ids):
        if tv == CTC_BLANK and mv == CTC_BLANK and bv == CTC_BLANK:
            flush()
            cur_mid, cur_top, cur_bot, open_run = None, TIER_SPACE, TIER_SPACE, False
            continue
        if open_run and mv != CTC_BLANK and mv != cur_mid and cur_mid is not None:
            flush()
            cur_mid, cur_top, cur_bot, open_run = None, TIER_SPACE, TIER_SPACE, False
        if not open_run:
            cur_mid = mv if mv != CTC_BLANK else None
            cur_top, cur_bot, open_run = TIER_SPACE, TIER_SPACE, True
        if mv != CTC_BLANK and cur_mid is None:
            cur_mid = mv  # mark-first opener adopts its base
        if tv not in (CTC_BLANK, TIER_SPACE) and cur_top == TIER_SPACE:
            cur_top = tv
        if bv not in (CTC_BLANK, TIER_SPACE) and cur_bot == TIER_SPACE:
            cur_bot = bv
    flush()
    return seq


def calc_tuple_cer(preds, targets):
    """Mean edit distance over id-tuple sequences (their unified CER)."""
    total, count = 0.0, 0
    for pred, target in zip(preds, targets):
        m, n = len(pred), len(target)
        prev = list(range(n + 1))
        for i in range(1, m + 1):
            cur = [i] + [0] * n
            for j in range(1, n + 1):
                cost = 0 if pred[i - 1] == target[j - 1] else 1
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            prev = cur
        if n:
            total += prev[n] / n
            count += 1
    return total / count if count else 0.0


def split_targets(flat, lengths):
    seqs, start = [], 0
    for length in lengths.tolist():
        seqs.append(flat[start : start + length].tolist())
        start += length
    return seqs


ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK, zero_infinity=True)


def run_batch(model, images, flat_t, flat_m, flat_b, lengths, optimizer, rev, train,
              decode="midgated"):
    images = images.to(base.device)
    flat_t = flat_t.to(base.device)
    flat_m = flat_m.to(base.device)
    flat_b = flat_b.to(base.device)
    lengths = lengths.to(base.device)
    if train:
        optimizer.zero_grad()
    with base.autocast_context():
        log_t, log_m, log_b = model(images)
        time_steps = log_t.size(1)
        if time_steps < int(lengths.max()):
            raise RuntimeError(
                f"CTC input steps ({time_steps}) shorter than longest target "
                f"({int(lengths.max())}); backbone downsamples too much."
            )
        in_lengths = torch.full(
            (images.size(0),), time_steps, dtype=torch.long, device=base.device
        )
        tgt_lengths = lengths
        loss = (
            ctc_loss_fn(log_t.permute(1, 0, 2).float(), flat_t, in_lengths, tgt_lengths)
            + ctc_loss_fn(
                log_m.permute(1, 0, 2).float(), flat_m, in_lengths, tgt_lengths
            )
            + ctc_loss_fn(
                log_b.permute(1, 0, 2).float(), flat_b, in_lengths, tgt_lengths
            )
        ) / 3
    if train:
        if not torch.isfinite(loss):
            print(f"Skipping non-finite loss: {loss.item()}")
            optimizer.zero_grad(set_to_none=True)
            return None
        base.grad_scaler.scale(loss).backward()
        base.grad_scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        base.grad_scaler.step(optimizer)
        base.grad_scaler.update()
    with torch.no_grad():
        pred_tuples = decode_tier_batch(
            log_t.detach().cpu(),
            log_m.detach().cpu(),
            log_b.detach().cpu(),
            mode=decode,
        )
        true_t = split_targets(flat_t.detach().cpu(), lengths.detach().cpu())
        true_m = split_targets(flat_m.detach().cpu(), lengths.detach().cpu())
        true_b = split_targets(flat_b.detach().cpu(), lengths.detach().cpu())
        true_tuples = [
            list(zip(t, m, b)) for t, m, b in zip(true_t, true_m, true_b)
        ]
        tuple_cer = calc_tuple_cer(pred_tuples, true_tuples)
        pred_strs = [
            recombine(
                [
                    (rev["mid"][m], rev["top"][t], rev["bot"][b])
                    for t, m, b in seq
                ]
            )
            for seq in pred_tuples
        ]
        true_strs = [
            recombine(
                [
                    (rev["mid"][m], rev["top"][t], rev["bot"][b])
                    for t, m, b in seq
                ]
            )
            for seq in true_tuples
        ]
        str_cer = base.calculate_cer(pred_strs, true_strs)
    return loss.item(), tuple_cer, str_cer


def train_one_epoch_v4(model, loader, optimizer, rev, desc="Training", decode="midgated"):
    model.train()
    tot_loss, tot_tuple, tot_str, batches = 0.0, 0.0, 0.0, 0
    pbar = tqdm(loader, desc=desc, leave=False)
    for images, flat_t, flat_m, flat_b, lengths in pbar:
        result = run_batch(
            model, images, flat_t, flat_m, flat_b, lengths, optimizer, rev, True,
            decode=decode,
        )
        if result is None:
            continue
        loss, tuple_cer, str_cer = result
        tot_loss += loss
        tot_tuple += tuple_cer
        tot_str += str_cer
        batches += 1
        pbar.set_postfix(
            {"Loss": f"{loss:.4f}", "tCER": f"{tuple_cer:.4f}", "sCER": f"{str_cer:.4f}"}
        )
    batches = max(batches, 1)
    return tot_loss / batches, tot_tuple / batches, tot_str / batches


@torch.no_grad()
def evaluate_v4(model, loader, rev, decode="midgated"):
    model.eval()
    tot_loss, tot_tuple, tot_str, batches = 0.0, 0.0, 0.0, 0
    for images, flat_t, flat_m, flat_b, lengths in loader:
        result = run_batch(model, images, flat_t, flat_m, flat_b, lengths, None, rev, False,
                           decode=decode)
        loss, tuple_cer, str_cer = result
        tot_loss += loss
        tot_tuple += tuple_cer
        tot_str += str_cer
        batches += 1
    batches = max(batches, 1)
    return tot_loss / batches, tot_tuple / batches, tot_str / batches


def parse_args():
    parser = argparse.ArgumentParser(
        description="Three-tier top/mid/bottom Javanese OCR, joint mixed training."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=0,
        help="Maximum mixed epochs; 0 means unlimited while real validation improves.",
    )
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cnn-learning-rate", type=float, default=2e-5)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--lstm-hidden", type=int, default=256)
    parser.add_argument(
        "--synth-csv",
        type=str,
        default=r"C:\Users\ramap\fast_dataset\javanese_synthetic_dataset_v2\labels.csv",
    )
    parser.add_argument(
        "--synth-img-dir",
        type=str,
        default=r"C:\Users\ramap\fast_dataset\javanese_synthetic_dataset_v2\images",
    )
    parser.add_argument("--manual-repeat", type=int, default=1)
    parser.add_argument("--real-ratio", type=float, default=0.4)
    parser.add_argument("--out-version", type=str, default="4")
    parser.add_argument(
        "--decode-mode",
        type=str,
        default="midgated",
        choices=("joint", "midgated"),
        help="Triple decode rule for metrics/selection: mid-gated collapse "
        "(fixes jitter-split repeats and cross-tier offsets) or the legacy "
        "joint rule.",
    )
    parser.add_argument("--init-checkpoint", type=str, default="")
    parser.add_argument("--plot-name", default=None)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--start-from-pretrained", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Quick proof-of-machinery run: first 4000 synthetic rows only.",
    )
    return parser.parse_args()


def load_synthetic(csv_path, img_dir, limit=0):
    frame = pd.read_csv(csv_path, encoding="utf-8-sig")
    if limit and len(frame) > limit:
        frame = frame.iloc[:limit].reset_index(drop=True)
    images = [str(Path(img_dir) / name) for name in frame["filename"]]
    return images, frame["text"].astype(str).tolist()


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


def texts_to_tier_ids(texts, vocabs):
    dup_counter = [0]
    out = []
    for text in texts:
        clusters = decompose(text, dup_counter)
        out.append(clusters_to_ids(clusters, vocabs))
    if dup_counter[0]:
        print(f"Normalized {dup_counter[0]} duplicate-pepet clusters to single pepet.")
    return out


def merge_real(real_images, real_texts, manual_images, manual_texts):
    """Manual samples stay last; the split math depends on that layout."""
    return real_images + manual_images, real_texts + manual_texts


def real_split_indices(total, manual_count, manual_repeat=1):
    """85/15 split (seed 2026); manual repeats apply to train only."""
    split_rng = np.random.default_rng(2026)
    indices = split_rng.permutation(total)
    manual_start = total - manual_count
    train_count = int(0.85 * len(indices))
    base_train = indices[:train_count]
    val_indices = indices[train_count:]
    manual_indices = np.repeat(
        base_train[base_train >= manual_start], manual_repeat
    )
    non_manual = base_train[base_train < manual_start]
    train_indices = np.concatenate([non_manual, manual_indices])
    return train_indices, val_indices, len(manual_indices)


def load_vocabs(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def make_tier_loader(images, tier_ids, batch_size, apply_aug, aug_transform):
    dataset = TieredDataset(images, tier_ids, apply_aug, aug_transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=apply_aug,
        collate_fn=collate_v4,
        pin_memory=base.device.type == "cuda",
        num_workers=0,
        persistent_workers=False,
    )


def compute_real_repeat(n_synth, n_real_base, real_ratio):
    repeat = math.ceil(real_ratio * n_synth / ((1.0 - real_ratio) * n_real_base))
    return max(1, repeat)


def load_init_cnn_weights(model, init_checkpoint):
    """Warm-start from a checkpoint.

    Same-architecture (v4) checkpoint: full strict load (CNN + BiLSTM +
    all three heads). v3.x checkpoint: CNN-backbone tensors transfer via
    'crnn.model.cnn.*' -> 'cnn.*' on exact name/shape match; LSTM/heads
    stay fresh.
    """
    if not init_checkpoint:
        print("No --init-checkpoint given; CNN starts from Parseq pretraining.")
        return
    init_path = Path(init_checkpoint)
    if not init_path.exists():
        raise FileNotFoundError(f"--init-checkpoint not found: {init_path}")
    checkpoint = torch.load(init_path, map_location=base.device, weights_only=True)
    try:
        model.load_state_dict(checkpoint["model_state"])
        print(f"Warm-started full model from init checkpoint: {init_path}")
        return
    except RuntimeError as error:
        print(f"Full load failed ({error}); trying CNN-backbone mapping...")
    own = model.state_dict()
    mapped = 0
    for key, value in checkpoint["model_state"].items():
        if not key.startswith("crnn.model.cnn."):
            continue
        new_key = "cnn." + key[len("crnn.model.cnn.") :]
        if new_key in own and own[new_key].shape == tuple(value.shape):
            own[new_key] = value
            mapped += 1
    model.load_state_dict(own)
    print(f"Warm-started CNN backbone from {init_path} ({mapped} tensors mapped).")
    if mapped == 0:
        print("WARNING: no backbone tensors matched; check the checkpoint kind.")


def make_optimizer(model, cnn_lr, head_lr):
    cnn_params = [p for p in model.cnn.parameters() if p.requires_grad]
    head_params = (
        [p for p in model.rnn.parameters() if p.requires_grad]
        + [p for p in model.head_top.parameters() if p.requires_grad]
        + [p for p in model.head_mid.parameters() if p.requires_grad]
        + [p for p in model.head_bot.parameters() if p.requires_grad]
    )
    groups = []
    if cnn_params:
        groups.append({"params": cnn_params, "lr": cnn_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def plot_history(history, output_path):
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="mixed train")
    axes[0].plot(epochs, history["val_loss"], "--", label="real val")
    axes[0].plot(epochs, history["synth_val_loss"], ":", label="synth val")
    axes[1].plot(epochs, history["train_str_cer"], label="mixed train")
    axes[1].plot(epochs, history["val_str_cer"], "--", label="real val")
    axes[1].plot(epochs, history["synth_val_str_cer"], ":", label="synth val")
    axes[0].set_title("Mean CTC loss (3 tiers)")
    axes[1].set_title("Recombined string CER")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Training curves saved to: {output_path}")


def train_phase(
    model,
    loader,
    optimizer,
    rev,
    epochs,
    checkpoint_path,
    real_val_loader,
    synth_val_loader,
    early_stopping_patience,
    latest_checkpoint_path,
    plot_path,
    decode_mode="midgated",
):
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, threshold=0.001, min_lr=1e-7
    )
    best_metric = float("inf")
    history = {
        "train_loss": [],
        "train_tuple_cer": [],
        "train_str_cer": [],
        "val_loss": [],
        "val_tuple_cer": [],
        "val_str_cer": [],
        "synth_val_loss": [],
        "synth_val_tuple_cer": [],
        "synth_val_str_cer": [],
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
            print(f"Phase already early-stopped at epoch {epoch}; leaving completed.")
            return history
    while epochs == 0 or epoch < epochs:
        epoch += 1
        loss, train_tuple, train_str = train_one_epoch_v4(
            model, loader, optimizer, rev, f"Mixed phase - Epoch {epoch}",
            decode=decode_mode,
        )
        val_loss, val_tuple, val_str = evaluate_v4(
            model, real_val_loader, rev, decode=decode_mode
        )
        synth_loss, synth_tuple, synth_str = evaluate_v4(
            model, synth_val_loader, rev, decode=decode_mode
        )
        metric = val_str
        history["train_loss"].append(loss)
        history["train_tuple_cer"].append(train_tuple)
        history["train_str_cer"].append(train_str)
        history["val_loss"].append(val_loss)
        history["val_tuple_cer"].append(val_tuple)
        history["val_str_cer"].append(val_str)
        history["synth_val_loss"].append(synth_loss)
        history["synth_val_tuple_cer"].append(synth_tuple)
        history["synth_val_str_cer"].append(synth_str)
        if plot_path is not None:
            plot_history(history, plot_path)
        scheduler.step(metric)
        current_lr = "/".join(f"{g['lr']:.2e}" for g in optimizer.param_groups)
        print(
            f"Epoch {epoch:03d} | Loss: {loss:.4f} | Train strCER: {train_str:.4f} | "
            f"Real val strCER: {val_str:.4f} (tuple {val_tuple:.4f}) | "
            f"Synth val strCER: {synth_str:.4f} | LR CNN/head: {current_lr}"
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
        if not improved and epochs_without_improvement >= early_stopping_patience:
            print(
                f"Early stopping after epoch {epoch}: real validation string CER "
                f"did not improve for {early_stopping_patience} epochs."
            )
            break
    return history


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

    synth_images, synth_texts = load_synthetic(
        args.synth_csv, args.synth_img_dir, limit=4000 if args.smoke else 0
    )
    if args.smoke:
        print(f"SMOKE mode: {len(synth_images)} synthetic rows only.")
    real_images, real_texts, manual_images, manual_texts = load_cached_real_parts(
        rebuild=args.rebuild_data
    )
    merged_images, merged_texts = merge_real(
        real_images, real_texts, manual_images, manual_texts
    )
    all_real_texts = real_texts + manual_texts

    # Tier vocabs from the full corpora (deterministic, smoke-independent).
    full_synth_texts = pd.read_csv(args.synth_csv, encoding="utf-8-sig")["text"]
    full_synth_texts = full_synth_texts.astype(str).tolist()
    vocabs = build_tier_vocabs(full_synth_texts, all_real_texts)
    with open(paths["vocab"], "w", encoding="utf-8") as file:
        json.dump(vocabs, file, ensure_ascii=False, indent=2)
    rev = reverse_vocabs(vocabs)
    n_top, n_mid, n_bot = (
        num_classes(vocabs["top"]),
        num_classes(vocabs["mid"]),
        num_classes(vocabs["bot"]),
    )
    print(f"Tier classes (incl. blank): top={n_top} mid={n_mid} bot={n_bot}")

    model = TieredParseqCRNN(n_top, n_mid, n_bot, args.lstm_hidden).to(base.device)
    if latest_checkpoint.exists() and not args.start_from_pretrained:
        print(f"Will resume mixed training from: {latest_checkpoint}")
    else:
        load_init_cnn_weights(model, args.init_checkpoint)
    for parameter in model.parameters():
        parameter.requires_grad = True
    print("Mixed phase: full CNN, BiLSTM and 3 heads trainable.")

    synth_split_rng = np.random.default_rng(2027)
    synth_indices = synth_split_rng.permutation(len(synth_images))
    synth_train_count = int(0.9 * len(synth_indices))
    synth_train_idx = synth_indices[:synth_train_count]
    synth_val_idx = synth_indices[synth_train_count:]
    synth_train_ids = texts_to_tier_ids(
        [synth_texts[i] for i in synth_train_idx], vocabs
    )
    synth_val_ids = texts_to_tier_ids(
        [synth_texts[i] for i in synth_val_idx], vocabs
    )
    synthetic_val_loader = make_tier_loader(
        [synth_images[i] for i in synth_val_idx],
        synth_val_ids,
        args.batch_size,
        apply_aug=False,
        aug_transform=None,
    )

    train_indices, val_indices, n_manual_train = real_split_indices(
        len(merged_images), len(manual_images), args.manual_repeat
    )
    base_real_ids = texts_to_tier_ids(
        [merged_texts[i] for i in train_indices], vocabs
    )
    base_real_images = [merged_images[i] for i in train_indices]
    real_val_ids = texts_to_tier_ids([merged_texts[i] for i in val_indices], vocabs)
    real_val_loader = make_tier_loader(
        [merged_images[i] for i in val_indices],
        real_val_ids,
        args.batch_size,
        apply_aug=False,
        aug_transform=None,
    )
    print(
        f"Real split: base train={len(train_indices)} including manual={n_manual_train}; "
        f"validation={len(val_indices)} mixed NusaAksara/manual."
    )

    real_repeat = compute_real_repeat(
        len(synth_train_ids), len(base_real_ids), args.real_ratio
    )
    real_rep_ids = base_real_ids * real_repeat
    real_rep_images = base_real_images * real_repeat
    epoch_total = len(synth_train_ids) + len(real_rep_ids)
    print(
        f"Mixed epoch: synth={len(synth_train_ids)} + real={len(real_rep_ids)} "
        f"(base {len(base_real_ids)} x{real_repeat}) = {epoch_total} | "
        f"effective real ratio={len(real_rep_ids) / epoch_total:.3f}"
    )

    synth_aug = base.A.Compose(
        [
            base.A.Lambda(image=random_canvas_padding, p=1.0),
            *base.albu_transform.transforms,
        ]
    )
    real_aug = base.A.Compose(
        [
            base.A.Lambda(image=random_canvas_padding, p=1.0),
            base.A.Lambda(image=base.replace_background, p=0.05),
            base.A.Lambda(image=base.add_crumple_lighting, p=0.05),
            base.A.GaussianBlur(blur_limit=3, p=0.03),
            base.A.GaussNoise(var_limit=(2.0, 6.0), p=0.03),
        ]
    )
    synth_train_set = TieredDataset(
        [synth_images[i] for i in synth_train_idx],
        synth_train_ids,
        True,
        synth_aug,
    )
    real_train_set = TieredDataset(real_rep_images, real_rep_ids, True, real_aug)
    mixed_loader = DataLoader(
        ConcatDataset([synth_train_set, real_train_set]),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_v4,
        pin_memory=base.device.type == "cuda",
        num_workers=0,
        persistent_workers=False,
    )

    optimizer = make_optimizer(
        model, cnn_lr=args.cnn_learning_rate, head_lr=args.head_learning_rate
    )
    print("\nSingle phase: joint synthetic+real three-tier training")
    plot_path = paths["model_dir"] / (args.plot_name or paths["plot_default"])
    history = train_phase(
        model,
        mixed_loader,
        optimizer,
        rev,
        args.epochs,
        best_checkpoint,
        real_val_loader,
        synthetic_val_loader,
        args.patience,
        latest_checkpoint,
        plot_path,
        decode_mode=args.decode_mode,
    )
    plot_history(history, plot_path)
    print(f"Best mixed checkpoint (real string CER): {best_checkpoint}")
    print(f"Resume checkpoint: {latest_checkpoint}")


if __name__ == "__main__":
    _pre_parser = argparse.ArgumentParser(add_help=False)
    _pre_parser.add_argument("--out-version", default="4")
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
