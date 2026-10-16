"""Offline diagnostics for a v4 three-tier checkpoint (no training).

Loads a checkpoint, runs the REAL validation split (seed 2026, unaugmented,
identical to training), and reports:

1. Global string/tuple CER, emitted-vs-target length ratio, ins/del/sub.
2. Per-tier prediction rates (% blank / SPACE / mark) - dead heads show
   up as ~100% blank-or-SPACE on the mark tiers.
3. Per-tier independent CER vs an always-SPACE baseline - tells whether a
   head learned anything beyond the prior.
4. Side-by-side predicted vs target strings for eyeballing insertions
   (duplicated chars => joint-decode pathology) vs wrong-but-clean
   strings (underfit heads).
5. Piano-roll PNGs: argmax class per timestep for the 3 tiers.

Usage:
    python scripts/diagnose_v4.py
    python scripts/diagnose_v4.py --checkpoint <ckpt> --vocab <vocabs> \\
        --num-samples 12 --out-dir inferences/diag_v4
"""

import argparse
import unicodedata
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt

import train as base
import train_v4 as v4


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = ROOT / "models" / "models_v4" / "best_aksara_jawa_v4.pth"
DEFAULT_VOCAB = ROOT / "models" / "models_v4" / "tier_vocabs_v4.json"
DEFAULT_OUT_DIR = ROOT / "inferences" / "diag_v4"

# ASCII placeholder so tier strings stay encoding-proof.
SPACE_MARK = "~"

try:
    from inference import transliterate as _transliterate
except Exception:
    _transliterate = None


def to_latin(text):
    """Readable titles for plots (DejaVu cannot render Javanese glyphs)."""
    if _transliterate is None:
        return ""
    try:
        return _transliterate(text)
    except Exception:
        return ""


def parse_args():
    parser = argparse.ArgumentParser(description="Diagnose a v4 checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--decode",
        default="joint",
        choices=("joint", "midgated"),
        help="Triple decode rule. 'joint' reproduces the training baseline; "
        "'midgated' is the desync fix under test.",
    )
    return parser.parse_args()


def collapse_tier(pred_ids):
    """Standard per-tier CTC greedy decode (same rule as base.decode)."""
    out = []
    prev = None
    for value in pred_ids:
        if value != prev and value != v4.CTC_BLANK:
            out.append(value)
        prev = value
    return out


def tier_string(ids, rev_tier):
    return "".join(
        SPACE_MARK if idx == v4.TIER_SPACE else rev_tier.get(idx, "?") for idx in ids
    )


def op_counts(pred, true):
    """Character-level model errors: insertions (extra predicted chars),
    deletions (missed true chars), substitutions. Opcodes turn pred into
    true, so 'delete' tags are model insertions and vice versa."""
    import Levenshtein

    ins = dels = subs = 0
    for op, i1, i2, j1, j2 in Levenshtein.opcodes(pred, true):
        if op == "delete":
            ins += i2 - i1
        elif op == "insert":
            dels += j2 - j1
        elif op == "replace":
            subs += max(i2 - i1, j2 - j1)
    return ins, dels, subs


def build_real_val_loader(vocabs, batch_size):
    """Rebuild the exact training-time real validation split/loader."""
    real_images, real_texts, manual_images, manual_texts = v4.load_cached_real_parts(
        rebuild=False
    )
    merged_images, merged_texts = v4.merge_real(
        real_images, real_texts, manual_images, manual_texts
    )
    _, val_indices, _ = v4.real_split_indices(len(merged_images), len(manual_images))
    val_ids = v4.texts_to_tier_ids([merged_texts[i] for i in val_indices], vocabs)
    loader = v4.make_tier_loader(
        [merged_images[i] for i in val_indices],
        val_ids,
        batch_size,
        apply_aug=False,
        aug_transform=None,
    )
    return loader, [merged_texts[i] for i in val_indices]


def piano_roll(path, triples_pred, pred_str, true_str, str_cer, index):
    """3-row step plot of predicted class ids per timestep."""
    pred_t = [t for t, _, _ in triples_pred]
    pred_m = [m for _, m, _ in triples_pred]
    pred_b = [b for _, _, b in triples_pred]
    figure, axes = plt.subplots(3, 1, figsize=(14, 6), sharex=True)
    for axis, series, name in zip(
        axes, (pred_t, pred_m, pred_b), ("TOP", "MID", "BOT")
    ):
        axis.step(range(len(series)), series, where="mid")
        axis.set_ylabel(f"{name}\nclass id")
        axis.grid(alpha=0.25)
    axes[0].set_title(f"sample {index} | strCER={str_cer:.3f}")
    figure.suptitle(
        f"PRED: {pred_str} ({to_latin(pred_str)})\n"
        f"TRUE: {true_str} ({to_latin(true_str)})",
        fontsize=9,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    vocabs = v4.load_vocabs(args.vocab)
    rev = v4.reverse_vocabs(vocabs)
    model = v4.TieredParseqCRNN(
        v4.num_classes(vocabs["top"]),
        v4.num_classes(vocabs["mid"]),
        v4.num_classes(vocabs["bot"]),
    ).to(base.device)
    checkpoint = torch.load(args.checkpoint, map_location=base.device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"Diagnosing: {args.checkpoint} (best_metric={checkpoint.get('best_metric')})")

    import Levenshtein

    loader, val_texts = build_real_val_loader(vocabs, args.batch_size)

    n_emit = n_tgt = 0
    tot_ins = tot_del = tot_sub = 0
    tier_stats = {
        tier: {"blank": 0, "space": 0, "mark": 0, "steps": 0, "cer_num": 0.0, "cer_den": 0, "base_num": 0.0}
        for tier in ("top", "mid", "bot")
    }
    str_cers = []
    side_by_side = []
    rolls_done = 0

    with torch.no_grad():
        sample_cursor = 0
        for images, flat_t, flat_m, flat_b, lengths in loader:
            images = images.to(base.device)
            log_t, log_m, log_b = model(images)
            pred_t = log_t.argmax(dim=-1).cpu()
            pred_m = log_m.argmax(dim=-1).cpu()
            pred_b = log_b.argmax(dim=-1).cpu()

            for tier_name, pred in (("top", pred_t), ("mid", pred_m), ("bot", pred_b)):
                stats = tier_stats[tier_name]
                stats["blank"] += int((pred == 0).sum())
                stats["space"] += int((pred == 1).sum())
                stats["mark"] += int((pred > 1).sum())
                stats["steps"] += pred.numel()

            true_t = v4.split_targets(flat_t, lengths)
            true_m = v4.split_targets(flat_m, lengths)
            true_b = v4.split_targets(flat_b, lengths)

            for b in range(images.size(0)):
                t_ids = pred_t[b].tolist()
                m_ids = pred_m[b].tolist()
                b_ids = pred_b[b].tolist()
                # joint-decode strings (what training reports)
                triples = v4.collapse_sequence(t_ids, m_ids, b_ids, mode=args.decode)
                pred_str = v4.recombine(
                    [
                        (rev["mid"][m], rev["top"][t], rev["bot"][x])
                        for t, m, x in triples
                    ]
                )
                true_str = unicodedata.normalize(
                    "NFC", str(val_texts[sample_cursor])
                )
                true_canon = v4.recombine(
                    [
                        (rev["mid"][m], rev["top"][t], rev["bot"][x])
                        for t, m, x in zip(true_t[b], true_m[b], true_b[b])
                    ]
                )
                cer = (
                    Levenshtein.distance(pred_str, true_canon) / max(len(true_canon), 1)
                    if true_canon
                    else 0.0
                )
                str_cers.append(cer)
                n_emit += len(pred_str)
                n_tgt += max(len(true_canon), 1)
                ins, dels, subs = op_counts(pred_str, true_canon)
                tot_ins += ins
                tot_del += dels
                tot_sub += subs

                # per-tier independent CER + always-SPACE baseline
                for tier_name, p_ids, t_ids_true in (
                    ("top", t_ids, true_t[b]),
                    ("mid", m_ids, true_m[b]),
                    ("bot", b_ids, true_b[b]),
                ):
                    stats = tier_stats[tier_name]
                    pred_seq = collapse_tier(p_ids)
                    pred_s = tier_string(pred_seq, rev[tier_name])
                    true_s = tier_string(t_ids_true, rev[tier_name])
                    base_s = tier_string([v4.TIER_SPACE] * len(t_ids_true), rev[tier_name])
                    if true_s:
                        stats["cer_den"] += 1
                        stats["cer_num"] += Levenshtein.distance(pred_s, true_s) / len(true_s)
                        stats["base_num"] += Levenshtein.distance(base_s, true_s) / len(true_s)

                if len(side_by_side) < 20:
                    side_by_side.append((true_str, pred_str, cer))
                if rolls_done < args.num_samples:
                    piano_roll(
                        args.out_dir / f"roll_{rolls_done:02d}.png",
                        triples,
                        pred_str,
                        true_str,
                        cer,
                        sample_cursor,
                    )
                    rolls_done += 1
                sample_cursor += 1

    lines = []
    lines.append(f"checkpoint: {args.checkpoint}")
    lines.append(f"samples: {sample_cursor}")
    lines.append(f"mean string CER: {sum(str_cers) / len(str_cers):.4f}")
    lines.append(f"emitted/target length ratio: {n_emit / max(n_tgt, 1):.3f}")
    lines.append(f"edits: ins={tot_ins} del={tot_del} sub={tot_sub}")
    lines.append("")
    lines.append("tier | %blank %SPACE %mark | indepCER | alwaysSPACE-CER")
    for tier_name in ("top", "mid", "bot"):
        stats = tier_stats[tier_name]
        steps = max(stats["steps"], 1)
        indep = stats["cer_num"] / max(stats["cer_den"], 1)
        baseline = stats["base_num"] / max(stats["cer_den"], 1)
        lines.append(
            f"{tier_name:4s} | {100 * stats['blank'] / steps:5.1f} "
            f"{100 * stats['space'] / steps:5.1f} {100 * stats['mark'] / steps:5.1f} | "
            f"{indep:.4f} | {baseline:.4f}"
        )
    lines.append("")
    lines.append("--- side-by-side (true vs pred) ---")
    for true_str, pred_str, cer in side_by_side:
        lines.append(f"[{cer:.3f}] TRUE: {true_str}")
        lines.append(f"[{cer:.3f}] PRED: {pred_str}")
    report = "\n".join(lines)
    print(report)
    with open(args.out_dir / "report.txt", "w", encoding="utf-8") as file:
        file.write(report)
    print(f"Piano rolls + report saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
