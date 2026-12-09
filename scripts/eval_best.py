"""Error analysis for the best checkpoint on the real validation split.

Reproduces the exact v3.3.x validation split (seed 2026, 85/15) and reports
where the model actually loses accuracy: per-source CER, zero-width-space
artefacts, Latin leakage, length errors and the most common character
confusions.

    D:\\anaconda3\\envs\\deeplearning\\python.exe scripts\\eval_best.py
"""

import collections
import csv
import difflib
import json
import pickle
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train as base  # noqa: E402

VERSION = "3.3.1"
MODEL = ROOT / "models" / f"models_v{VERSION}" / f"best_aksara_jawa_v{VERSION}.pth"
VOCAB = ROOT / "models" / f"models_v{VERSION}" / f"vocab_v{VERSION}.json"

ZWSP = "\u200b"
AKSARA = re.compile("[\uA980-\uA9DF]")


def load_real_split():
    with open(base.REAL_CACHE_PATH, "rb") as file:
        cached = pickle.load(file)
    images, texts = cached["images"], cached["texts"]
    manual_count = len(cached.get("manual_files", []))

    real_images = images[:-manual_count] + images[-manual_count:]
    real_texts = texts[:-manual_count] + texts[-manual_count:]

    rng = np.random.default_rng(2026)
    indices = rng.permutation(len(real_images))
    manual_start = len(real_images) - manual_count
    train_count = int(0.85 * len(indices))
    val_indices = indices[train_count:]

    val_images = [real_images[i] for i in val_indices]
    val_texts = [real_texts[i] for i in val_indices]
    from_manual = [bool(i >= manual_start) for i in val_indices]
    return val_images, val_texts, from_manual


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def cer(pred, truth):
    """Character error rate: edits / reference length."""
    if not truth:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, truth) / len(truth)


def decode(logits, idx_to_char):
    indices = torch.argmax(logits, dim=2)[0].tolist()
    out, prev = [], -1
    for index in indices:
        if index != prev and index != 0:
            out.append(idx_to_char.get(str(index), ""))
        prev = index
    return "".join(out)


def main():
    with open(VOCAB, encoding="utf-8") as file:
        char_to_idx = json.load(file)
    idx_to_char = {str(i): ch for ch, i in char_to_idx.items()}

    model = base.HubCRNN(num_classes=len(char_to_idx) + 1).to(base.device)
    checkpoint = torch.load(MODEL, map_location=base.device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"checkpoint {MODEL.name} | epoch {checkpoint['epoch']} | "
          f"logged best {checkpoint['best_metric']:.4f} | device {base.device}")

    images, texts, from_manual = load_real_split()
    dataset = base.NusaAksaraJavaneseDataset(
        images, texts, char_to_idx, base.IMAGE_HEIGHT, base.IMAGE_WIDTH,
        apply_aug=False, aug_transform=None,
    )
    print(f"real validation samples: {len(dataset)} "
          f"({sum(from_manual)} manual, {len(from_manual) - sum(from_manual)} NusaAksara)")

    rows = []
    for index in range(len(dataset)):
        tensor, _flat, _lengths = dataset[index]
        with torch.inference_mode():
            logits = model(tensor.unsqueeze(0).to(base.device))
        pred = decode(logits, idx_to_char).strip()
        truth = texts[index].strip()
        rows.append({"pred": pred, "truth": truth, "manual": from_manual[index]})

    def report(label, subset, strip_zwsp=False):
        if not subset:
            return
        errors, latins, lens = [], 0, []
        for row in subset:
            pred, truth = row["pred"], row["truth"]
            if strip_zwsp:
                pred, truth = pred.replace(ZWSP, ""), truth.replace(ZWSP, "")
            errors.append(cer(pred, truth))
            latin = [c for c in pred if c.isascii() and not c.isspace()]
            latins += bool(latin)
            lens.append((len(pred), len(truth)))
        mean = sum(errors) / len(errors)
        exact = sum(1 for e in errors if e == 0) / len(errors)
        pred_len = sum(p for p, _ in lens) / len(lens)
        true_len = sum(t for _, t in lens) / len(lens)
        print(f"{label:<28} n={len(subset):<4} CER={mean:.4f} exact={exact:6.1%} "
              f"len pred/true={pred_len:5.1f}/{true_len:5.1f} latin_out={latins}")

    report("all (raw labels)", rows)
    report("all (ZWSP stripped)", rows, strip_zwsp=True)
    report("manual source", [r for r in rows if r["manual"]])
    report("NusaAksara source", [r for r in rows if not r["manual"]])
    report("targets with ZWSP", [r for r in rows if ZWSP in r["truth"]])
    report("targets without ZWSP", [r for r in rows if ZWSP not in r["truth"]])

    subs = collections.Counter()
    ins, dele = collections.Counter(), collections.Counter()
    for row in rows:
        a, b = row["pred"].replace(ZWSP, ""), row["truth"].replace(ZWSP, "")
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
            if tag == "replace":
                for x, y in zip(a[i1:i2], b[j1:j2]):
                    subs[(x, y)] += 1
            elif tag == "insert":
                dele.update(a[i1:i2])
            elif tag == "delete":
                ins.update(b[j1:j2])

    print("\ntop substitutions  (predicted -> truth):")
    for (x, y), n in subs.most_common(12):
        print(f"   {x!r} -> {y!r}  x{n}  U+{ord(x):04X} -> U+{ord(y):04X}")
    print("top spurious insertions (model adds here, no truth):",
          [(repr(c), n) for c, n in ins.most_common(6)])
    print("top dropped chars (truth has, model omits):",
          [(repr(c), n) for c, n in dele.most_common(6)])

    worst = sorted(rows, key=lambda r: -cer(r["pred"], r["truth"]))[:8]
    print("\nworst samples:")
    for row in worst:
        print(f"   [{cer(row['pred'], row['truth']):.3f}] true={row['truth'][:44]}")
        print(f"            pred={row['pred'][:44]}")

    out = ROOT / "inferences" / "eval_best_v331.txt"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(f"{cer(row['pred'], row['truth']):.4f}\t{row['pred']}\t{row['truth']}\n")
    print(f"\nper-sample results -> {out}")


if __name__ == "__main__":
    main()
