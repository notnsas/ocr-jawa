"""Final, UNCENSORED evaluation of the two v6.4 checkpoints on the locked test set.

The headless notebook log masks the test numbers (`AKSARA_HIDE_TEST=1`) so they
cannot influence modelling decisions while a run is still going. This script is
the "open the envelope" step: it trains nothing, loads the two best checkpoints,
rebuilds the exact test split from `data/splits/split_v6_4.json`, and prints the
real numbers into `log/notebook_v6_4_final.log`.

    python scripts/eval_v6_4_test.py
"""

import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "inferences" / "notebook_v6_4"
CKPT_DIR = ROOT / "models" / "models_v6_4"
ENGINE = OUT_DIR / "engine"
SPLIT_FILE = DATA_DIR / "splits" / "split_v6_4.json"
LOG = ROOT / "log" / "notebook_v6_4_final.log"
MANUAL_V1 = DATA_DIR / "manual_label_dataset_v1"
MANUAL_V2 = DATA_DIR / "manual_label_dataset_v2_dup_50"
BATCH = 64


def bersihkan(text):
    return str(text).replace("\u200b", "")


def hitung_cer(preds, truths):
    nilai = []
    for prediction, truth in zip(preds, truths):
        prediction, truth = bersihkan(prediction), bersihkan(truth)
        if not truth:
            nilai.append(0.0 if not prediction else 1.0)
            continue
        nilai.append(_lev.distance(prediction, truth) / len(truth))
    return sum(nilai) / len(nilai) if nilai else 0.0


def hitung_wer(preds, truths):
    nilai = []
    for prediction, truth in zip(preds, truths):
        kata_acuan = bersihkan(truth).split()
        kata_pred = bersihkan(prediction).split()
        if not kata_acuan:
            nilai.append(0.0 if not kata_pred else 1.0)
            continue
        nilai.append(_lev.distance(kata_pred, kata_acuan) / len(kata_acuan))
    return sum(nilai) / len(nilai) if nilai else 0.0


def akurasi_baris(preds, truths):
    cocok = sum(1 for p, t in zip(preds, truths) if bersihkan(p) == bersihkan(t))
    return cocok / len(preds) if preds else 0.0


@torch.no_grad()
def evaluasi(model, loader, idx_to_char):
    import train as base

    model.eval()
    preds, truths = [], []
    for images, flat_targets, target_lengths in loader:
        images = images.to(base.device)
        with base.autocast_context():
            logits = model(images)
        for row in logits:
            preds.append(base.decode_predictions(row.unsqueeze(0), idx_to_char)[0])
        truths.extend(base.decode_targets(flat_targets, target_lengths, idx_to_char))
    model.train()
    return {
        "cer": hitung_cer(preds, truths),
        "wer": hitung_wer(preds, truths),
        "baris_benar": akurasi_baris(preds, truths),
        "n": len(truths),
        "preds": preds,
        "truths": truths,
    }


def main():
    global _lev
    import Levenshtein as _lev

    sys.path.insert(0, str(ENGINE))
    import train as base
    import train_v3_3 as v33

    base.DATA_DIR = DATA_DIR
    base.REAL_CACHE_PATH = DATA_DIR / "real_javanese_cache.pkl"
    base.MANUAL_DATASET_DIR = MANUAL_V1
    base.MANUAL_LABELS_PATH = MANUAL_V1 / "labels.csv"
    base.MANUAL_IMAGES_DIR = MANUAL_V1 / "images"

    char_to_idx = json.loads((CKPT_DIR / "vocab_v6_4.json").read_text(encoding="utf-8"))
    idx_to_char = {index: char for char, index in char_to_idx.items()}
    num_classes = len(char_to_idx) + 1

    # --- rebuild the real pool exactly like the notebook ---------------------
    cache_images, cache_texts = base.preload_real_dataset(rebuild=False)
    manual_count = 0
    if base.REAL_CACHE_PATH.exists():
        import pickle

        with open(base.REAL_CACHE_PATH, "rb") as handle:
            manual_count = len(pickle.load(handle).get("manual_files", []))

    real_images = list(cache_images)
    real_texts = [unicodedata.normalize("NFC", str(t)) for t in cache_texts]
    real_source = (["nusa"] * (len(real_images) - manual_count)
                   + ["manual_v1"] * manual_count)
    for row in pd.read_csv(MANUAL_V2 / "labels.csv", encoding="utf-8-sig").fillna("").itertuples(index=False):
        nama = str(row.filename).strip()
        teks = unicodedata.normalize("NFC", str(row.text))
        if not nama or not teks.strip() or not (MANUAL_V2 / "images" / nama).exists():
            continue
        real_images.append(str(MANUAL_V2 / "images" / nama))
        real_texts.append(teks)
        real_source.append("manual_v2")

    # --- map the frozen split (defined on transcriptions) back to rows ------
    beku = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    test_texts = set(beku["texts"]["test"])
    test_index = [i for i, text in enumerate(real_texts) if text in test_texts]
    assert len(test_index) == beku["counts"]["test"], (
        f"test rows {len(test_index)} != frozen {beku['counts']['test']}")
    overlap = test_texts & set(beku["texts"]["train"])
    assert not overlap, f"{len(overlap)} test transcriptions also in train"

    # --- the notebook dumps real lines as PNG; reuse that folder ------------
    png_dir = Path("C:/Users/ramap/fast_dataset/real_lines_v6_4")
    if not png_dir.exists():
        png_dir = OUT_DIR / "real_lines"
    from PIL import Image

    paths = []
    for index in test_index:
        target = png_dir / f"line_{index:05d}.png"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            source = real_images[index]
            if isinstance(source, str):
                Image.open(source).convert("L").save(target)
            else:
                source.convert("L").save(target)
        paths.append(str(target))

    test_imgs = paths
    test_trs = [real_texts[i] for i in test_index]
    test_src = [real_source[i] for i in test_index]

    loader = v33.make_loader(test_imgs, test_trs, char_to_idx, BATCH, apply_aug=False)

    hasil = {}
    for nama, path, builder in (
        ("Pembanding (dari nol)", CKPT_DIR / "best_baseline_v6_4.pth", "baseline"),
        ("Utama (PARSeq pra-latih)", CKPT_DIR / "best_main_v6_4.pth", "main"),
    ):
        if builder == "baseline":
            import torch.nn as nn

            module = sys.modules[__name__]
            # the baseline class lives in the notebook; rebuild it here
            class SimpleCustomCRNN(nn.Module):
                def __init__(self, num_classes, hidden_size=465):
                    super().__init__()
                    self.cnn = nn.Sequential(
                        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
                        nn.MaxPool2d(2, 2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
                        nn.MaxPool2d(2, 2),
                        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
                        nn.MaxPool2d((2, 1), (2, 1)),
                        nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
                    )
                    self.rnn = nn.LSTM(256, hidden_size, num_layers=2,
                                       bidirectional=True, batch_first=True, dropout=0.1)
                    self.fc = nn.Linear(hidden_size * 2, num_classes)

                def forward(self, images):
                    features = self.cnn(images)
                    features = torch.nn.functional.adaptive_avg_pool2d(features, (1, None))
                    features = features.squeeze(2).permute(0, 2, 1)
                    sequence, _ = self.rnn(features)
                    return torch.nn.functional.log_softmax(self.fc(sequence), dim=2)

            checkpoint = torch.load(path, map_location=base.device, weights_only=True)
            hidden = checkpoint["model_state"]["rnn.weight_ih_l0"].shape[0] // 4
            model = SimpleCustomCRNN(num_classes, hidden_size=hidden).to(base.device)
        else:
            model = base.HubCRNN(num_classes=num_classes).to(base.device)
            v33.configure_full_network(model)
            checkpoint = torch.load(path, map_location=base.device, weights_only=True)

        model.load_state_dict(checkpoint["model_state"])
        hasil[nama] = evaluasi(model, loader, idx_to_char)
        hasil[nama]["epoch"] = checkpoint.get("epoch")
        del model
        torch.cuda.empty_cache()

    baris = []
    for nama, info in hasil.items():
        for index, prediction, truth in zip(test_index, info["preds"], info["truths"]):
            baris.append({"model": nama, "index": index, "sumber": real_source[index],
                          "pred": bersihkan(prediction), "truth": bersihkan(truth)})
    pd.DataFrame(baris).to_csv(OUT_DIR / "test_results_v6_4_uncensored.csv",
                               index=False, encoding="utf-8-sig")

    lines = []
    lines.append("=" * 78)
    lines.append("EVALUASI DATA UJI v6.4 (TIDAK DISAMARKAN)")
    lines.append(f"n = {hasil[list(hasil)[0]]['n']} baris uji dari split_v6_4.json "
                 f"(test {beku['counts']['test']} baris, "
                 f"{len(beku['texts']['test'])} transkrip unik)")
    lines.append("=" * 78)
    for nama, info in hasil.items():
        lines.append(f"{nama:<26} CER {info['cer']:.4f} | WER {info['wer']:.4f} | "
                     f"baris benar {info['baris_benar']:.1%} | epok {info['epoch']}")
    lines.append("")
    lines.append("Per sumber data:")
    for sumber in ("nusa", "manual_v1", "manual_v2"):
        pos = [i for i, s in enumerate(test_src) if s == sumber]
        if not pos:
            continue
        for nama, info in hasil.items():
            preds = [info["preds"][i] for i in pos]
            truths = [info["truths"][i] for i in pos]
            lines.append(f"  {sumber:<10} {nama:<26} n={len(pos):>3} "
                         f"CER {hitung_cer(preds, truths):.4f} "
                         f"WER {hitung_wer(preds, truths):.4f} "
                         f"benar {akurasi_baris(preds, truths):.1%}")
    teks = "\n".join(lines)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(teks + "\n", encoding="utf-8")
    print(teks)
    print("\nlog ->", LOG)


if __name__ == "__main__":
    main()
