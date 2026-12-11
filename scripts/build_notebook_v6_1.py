"""Build notebooks/notebook_v6_1.ipynb -- 2D-CTC from scratch (Bahasa Indonesia).

Design decision: cells 1-6 (config, dependencies, engine, data, vocabulary+split,
loaders) are taken from notebook_v6 unchanged apart from the v6 -> v6_1 output
paths. That keeps the text-level split byte-identical to v6, so v6.1 is directly
comparable with the v6 numbers instead of being a different experiment.

Cells 7-12 are new: the 2D-CTC loss of Wan et al. (2019), a from-scratch
convolutional grid model, a training loop that reports CER **and** WER, an error
analysis on the validation split, and one locked test evaluation.

    python scripts/build_notebook_v6_1.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"
SOURCE = NOTEBOOKS / "notebook_v6.ipynb"
OUT = NOTEBOOKS / "notebook_v6_1.ipynb"

CTSC2D_SOURCE = (ROOT / "scripts" / "ctc2d_wan2019.py").read_text(encoding="utf-8")
CTSC2D_B64 = base64.b64encode(CTSC2D_SOURCE.encode("utf-8")).decode("ascii")

CELLS: list[dict] = []


def markdown(text: str) -> None:
    CELLS.append({"cell_type": "markdown", "metadata": {},
                  "source": text.strip().splitlines(keepends=True)})


def code(text: str) -> None:
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip().splitlines(keepends=True)})


# =============================================================================
# CELL 0 - narration (Indonesian)
# =============================================================================
markdown(r"""
# Aksara Jawa OCR — `notebook_v6_1`: 2D-CTC dari Nol

Notebook ini melatih **satu model saja**: CNN dari nol (*from scratch*) dengan
fungsi kerugian **2D-CTC**, dievaluasi dengan **CER** dan **WER**, lengkap dengan
**analisis kesalahan pada data validasi**.

## Kenapa 2D-CTC, bukan CTC biasa?

Model v6 (dan v3.3.1) memakai CTC 1D. Sebelum masuk ke CTC, peta fitur gambar
diratakan lebih dulu pada sumbu tinggi:

```python
features = F.adaptive_avg_pool2d(features, (1, None))   # tinggi 64 px -> 1 baris
```

Akibatnya seluruh isi kolom vertikal dipadatkan menjadi satu vektor. Untuk aksara
Jawa ini bermasalah: **sandhangan** ditulis di atas atau di bawah glyph dasar
(misalnya pepet di atas, cakra di bawah). Kalau tinggi dipadatkan, pepet dan glyph
dasarnya jatuh ke *frame* yang sama, sehingga model secara struktural tidak bisa
membedakan "ꦏ" dari "ꦏꦼ". Kesalahan seperti ini bukan soal data, tapi soal bentuk
modelnya.

**2D-CTC** (Wan, Xie, Liu, Bai & Yao, 2019) tidak meratakan tinggi. Model
mengeluarkan peta probabilitas berukuran `H' x W' x |Ω|`, lalu kerugiannya
menjumlahkan seluruh **jalur (path)** yang bergerak dari kolom ke kolom sambil
boleh berpindah baris. Dengan begitu informasi vertikal tetap utuh, dan model
punya kebebasan memilih baris mana yang dibaca pada setiap kolom.

## Rumus yang dipakai

Label diperluas menjadi `Y* = [ε, y1, ε, y2, ..., yL, ε]` (sama seperti CTC 1D).
Dengan `β[s,h,w]` = peluang semua jalur yang berakhir di kolom `w`, baris `h`,
pada state `s`:

```
β[s,h,w] = X'[h,w,Y*_s] · Σ_j ( β[s,j,w-1] + β[s-1,j,w-1]  [+ β[s-2,j,w-1] jika boleh lompat] ) · Ψ[j,w-1,h]
```

Inisialisasi: `β[s,h,1] = Γ_h · X'[h,1,Y*_s]` untuk `s ≤ 2`.
Peluang akhir: `P(Y|X') = Σ_h ( β[2L,h,W] + β[2L+1,h,W] )`.

Kami memakai varian **transisi disederhanakan** (persamaan 14 paper), yaitu
`Ψ[h,w,i] = Ψ[h,w,j]`, sehingga biaya turun dari `O(S·W·H²)` menjadi `O(S·W·H)`.
Ini varian yang penulis paper rekomendasikan dan yang dipakai untuk angka mereka.

## Bukti bahwa implementasinya benar

`scripts/ctc2d_wan2019.py` diverifikasi terhadap **enumerasi brute force** seluruh
jalur pada grid kecil:

| uji | hasil |
|---|---|
| loss DP vs brute force (grid 2×2, 2×3, 3×2, 4×3) | sama persis |
| loss DP vs brute force terdiferensiasi (float64) | selisih 7,7e-09 |
| gradien terhadap peta kelas | selisih 1,1e-16 |
| gradien terhadap peta transisi | selisih 1,7e-16 |
| total peluang seluruh pembacaan | 1,0 |

Tanpa verifikasi ini, sebuah bug pada DP akan terlihat seperti "modelnya jelek".

## Yang **tidak** berubah dari v6

Data, kosakata, augmentasi, dan **pembagian data** diambil apa adanya dari v6
(pembagian berdasarkan teks unik, seed 2026). Jadi v6.1 bisa dibandingkan
langsung dengan v6, bukan percobaan yang berbeda.
""")

# =============================================================================
# CELL 1..6 - reused verbatim from v6, only the output paths are renamed
# =============================================================================
source_notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
reused = [c for c in source_notebook["cells"] if c["cell_type"] == "code"][:6]

RENAMES = {
    'inferences" / "notebook_v6"': 'inferences" / "notebook_v6_1"',
    'models" / "models_v6"': 'models" / "models_v6_1"',
    'vocab_v6.json': 'vocab_v6_1.json',
    'split_v6.json': 'split_v6_1.json',
    'test_indices_v6.json': 'test_indices_v6_1.json',
}

for index, cell in enumerate(reused, start=1):
    text = "".join(cell["source"])
    for old, new in RENAMES.items():
        text = text.replace(old, new)
    if index == 1:
        # Config: the 2D-CTC model is trained from scratch, so it needs one usable
        # learning rate everywhere (no differential LR, no warm start).
        text = text.replace(
            '"max_epochs": 14,          # v3.3.1 pinned its best at epoch 17',
            '"max_epochs": 6,           # v6.1: enough to see the trend, not a full run')
        # v6.1 trains with num_workers=0. With workers, this Windows box raises
        # "Couldn't open shared file mapping, error 1455" (ERROR_COMMITMENT_LIMIT)
        # and the loop then waits forever for batches that never arrive. One step
        # costs 0.87 s of compute against 0.013 s of serial loading, so workers
        # were not buying anything here anyway.
        text = text.replace('"num_workers": 2,', '"num_workers": 0,')
    code(text)

# =============================================================================
# CELL 7 - the 2D-CTC loss, verbatim from the verified module
# =============================================================================
code(f'''
# =============================================================================
# CELL 7 - fungsi kerugian 2D-CTC (Wan et al., 2019)
# =============================================================================
# Kode di bawah adalah salinan PERSIS dari scripts/ctc2d_wan2019.py, file yang
# sudah diverifikasi terhadap brute force (lihat tabel di sel narasi). Disimpan
# sebagai base64 supaya tanda kutip dan karakter Jawa tidak rusak saat notebook
# dipindah ke Colab/Kaggle.
# =============================================================================
import base64 as _b64

_CTC2D_SOURCE = _b64.b64decode(
    "{CTSC2D_B64}"
).decode("utf-8")

import types as _types
_ctc2d = _types.ModuleType("ctc2d_wan2019")
exec(compile(_CTC2D_SOURCE, "ctc2d_wan2019.py", "exec"), _ctc2d.__dict__)

log_2d_ctc_loss = _ctc2d.log_2d_ctc_loss
greedy_2d_decode = _ctc2d.greedy_2d_decode
print("2D-CTC loss siap dipakai")
''')

# =============================================================================
# CELL 8 - the model + metrics (CER and WER)
# =============================================================================
code(r'''
# =============================================================================
# CELL 8 - model 2D-CTC dari nol + metrik CER dan WER
# =============================================================================
# Perhatikan letak perbedaannya dengan baseline v6: TIDAK ADA
# adaptive_avg_pool2d(features, (1, None)). Tinggi peta fitur dibiarkan 8 baris,
# jadi sandhangan di atas/bawah glyph tetap punya barisnya sendiri.
#
# Dua kepala (head) sesuai paper bagian 3.1:
#   - class_head      : peta probabilitas kelas  (B, H, W, |Omega|)
#   - transition_head : peta transisi jalur Psi  (B, W-1, H)
# Tanpa transition_head, bobot transisi terkunci seragam 1/H dan peluang
# maksimum yang bisa dicapai terbatas (W-1)*log(H); model lalu macet dan
# terlihat seperti "tidak belajar".
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import Levenshtein


class GridCTCRNN(nn.Module):
    """CNN dari nol -> peta 8 x 128 -> 2D-CTC. Tanpa bobot pra-latih."""

    def __init__(self, num_classes, rows=8):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d((2, 2)),                       # 32 x 256
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d((2, 2)),                       # 16 x 128
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                       # 8  x 128
            nn.Conv2d(128, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(True),
            nn.Conv2d(192, 192, 3, padding=1, groups=192), nn.ReLU(True),
        )
        self.class_head = nn.Conv2d(192, num_classes, 1)
        self.transition_head = nn.Conv2d(192, 1, 1)

    def forward(self, images):
        features = self.cnn(images)                              # (B,192,8,128)
        class_logits = self.class_head(features)                 # (B,C,8,128)
        log_probs = F.log_softmax(class_probs_permute(class_logits), dim=3)

        # peta transisi: tinggi spasial = baris asal, dinormalkan per kolom
        transition = self.transition_head(features).squeeze(1)    # (B,8,128)
        transition = transition.permute(0, 2, 1)[:, :-1, :]       # (B,W-1,H)
        log_psi = F.log_softmax(transition, dim=2)
        return log_probs, log_psi


def class_probs_permute(logits):
    """(B,C,H,W) -> (B,H,W,C): kelas jadi dimensi terakhir."""
    return logits.permute(0, 2, 3, 1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --- metrik -----------------------------------------------------------------
def calculate_cer(preds, truths):
    """Character Error Rate: jarak edit karakter dibagi panjang ground truth."""
    scores = []
    for prediction, truth in zip(preds, truths):
        if not truth:
            scores.append(0.0 if not prediction else 1.0)
            continue
        scores.append(Levenshtein.distance(prediction, truth) / len(truth))
    return sum(scores) / len(scores) if scores else 0.0


def calculate_wer(preds, truths):
    """Word Error Rate: jarak edit pada tingkat KATA, dibagi jumlah kata."""
    scores = []
    for prediction, truth in zip(preds, truths):
        truth_words = str(truth).split()
        prediction_words = str(prediction).split()
        if not truth_words:
            scores.append(0.0 if not prediction_words else 1.0)
            continue
        scores.append(
            Levenshtein.distance(prediction_words, truth_words) / len(truth_words))
    return sum(scores) / len(scores) if scores else 0.0


def sequence_accuracy(preds, truths):
    return sum(1 for p, t in zip(preds, truths) if p == t) / len(preds)


def decode_batch(log_probs):
    """Indeks kelas hasil decode 2D-CTC -> string aksara Jawa."""
    decoded = greedy_2d_decode(log_probs)
    return ["".join(idx_to_char.get(index, "") for index in ids) for ids in decoded]


def build_model():
    """Model dari nol: satu learning rate seragam, tanpa bobot pra-latih."""
    model = GridCTCRNN(num_classes).to(base.device)
    print(f"parameter model 2D-CTC: {count_parameters(model):,} (dari nol)")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["baseline_lr"],
        weight_decay=CONFIG["weight_decay"],
    )
    return model, optimizer
''')

# =============================================================================
# CELL 9 - evaluation helper shared by validation and test
# =============================================================================
code(r'''
# =============================================================================
# CELL 9 - satu fungsi evaluasi, dipakai untuk validasi DAN test
# =============================================================================
# Memakai greedy decode dari paper (bagian 3.2): per kolom ambil baris dan kelas
# terbaik, lalu di-collapse seperti CTC 1D.
# =============================================================================
@torch.no_grad()
def evaluate(model, loader):
    """Kembalikan (loss, CER, WER, akurasi urutan, daftar prediksi, daftar target)."""
    model.eval()
    total_loss, batches = 0.0, 0
    predictions, truths = [], []
    for images, flat_targets, target_lengths in loader:
        images = images.to(base.device)
        flat = flat_targets.to(base.device)
        lengths = target_lengths.to(base.device)

        padded = torch.zeros(images.shape[0], int(lengths.max()),
                             dtype=torch.long, device=base.device)
        start = 0
        for row, length in enumerate(lengths.tolist()):
            padded[row, :length] = flat[start:start + length]
            start += length

        log_probs, log_psi = model(images)
        loss = log_2d_ctc_loss(log_probs, padded, lengths, weight=log_psi)
        if torch.isfinite(loss):
            total_loss += loss.item()
            batches += 1

        predictions.extend(decode_batch(log_probs))
        start = 0
        for length in lengths.tolist():
            truths.append("".join(idx_to_char.get(int(i), "")
                                  for i in flat[start:start + length].tolist()))
            start += length

    model.train()
    return (total_loss / max(batches, 1), calculate_cer(predictions, truths),
            calculate_wer(predictions, truths),
            sequence_accuracy(predictions, truths), predictions, truths)
''')

# =============================================================================
# CELL 10 - training loop with live progress and CER+WER per epoch
# =============================================================================
code(r'''
# =============================================================================
# CELL 10 - loop pelatihan (CER dan WER dicetak tiap epoch)
# =============================================================================
# Pemilihan model terbaik memakai CER pada split validasi. Split test tetap
# terkunci dan tidak disentuh di sel ini.
# =============================================================================
import time
from matplotlib import pyplot as plt


class ProgressLoader:
    """Cetak satu baris kemajuan tiap `every` batch (pengganti tqdm)."""

    def __init__(self, loader, tag="", every=200):
        self.loader, self.tag, self.every = loader, tag, every

    def __iter__(self):
        total = len(self.loader)
        started = time.time()
        for index, batch in enumerate(self.loader, 1):
            yield batch
            if index % self.every == 0 or index == total:
                elapsed = time.time() - started
                rate = index / elapsed if elapsed else 0
                left = (total - index) / rate / 60 if rate else 0
                print(f"  {self.tag} {index}/{total} | {rate:.2f} langkah/detik | "
                      f"{elapsed / 60:.1f} menit berjalan | sisa ~{left:.0f} menit",
                      flush=True)

    def __len__(self):
        return len(self.loader)


def train_model(model, optimizer, epochs, patience):
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=CONFIG["scheduler_factor"],
        patience=CONFIG["scheduler_patience"], threshold=0.001,
        min_lr=CONFIG["min_lr"],
    )
    best_path = CKPT_DIR / "best_aksara_jawa_v6_1.pth"
    last_path = CKPT_DIR / "latest_aksara_jawa_v6_1.pth"
    history = {"train_loss": [], "val_loss": [], "val_cer": [], "val_wer": [],
               "val_seq_acc": []}
    best_cer, stale = float("inf"), 0
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running, batches = 0.0, 0
        for images, flat_targets, target_lengths in ProgressLoader(
                mixed_loader, tag=f"epok {epoch}"):
            images = images.to(base.device)
            flat = flat_targets.to(base.device)
            lengths = target_lengths.to(base.device)

            padded = torch.zeros(images.shape[0], int(lengths.max()),
                                 dtype=torch.long, device=base.device)
            start = 0
            for row, length in enumerate(lengths.tolist()):
                padded[row, :length] = flat[start:start + length]
                start += length

            log_probs, log_psi = model(images)
            loss = log_2d_ctc_loss(log_probs, padded, lengths, weight=log_psi)
            if not torch.isfinite(loss):
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            running += loss.item()
            batches += 1

        train_loss = running / max(batches, 1)
        val_loss, val_cer, val_wer, val_seq, _, _ = evaluate(model, val_loader)
        scheduler.step(val_cer)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_cer"].append(val_cer)
        history["val_wer"].append(val_wer)
        history["val_seq_acc"].append(val_seq)

        print(f"EPOK {epoch}/{epochs} | train_loss {train_loss:.4f} | "
              f"val_loss {val_loss:.4f} | val_CER {val_cer:.4f} | "
              f"val_WER {val_wer:.4f} | val_seq_acc {val_seq:6.1%} | "
              f"lr {optimizer.param_groups[0]['lr']:.2e} | "
              f"{(time.time() - started) / 60:.1f} menit", flush=True)

        if val_cer < best_cer - 1e-4:
            best_cer, stale = val_cer, 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "val_cer": val_cer, "val_wer": val_wer,
                        "config": CONFIG}, best_path)
            print(f"  -> CER validasi terbaik: {best_cer:.4f} (disimpan)")
        else:
            stale += 1
            if stale >= patience:
                print(f"berhenti awal: {stale} epok tanpa perbaikan")
                break

        torch.save({"model_state": model.state_dict(), "epoch": epoch,
                    "val_cer": val_cer, "config": CONFIG}, last_path)

    with open(OUT_DIR / "history_v6_1.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
    return history


def plot_history(history, path):
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    epochs = list(range(1, len(history["train_loss"]) + 1))
    axes[0].plot(epochs, history["train_loss"], label="latih (campuran)")
    axes[0].plot(epochs, history["val_loss"], "--", label="validasi")
    axes[0].set_title("Loss 2D-CTC")
    axes[1].plot(epochs, history["val_cer"], label="CER validasi")
    axes[1].plot(epochs, history["val_wer"], "--", label="WER validasi")
    axes[1].set_title("CER dan WER (validasi)")
    for axis in axes:
        axis.set_xlabel("epok")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print("kurva ->", path)
''')

# =============================================================================
# CELL 11 - run the training
# =============================================================================
code(r'''
# =============================================================================
# CELL 11 - jalankan pelatihan
# =============================================================================
run_epochs = CONFIG["quick_epochs"] if CONFIG["QUICK_TEST"] else CONFIG["max_epochs"]
model_2d, optimizer_2d = build_model()

resume_path = CKPT_DIR / "latest_aksara_jawa_v6_1.pth"
if resume_path.exists() and not CONFIG["QUICK_TEST"]:
    resume = torch.load(resume_path, map_location=base.device, weights_only=True)
    model_2d.load_state_dict(resume["model_state"])
    print(f"melanjutkan dari epok {resume['epoch'] + 1}")
else:
    print("mulai dari nol")

history = train_model(model_2d, optimizer_2d, run_epochs,
                      patience=CONFIG["early_stop_patience"])
plot_history(history, OUT_DIR / "curves_v6_1.png")
''')

# =============================================================================
# CELL 12 - error analysis on the validation split
# =============================================================================
code(r'''
# =============================================================================
# CELL 12 - analisis kesalahan pada data VALIDASI
# =============================================================================
# Menjawab pertanyaan "model ini salahnya di mana?". Semua contoh di sini berasal
# dari split validasi, bukan test, jadi aman untuk diiterasi.
# =============================================================================
import collections

best_state = torch.load(CKPT_DIR / "best_aksara_jawa_v6_1.pth",
                        map_location=base.device, weights_only=True)
model_2d.load_state_dict(best_state["model_state"])
val_loss, val_cer, val_wer, val_seq, val_preds, val_truths = evaluate(
    model_2d, val_loader)

print(f"VALIDASI n={len(val_truths)} | loss {val_loss:.4f} | "
      f"CER {val_cer:.4f} | WER {val_wer:.4f} | seq_acc {val_seq:.1%}\n")

rows = []
for index, prediction, truth in zip(SPLIT["val"], val_preds, val_truths):
    rows.append({
        "index": index,
        "pred": prediction,
        "truth": truth,
        "cer": calculate_cer([prediction], [truth]),
        "manual": bool(manual_flags[index]),
    })


def show_edit_ops(prediction, truth, limit=6):
    """Karakter pengganti / hilang / lebih, supaya kesalahannya terbaca."""
    operations = collections.Counter()
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(prediction, truth):
        if tag == "equal":
            continue
        for char in truth[j1:j2]:
            operations[("hilang", char)] += 1
        for char in prediction[i1:i2]:
            operations[("lebih", char)] += 1
        if tag == "replace":
            for char in truth[j1:j2]:
                operations[("salah-baca", char)] += 1
    return operations.most_common(limit)


# --- kesalahan terbanyak ------------------------------------------------------
confusion = collections.Counter()
for row in rows:
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(row["pred"], row["truth"]):
        if tag == "equal":
            continue
        confusion[(row["pred"][i1:i2] or "∅", row["truth"][j1:j2] or "∅")] += 1
print("10 kesalahan karakter terbanyak (prediksi -> seharusnya, jumlah):")
for (prediction, truth), count in confusion.most_common(10):
    print(f"  {prediction!r} -> {truth!r}  x{count}")

# --- baris terburuk ----------------------------------------------------------
print("\n5 baris dengan CER tertinggi:")
for row in sorted(rows, key=lambda item: -item["cer"])[:5]:
    print(f"  CER {row['cer']:.3f} | {'manual' if row['manual'] else 'NusaAksara'} "
          f"| #{row['index']}")
    print(f"    pred : {row['pred'][:60]!r}")
    print(f"    benar: {row['truth'][:60]!r}")
    print(f"    ops  : {show_edit_ops(row['pred'], row['truth'])}")

# --- per sumber --------------------------------------------------------------
for label, subset in (("NusaAksara", [r for r in rows if not r["manual"]]),
                      ("manual", [r for r in rows if r["manual"]])):
    if not subset:
        continue
    predicted = [r["pred"] for r in subset]
    truth = [r["truth"] for r in subset]
    print(f"\n{label:<10} n={len(subset):>3} | CER {calculate_cer(predicted, truth):.4f}"
          f" | WER {calculate_wer(predicted, truth):.4f}"
          f" | seq_acc {sequence_accuracy(predicted, truth):.1%}")

import pandas as pd
pd.DataFrame(rows).to_csv(OUT_DIR / "val_errors_v6_1.csv", index=False,
                          encoding="utf-8-sig")
print("\ndetail kesalahan validasi ->", OUT_DIR / "val_errors_v6_1.csv")
''')

# =============================================================================
# CELL 13 - locked test evaluation
# =============================================================================
code(r'''
# =============================================================================
# CELL 13 - evaluasi pada split TEST (sekali saja)
# =============================================================================
# Split test terkunci sejak CELL 5 dan baru disentuh di sini.
# =============================================================================
test_loss, test_cer, test_wer, test_seq, test_preds, test_truths = evaluate(
    model_2d, test_loader)

print(f"TEST n={len(test_truths)} | loss {test_loss:.4f} | CER {test_cer:.4f} | "
      f"WER {test_wer:.4f} | seq_acc {test_seq:.1%}")

summary = pd.DataFrame([{
    "model": "2D-CTC (dari nol)",
    "split": "test",
    "n": len(test_truths),
    "CER": round(test_cer, 4),
    "WER": round(test_wer, 4),
    "char_acc": f"{(1 - test_cer) * 100:.2f}%",
    "seq_acc": f"{test_seq * 100:.2f}%",
}])
print()
print(summary.to_string(index=False))
summary.to_csv(OUT_DIR / "metrics_v6_1.csv", index=False)

pd.DataFrame({
    "index": SPLIT["test"], "pred": test_preds, "truth": test_truths,
    "manual": [bool(manual_flags[i]) for i in SPLIT["test"]],
}).to_csv(OUT_DIR / "test_results_v6_1.csv", index=False, encoding="utf-8-sig")
print("\nartefak di:", OUT_DIR)
''')

notebook = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {OUT} | {len(CELLS)} cells")
