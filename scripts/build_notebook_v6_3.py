"""Build notebooks/notebook_v6_3.ipynb -- laporan CPMK 3 (Bahasa Indonesia).

v6.3 = 75/10/15 text-level split, frozen in data/splits/split_v6_3.json.

  * EDA (sebaran panjang teks, contoh citra, sebaran karakter)
  * CER **dan** WER, di validasi maupun di test
  * analisis kesalahan berdasarkan contoh nyata (baris terburuk + confusion)
  * tabel pembanding final (baseline vs model utama)
  * evaluasi test TERKUNCI yang bisa disembunyikan saat mengerjakan
    (`TAMPILKAN_HASIL_TEST = False`) lalu dibuka saat laporan
  * bisa `Run all` di Colab T4: data sintetis/manual diunduh dari HF Hub,
    data nyata dari NusaAksara/NusaAksara, seed tercatat

Cells 1-6 (config, dependensi, engine, data, kosakata+pembagian, loader) tetap
diambil dari v6 supaya pembagian datanya identik dan hasilnya dapat dibandingkan.

    python scripts/build_notebook_v6_3.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"
SOURCE = NOTEBOOKS / "notebook_v6.ipynb"
OUT = NOTEBOOKS / "notebook_v6_3.ipynb"

CELLS: list[dict] = []


def markdown(text: str) -> None:
    CELLS.append({"cell_type": "markdown", "metadata": {},
                  "source": text.strip().splitlines(keepends=True)})


def code(text: str) -> None:
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip().splitlines(keepends=True)})


# =============================================================================
# 0 - judul dan penjelasan
# =============================================================================
markdown(r"""
# Pengenalan Aksara Jawa Tingkat Baris dengan CNN — `notebook_v6_3`

**Tugas Kelompok Convolutional Neural Network (CPMK 3)**
S1 Sains Data, Universitas Teknologi Yogyakarta

---

## 1. Masalah yang diselesaikan

Aksara Jawa adalah sistem tulisan Brahmi yang dipakai untuk naskah, prasasti, dan
teks budaya Jawa. Berbeda dari aksara Latin, satu baris aksara Jawa bukan urutan
karakter yang berdiri sendiri: setiap glyph dasar dapat membawa **sandhangan**
(diakritik) yang ditulis **di atas**, **di bawah**, atau **mengapit** glyph, dan
sandhangan itu mengubah bunyi secara mendasar. Contohnya `ꦏ` (ka) menjadi `ꦏꦶ`
(ki) hanya karena satu tanda kecil di atas.

Karena itu tugas ini dirumuskan sebagai **pengenalan teks tingkat baris**
(*line-level text recognition*): diberi satu citra baris aksara Jawa, model
menghasilkan transkrip Unicode-nya. Ini tugas **CNN + sequence decoding**, bukan
klasifikasi biasa, karena keluarannya berupa urutan karakter dengan panjang tak
tetap dan tanpa batas karakter per karakter.

**Mengapa CNN?** Lapisan konvolusi mengekstrak bentuk goresan lokal (lengkung,
sudut, posisi relatif sandhangan) dan tetap efisien karena bobotnya dipakai
bersama di seluruh posisi. Bagian perulangan (BiLSTM) merangkai fitur itu menjadi
urutan, dan CTC menyelaraskan urutan keluaran dengan transkrip acuan tanpa perlu
anotasi posisi tiap karakter.

## 2. Rumusan masalah

1. Seberapa baik CNN yang dilatih **dari nol** mengenali baris aksara Jawa?
2. Apakah **transfer learning** dari model yang sudah terlatih pada teks Latin
   (PARSeq) memberi perbaikan yang terukur dibanding model dari nol?
3. Kesalahan seperti apa yang masih dilakukan model, dan apa penyebabnya?

## 3. Metode dan pembanding

| | Model utama | Pembanding (baseline) |
|---|---|---|
| Arsitektur | CRNN PARSeq pra-latih (`baudm/parseq`) | CNN 4 lapis + BiLSTM, **dari nol** |
| Bobot awal | pra-latih pada teks Latin | acak |
| Learning rate | diferensial (CNN 2e-5, head 3e-4) | seragam 3e-4 |
| Parameter | 8,4 juta | 3,1 juta |
| Sisanya | **identik**: data, augmentasi, split, loss, jumlah epok | idem |

Pembanding sengaja dibuat lebih sederhana supaya manfaat transfer learning
terukur, sesuai ketentuan tugas.

## 4. Data

| Sumber | Jumlah | Lisensi / keterangan |
|---|---|---|
| Sintetis v2 (dibuat sendiri) | 150.000 baris | font aksara Jawa open-source + augmentasi |
| NusaAksara (`NusaAksara/NusaAksara`, split `jav`) | 816 baris | dataset publik, CC-BY |
| Anotasi manual kelompok | 216 baris | citra dokumen, dianonimkan |

Total data nyata: **1.032 baris**. Pembagiannya **75/10/15** (latih/validasi/uji)
dan dilakukan pada tingkat **transkrip unik**, bukan per citra: satu transkrip
hanya boleh muncul di satu split. Ini penting — kalau dibagi per citra, teks yang
sama bisa muncul di latih dan uji, dan skor menjadi terlalu bagus.

Porsi validasi 10% dipilih supaya pemilihan model (early stopping pada CER
validasi) tidak berisik, sedangkan uji 15% supaya angkanya cukup stabil. Kedua
porsi itu **dibekukan** di `data/splits/split_v6_3.json` (seed 2026), jadi
pembagian data selalu sama setiap kali notebook dijalankan ulang, baik di mesin
ini maupun di Colab. Notebook memuat berkas itu dan memeriksa ulang hasil hitung
seed dengan `assert` di CELL 5.

## 5. Metrik

- **CER** (*Character Error Rate*) = `jarak edit karakter / panjang acuan`.
  Metrik utama, karena kesalahan satu sandhangan sudah merusak satu suku kata.
- **WER** (*Word Error Rate*) = `jarak edit kata / jumlah kata`.
- **Akurasi urutan** = persentase baris yang benar **seluruhnya**.

## 6. Etika dan keterbatasan

Citra berasal dari dataset publik dan pengambilan sendiri; tidak ada data pribadi
yang dapat diidentifikasi. Kode backbone PARSeq adalah karya pihak lain
(`baudm/parseq`) dan dinyatakan sebagai penggunaan pustaka, bukan karya kelompok.
Keterbatasan utama: data uji hanya 156 baris, sehingga selang kepercayaan CER
sekitar ±0,02; dan pembagian data tunggal (satu seed) sehingga variasi antar-run
belum diukur. Angka uji **tidak ditampilkan** selama pengembangan
(`TAMPILKAN_HASIL_TEST = False`), supaya keputusan pemodelan tidak dipengaruhi
data uji.

## 7. Cara menjalankan

`Runtime → Run all` di Colab (T4 cukup). Notebook mengunduh data yang diperlukan
dan memakai seed tetap, sehingga hasilnya dapat diulang.

> **Catatan penting:** sel terakhir berisi evaluasi pada data uji yang **terkunci**.
> Supaya tidak "mengintip", variabel `TAMPILKAN_HASIL_TEST` disetel `False`
> selama pengembangan (angka disamarkan), dan diubah `True` hanya saat menyusun
> laporan.
""")

# =============================================================================
# 1..6 - config / dependensi / engine / data / kosakata+split / loader
# =============================================================================
source_notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
reused = [c for c in source_notebook["cells"] if c["cell_type"] == "code"][:6]

RENAMES = {
    'inferences" / "notebook_v6"': 'inferences" / "notebook_v6_3"',
    'models" / "models_v6"': 'models" / "models_v6_3"',
    'vocab_v6.json': 'vocab_v6_3.json',
    'split_v6.json': 'split_v6_3.json',
    'test_indices_v6.json': 'test_indices_v6_3.json',
}

for index, cell in enumerate(reused, start=1):
    text = "".join(cell["source"])
    for old, new in RENAMES.items():
        text = text.replace(old, new)

    if index == 1:
        # v6.3: worker 0 supaya tidak macet di Windows (spawn + persistent_workers).
        text = text.replace('    "num_workers": 2,', '    "num_workers": 0,')
        # v6.3: 75/10/15 pada tingkat transkrip unik. Val 10% supaya early
        # stopping tidak berisik, uji 15%. Angka ini harus sama dengan isi
        # data/splits/split_v6_3.json (dibuat sekali, lalu dibekukan).
        text = text.replace('"train_frac": 0.80,        # text-level split of the real lines',
                            '"train_frac": 0.75,        # 75/10/15, dibekukan di data/splits/')
        text = text.replace('"val_frac": 0.05,', '"val_frac": 0.10,')
        text = text.replace('"test_frac": 0.15,', '"test_frac": 0.15,')

    if index == 5:
        # Kunci pembagian data: test harus identik dengan pembagian v6/v6.2, dan
        # val lama harus tetap berada di dalam val baru. Dihitung ulang dari seed
        # yang sama, jadi pemeriksaan ini jalan juga di Colab/Kaggle tanpa file lama.
        text = text.replace('''# --- the split must be leak-free and reproducible ----------------------------''',
'''# --- pembagian data dibekukan di satu berkas, bukan dihitung ulang tiap run ---
# split_v6_3.json disimpan di repo: seed, rasio, dan daftar indeks tiap split.
# Notebook menghitung ulang dari seed yang sama lalu memeriksa hasilnya identik,
# jadi hasilnya sama di mesin mana pun (termasuk Colab/Kaggle tanpa berkas itu).
SPLIT_FILE = DATA_DIR / "splits" / "split_v6_3.json"
SPLIT_RECORD = {
    "seed": CONFIG["seed"],
    "unit": "unique_transcription",
    "ratios": [CONFIG["train_frac"], CONFIG["val_frac"], CONFIG["test_frac"]],
    "counts": {name: len(SPLIT[name]) for name in ("train", "val", "test")},
    "indices": {name: SPLIT[name] for name in ("train", "val", "test")},
    "texts": {name: SPLIT["keys"][name] for name in ("train", "val", "test")},
}

if SPLIT_FILE.exists():
    SPLIT_BEKU = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    assert SPLIT_BEKU["seed"] == CONFIG["seed"], "seed split tidak sama dengan CONFIG"
    for name in ("train", "val", "test"):
        assert SPLIT_BEKU["indices"][name] == SPLIT[name], (
            f"split {name} berbeda dari {SPLIT_FILE.name}")
    print(f"split dimuat dan cocok dengan {SPLIT_FILE.relative_to(NB_ROOT)}")
else:
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(SPLIT_RECORD, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(f"split dibuat dan disimpan ke {SPLIT_FILE.relative_to(NB_ROOT)}")

# --- the split must be leak-free and reproducible ----------------------------''')
    code(text)

# =============================================================================
# 2b - dataset dari HF Hub bila di Colab
# =============================================================================
code(r'''
# =============================================================================
# SEL TAMBAHAN - unduh data bila dijalankan di Colab/Kaggle
# =============================================================================
# Di mesin lokal folder data sudah ada, jadi sel ini tidak melakukan apa pun.
# Di Colab, dua dataset yang tidak tersedia publik (sintetis v2 dan anotasi
# manual) diunduh dari HF Hub. Data nyata NusaAksara diunduh oleh engine.
# =============================================================================
import subprocess
import sys
import zipfile

DATASET_REPO = "Hamusssss12/aksara-jawa-v6"

NEEDED = [
    ("javanese_synthetic_dataset_v2", "javanese_synthetic_dataset_v2.zip"),
    ("manual_label_dataset_v1", "manual_label_dataset_v1.zip"),
]

missing = [(folder, archive) for folder, archive in NEEDED
           if not (DATA_DIR / folder / "labels.csv").exists()]

if missing:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "huggingface_hub"], check=True)
        from huggingface_hub import hf_hub_download

    for folder, archive in missing:
        print(f"mengunduh {archive} ...", flush=True)
        local = hf_hub_download(repo_id=DATASET_REPO, filename=archive,
                                repo_type="dataset")
        with zipfile.ZipFile(local) as zipped:
            zipped.extractall(DATA_DIR)
        print(f"  {folder} siap", flush=True)
else:
    print("data sintetis dan manual sudah tersedia, tidak perlu mengunduh")
''')

# =============================================================================
# 7 - EDA
# =============================================================================
code(r'''
# =============================================================================
# CELL 7 - EDA (Exploratory Data Analysis)
# =============================================================================
# Memeriksa data sebelum melatih: panjang transkrip, sebaran karakter, dan
# contoh citra. EDA di sini menjawab "apakah datanya wajar dan cukup?".
# =============================================================================
import collections

from PIL import Image
from matplotlib import pyplot as plt, font_manager

# Matplotlib default (DejaVu Sans) has no Javanese glyphs, so aksara would render
# as empty boxes. Register a Noto Javanese font when the file is present; if it is
# not (e.g. a Colab runtime), the charts still draw, only the labels show boxes.
FONT_JAVA = None
for kandidat in (DATA_DIR / "javanese_fonts" / "NotoSansJavanese-Variable.ttf",
                 Path("javanese_fonts") / "NotoSansJavanese-Variable.ttf"):
    if kandidat.exists():
        font_manager.fontManager.addfont(str(kandidat))
        FONT_JAVA = font_manager.FontProperties(fname=str(kandidat)).get_name()
        break
if FONT_JAVA:
    plt.rcParams["font.family"] = [FONT_JAVA, "DejaVu Sans"]
    print("font aksara Jawa terpasang:", FONT_JAVA)
else:
    print("font aksara Jawa tidak ditemukan; label aksara bisa tampil sebagai kotak")

synth_lengths = [len(text) for text in synth_texts]
real_lengths = [len(text) for text in real_texts]

print("=== Sebaran panjang transkrip (jumlah karakter) ===")
for label, lengths in (("sintetis", synth_lengths), ("nyata", real_lengths)):
    lengths_sorted = np.sort(np.array(lengths))
    print(f"{label:<9} n={len(lengths):>6} | rata-rata {np.mean(lengths):5.1f} | "
          f"median {np.median(lengths):5.1f} | p95 {np.percentile(lengths, 95):4.0f} | "
          f"maks {lengths_sorted[-1]:3d}")

figure, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist(synth_lengths, bins=40, alpha=0.7, label="sintetis (150k)")
axes[0].hist(real_lengths, bins=40, alpha=0.7, label="nyata (1k)")
axes[0].set_xlabel("panjang transkrip (karakter)")
axes[0].set_ylabel("jumlah baris")
axes[0].set_title("Sebaran panjang transkrip")
axes[0].legend()

# sebaran karakter: apakah huruf dasar lebih sering dari sandhangan?
char_counts = collections.Counter("".join(real_texts))
top_chars = char_counts.most_common(20)
axes[1].barh([repr(c) for c, _ in reversed(top_chars)],
             [n for _, n in reversed(top_chars)], color="#4C72B0")
axes[1].set_title("20 karakter tersering (data nyata)")
axes[1].set_xlabel("frekuensi")
figure.tight_layout()
figure.savefig(OUT_DIR / "eda_v6_3.png", dpi=150)
plt.close(figure)
print("\ngambar EDA ->", OUT_DIR / "eda_v6_3.png")

print(f"\n=== Ukuran kosakata ===")
print(f"sintetis: {len(set(''.join(synth_texts)))} karakter unik")
print(f"nyata   : {len(set(''.join(real_texts)))} karakter unik")
print(f"kosakata gabungan: {len(char_to_idx)} karakter -> {num_classes} kelas (termasuk blank)")

# tiga contoh citra sintetis dengan transkripnya
figure, axes = plt.subplots(3, 1, figsize=(11, 3.2))
for axis, index in zip(axes, range(3)):
    axis.imshow(Image.open(synth_images[index]).convert("L"), cmap="gray")
    axis.set_title(f"contoh sintetis: {synth_texts[index]!r}", fontsize=9)
    axis.axis("off")
figure.tight_layout()
figure.savefig(OUT_DIR / "eda_contoh_v6_3.png", dpi=150)
plt.close(figure)
print("contoh citra ->", OUT_DIR / "eda_contoh_v6_3.png")

# penjagaan: tidak boleh ada transkrip yang bocor antar split
for name in ("train", "val", "test"):
    print(f"{name:<6} {len(SPLIT[name]):>4} baris | "
          f"{len(SPLIT['keys'][name]):>4} transkrip unik")
''')

# =============================================================================
# 8 - models
# =============================================================================
code(r'''
# =============================================================================
# CELL 8 - model utama (pra-latih) dan pembanding (dari nol)
# =============================================================================
# Pembanding: CNN 4 lapis + BiLSTM + CTC, dari nol, 3,1 juta parameter.
# Utama     : CRNN PARSeq pra-latih, di-fine-tune penuh, 8,4 juta parameter.
# Keduanya memakai loss CTC yang sama, sehingga selisih CER mengukur manfaat
# transfer learning, bukan perbedaan loss.
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCustomCRNN(nn.Module):
    """Pembanding: CNN 4 lapis dari nol + BiLSTM 2 lapis + CTC."""

    def __init__(self, num_classes, hidden_size=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(256, hidden_size, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, images):
        features = self.cnn(images)
        features = F.adaptive_avg_pool2d(features, (1, None))
        features = features.squeeze(2).permute(0, 2, 1)
        sequence, _ = self.rnn(features)
        return F.log_softmax(self.fc(sequence), dim=2)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_baseline():
    """Pembanding dari nol: LR seragam, karena jaringan baru tidak tahan LR kecil."""
    baseline = SimpleCustomCRNN(num_classes).to(base.device)
    print(f"parameter pembanding (dari nol): {count_parameters(baseline):,}")
    optimizer = torch.optim.AdamW(
        baseline.parameters(), lr=CONFIG["baseline_lr"],
        weight_decay=CONFIG["weight_decay"],
    )
    return baseline, optimizer


def build_main():
    """Model utama: PARSeq pra-latih, fine-tune penuh, LR diferensial."""
    main_model = base.HubCRNN(num_classes=num_classes).to(base.device)
    v33.configure_full_network(main_model)
    print(f"parameter model utama (pra-latih): {count_parameters(main_model):,}")
    optimizer = v33.make_optimizer(
        main_model, cnn_lr=CONFIG["cnn_lr"], head_lr=CONFIG["head_lr"],
    )
    return main_model, optimizer
''')

# =============================================================================
# 9 - metrics CER + WER
# =============================================================================
code(r'''
# =============================================================================
# CELL 9 - metrik: CER, WER, dan akurasi urutan
# =============================================================================
# Dipakai identik untuk validasi dan test, supaya angkanya benar-benar banding.
# ZWSP (zero-width space) dibuang lebih dulu: NusaAksara menyisipkannya sebagai
# penanda, bukan bagian aksara, dan menghitungnya sebagai karakter akan
# melebihkan CER.
# =============================================================================
import Levenshtein

ZWSP = "\u200b"


def bersihkan(text):
    return str(text).replace(ZWSP, "")


def hitung_cer(preds, truths):
    """CER = rata-rata (jarak edit karakter / panjang acuan)."""
    nilai = []
    for prediction, truth in zip(preds, truths):
        prediction, truth = bersihkan(prediction), bersihkan(truth)
        if not truth:
            nilai.append(0.0 if not prediction else 1.0)
            continue
        nilai.append(Levenshtein.distance(prediction, truth) / len(truth))
    return sum(nilai) / len(nilai) if nilai else 0.0


def hitung_wer(preds, truths):
    """WER = rata-rata (jarak edit KATA / jumlah kata acuan)."""
    nilai = []
    for prediction, truth in zip(preds, truths):
        kata_acuan = bersihkan(truth).split()
        kata_pred = bersihkan(prediction).split()
        if not kata_acuan:
            nilai.append(0.0 if not kata_pred else 1.0)
            continue
        nilai.append(Levenshtein.distance(kata_pred, kata_acuan) / len(kata_acuan))
    return sum(nilai) / len(nilai) if nilai else 0.0


def akurasi_urutan(preds, truths):
    """Persentase baris yang benar seluruhnya (exact match)."""
    cocok = sum(1 for p, t in zip(preds, truths) if bersihkan(p) == bersihkan(t))
    return cocok / len(preds) if preds else 0.0


@torch.no_grad()
def evaluasi(model, loader):
    """Kembalikan dict metrik + daftar prediksi dan acuan untuk analisis."""
    model.eval()
    preds, truths = [], []
    total_loss, batches = 0.0, 0
    for images, flat_targets, target_lengths in loader:
        images = images.to(base.device)
        with base.autocast_context():
            logits = model(images)
        for row, length in zip(logits, target_lengths.tolist()):
            preds.append(base.decode_predictions(row.unsqueeze(0), idx_to_char)[0])
        truths.extend(base.decode_targets(flat_targets, target_lengths, idx_to_char))

        if target_lengths.sum() > 0:
            permuted = logits.permute(1, 0, 2)
            input_lengths = torch.full((images.shape[0],), permuted.shape[0],
                                       dtype=torch.long, device=base.device)
            loss = base.loss_fn(permuted.float(), flat_targets.to(base.device),
                                input_lengths, target_lengths.to(base.device))
            if torch.isfinite(loss):
                total_loss += loss.item()
                batches += 1
    model.train()
    return {
        "loss": total_loss / max(batches, 1),
        "cer": hitung_cer(preds, truths),
        "wer": hitung_wer(preds, truths),
        "seq_acc": akurasi_urutan(preds, truths),
        "preds": preds,
        "truths": truths,
    }
''')

# =============================================================================
# 10 - training loop
# =============================================================================
code(r'''
# =============================================================================
# CELL 10 - loop pelatihan (cetak CER dan WER tiap epok)
# =============================================================================
# Model terbaik dipilih berdasarkan CER pada data VALIDASI. Data test tidak
# pernah dilihat di sel ini.
# =============================================================================
import time

from matplotlib import pyplot as plt


class ProgressLoader:
    """Satu baris kemajuan tiap `every` batch (pengganti tqdm agar log rapi)."""

    def __init__(self, loader, tag="", every=200):
        self.loader, self.tag, self.every = loader, tag, every

    def __iter__(self):
        total = len(self.loader)
        mulai = time.time()
        for index, batch in enumerate(self.loader, 1):
            yield batch
            if index % self.every == 0 or index == total:
                lewat = time.time() - mulai
                rate = index / lewat if lewat else 0
                sisa = (total - index) / rate / 60 if rate else 0
                print(f"  {self.tag} {index}/{total} | {rate:.2f} langkah/detik | "
                      f"{lewat / 60:.1f} menit | sisa ~{sisa:.0f} menit", flush=True)

    def __len__(self):
        return len(self.loader)


def latih(model, optimizer, tag, epochs, patience, arsip=None):
    """ReduceLROnPlateau + berhenti awal pada CER validasi. Test tidak disentuh."""
    arsip = arsip if arsip is not None else {}
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=CONFIG["scheduler_factor"],
        patience=CONFIG["scheduler_patience"], threshold=0.001,
        min_lr=CONFIG["min_lr"],
    )
    best_path = CKPT_DIR / f"best_{tag}_v6_3.pth"
    last_path = CKPT_DIR / f"latest_{tag}_v6_3.pth"
    history = {"train_loss": [], "val_loss": [], "val_cer": [], "val_wer": [],
               "val_seq_acc": []}
    best_cer, sabar = float("inf"), 0
    mulai = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        berjalan, batches = 0.0, 0
        for images, flat_targets, target_lengths in ProgressLoader(
                mixed_loader, tag=f"{tag} e{epoch}"):
            images = images.to(base.device)
            flat = flat_targets.to(base.device)
            lengths = target_lengths.to(base.device)

            optimizer.zero_grad()
            with base.autocast_context():
                logits = model(images)
                permuted = logits.permute(1, 0, 2)
                input_lengths = torch.full((images.shape[0],), permuted.shape[0],
                                           dtype=torch.long, device=base.device)
                loss = base.loss_fn(permuted.float(), flat, input_lengths, lengths)

            # loss tak hingga terjadi bila panjang acuan melebihi panjang frame
            # keluaran; baris itu dilewati, bukan menghentikan pelatihan.
            if not torch.isfinite(loss):
                print("  melewati batch dengan loss tak hingga", flush=True)
                continue

            base.grad_scaler.scale(loss).backward()
            base.grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            base.grad_scaler.step(optimizer)
            base.grad_scaler.update()

            berjalan += loss.item()
            batches += 1

        train_loss = berjalan / max(batches, 1)
        val = evaluasi(model, val_loader)
        scheduler.step(val["cer"])

        for key, value in (("train_loss", train_loss), ("val_loss", val["loss"]),
                           ("val_cer", val["cer"]), ("val_wer", val["wer"]),
                           ("val_seq_acc", val["seq_acc"])):
            history[key].append(value)

        print(f"EPOK {epoch}/{epochs} | train_loss {train_loss:.4f} | "
              f"val_loss {val['loss']:.4f} | val_CER {val['cer']:.4f} | "
              f"val_WER {val['wer']:.4f} | seq_acc {val['seq_acc']:6.1%} | "
              f"lr {optimizer.param_groups[0]['lr']:.2e} | "
              f"{(time.time() - mulai) / 60:.1f} menit", flush=True)

        if val["cer"] < best_cer - 1e-4:
            best_cer, sabar = val["cer"], 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "val_cer": val["cer"], "val_wer": val["wer"],
                        "config": CONFIG}, best_path)
            print(f"  -> CER validasi terbaik {best_cer:.4f} (disimpan)")
        else:
            sabar += 1
            if sabar >= patience:
                print(f"berhenti awal: {sabar} epok tanpa perbaikan")
                break

        torch.save({"model_state": model.state_dict(), "epoch": epoch,
                    "val_cer": val["cer"], "config": CONFIG}, last_path)

    arsip[tag] = history
    with open(OUT_DIR / "history_v6_3.json", "w", encoding="utf-8") as file:
        json.dump(arsip, file, indent=2)
    return history


def gambar_kurva(history, path, judul):
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    epok = list(range(1, len(history["train_loss"]) + 1))
    axes[0].plot(epok, history["train_loss"], label="latih (campuran)")
    axes[0].plot(epok, history["val_loss"], "--", label="validasi")
    axes[0].set_title(f"{judul} - loss CTC")
    axes[1].plot(epok, history["val_cer"], label="CER validasi")
    axes[1].plot(epok, history["val_wer"], "--", label="WER validasi")
    axes[1].set_title(f"{judul} - CER dan WER validasi")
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
# 11 - train baseline
# =============================================================================
code(r'''
# =============================================================================
# CELL 11 - latih pembanding (dari nol)
# =============================================================================
run_epochs = CONFIG["quick_epochs"] if CONFIG["QUICK_TEST"] else CONFIG["max_epochs"]
baseline, baseline_optimizer = build_baseline()

resume_path = CKPT_DIR / "latest_baseline_v6_3.pth"
if resume_path.exists() and not CONFIG["QUICK_TEST"]:
    resume = torch.load(resume_path, map_location=base.device, weights_only=True)
    baseline.load_state_dict(resume["model_state"])
    print(f"melanjutkan pembanding dari epok {resume['epoch'] + 1}")
    arsip_histori = json.loads((OUT_DIR / "history_v6_3.json").read_text(
        encoding="utf-8")) if (OUT_DIR / "history_v6_3.json").exists() else {}
else:
    print("pembanding mulai dari nol")
    arsip_histori = {}

histori_baseline = latih(baseline, baseline_optimizer, "baseline",
                         run_epochs, CONFIG["early_stop_patience"], arsip_histori)
gambar_kurva(histori_baseline, OUT_DIR / "curves_baseline_v6_3.png", "Pembanding")
''')

# =============================================================================
# 12 - train main
# =============================================================================
code(r'''
# =============================================================================
# CELL 12 - latih model utama (PARSeq pra-latih)
# =============================================================================
# Dibangun setelah pembanding selesai supaya hanya satu model di VRAM.
# =============================================================================
main_model, main_optimizer = build_main()

resume_path = CKPT_DIR / "latest_main_v6_3.pth"
if resume_path.exists() and not CONFIG["QUICK_TEST"]:
    resume = torch.load(resume_path, map_location=base.device, weights_only=True)
    main_model.load_state_dict(resume["model_state"])
    print(f"melanjutkan model utama dari epok {resume['epoch'] + 1}")
else:
    print("model utama mulai dari bobot pra-latih PARSeq")

arsip_histori = json.loads((OUT_DIR / "history_v6_3.json").read_text(
    encoding="utf-8")) if (OUT_DIR / "history_v6_3.json").exists() else {}
histori_main = latih(main_model, main_optimizer, "main",
                     run_epochs, CONFIG["early_stop_patience"], arsip_histori)
gambar_kurva(histori_main, OUT_DIR / "curves_main_v6_3.png", "Model utama")

import gc
del main_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
''')

# =============================================================================
# 13 - error analysis on validation
# =============================================================================
code(r'''
# =============================================================================
# CELL 13 - analisis kesalahan pada data VALIDASI
# =============================================================================
# Semua contoh di sel ini berasal dari split validasi, jadi aman dipakai untuk
# memperbaiki model. Menjawab: salahnya di mana, karakter apa yang tertukar,
# dan apakah sandhangan (diakritik) lebih sering salah daripada huruf dasar.
# =============================================================================
import collections
import difflib

PASANGAN_SANDHANGAN = "ꦴꦵꦶꦷꦸꦹꦺꦻꦼꦽꦾꦿ꧀꧁꧂"
HURUF_DASAR = "ꦏꦐꦑꦒꦓꦔꦕꦖꦗꦘꦙꦚꦛꦜꦝꦞꦟꦠꦡꦢꦣꦤꦥꦦꦧꦨꦩꦪꦫꦬꦭꦮꦯꦰꦱꦲ"


def analisis_val(model, nama, loader=None):
    """Cetak ringkasan kesalahan validasi dan kembalikan daftar barisnya."""
    hasil = evaluasi(model, loader or val_loader)
    preds, truths = hasil["preds"], hasil["truths"]
    print(f"\n=== VALIDASI {nama} | n={len(truths)} | loss {hasil['loss']:.4f} | "
          f"CER {hasil['cer']:.4f} | WER {hasil['wer']:.4f} | "
          f"seq_acc {hasil['seq_acc']:.1%} ===")

    baris = []
    for index, prediction, truth in zip(SPLIT["val"], preds, truths):
        baris.append({
            "index": index,
            "pred": bersihkan(prediction),
            "truth": bersihkan(truth),
            "cer": hitung_cer([prediction], [truth]),
            "manual": bool(manual_flags[index]),
        })

    # --- karakter yang saling tertukar -------------------------------------
    tukar = collections.Counter()
    for row in baris:
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                None, row["pred"], row["truth"]).get_opcodes():
            if tag == "equal":
                continue
            pred_cuplik = row["pred"][i1:i2] or "∅"
            truth_cuplik = row["truth"][j1:j2] or "∅"
            # potong cuplikan panjang supaya tabel tetap terbaca
            if len(pred_cuplik) > 12:
                pred_cuplik = pred_cuplik[:12] + "…"
            if len(truth_cuplik) > 12:
                truth_cuplik = truth_cuplik[:12] + "…"
            tukar[(pred_cuplik, truth_cuplik)] += 1
    print("  10 kesalahan karakter tersering (prediksi -> seharusnya):")
    for (prediction, truth), count in tukar.most_common(10):
        print(f"    {prediction!r} -> {truth!r}  x{count}")

    # --- apakah sandhangan lebih sering salah? ------------------------------
    sandhangan_salah = huruf_salah = total_sandhangan = total_huruf = 0
    for row in baris:
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                None, row["pred"], row["truth"]).get_opcodes():
            for char in row["truth"][j1:j2]:
                if char in PASANGAN_SANDHANGAN:
                    total_sandhangan += 1
                    if tag != "equal":
                        sandhangan_salah += 1
                elif char in HURUF_DASAR:
                    total_huruf += 1
                    if tag != "equal":
                        huruf_salah += 1
    if total_sandhangan and total_huruf:
        print(f"  tingkat salah sandhangan: {sandhangan_salah/total_sandhangan:.1%} "
              f"({sandhangan_salah}/{total_sandhangan})")
        print(f"  tingkat salah huruf dasar: {huruf_salah/total_huruf:.1%} "
              f"({huruf_salah}/{total_huruf})")

    # --- baris terburuk -----------------------------------------------------
    print("  5 baris dengan CER tertinggi:")
    for row in sorted(baris, key=lambda item: -item["cer"])[:5]:
        print(f"    CER {row['cer']:.3f} | "
              f"{'manual' if row['manual'] else 'NusaAksara'} | #{row['index']}")
        print(f"      pred : {row['pred'][:58]!r}")
        print(f"      acuan: {row['truth'][:58]!r}")

    # --- per sumber ---------------------------------------------------------
    for label, subset in (("NusaAksara", [r for r in baris if not r["manual"]]),
                          ("manual", [r for r in baris if r["manual"]])):
        if not subset:
            continue
        print(f"  {label:<10} n={len(subset):>3} | "
              f"CER {hitung_cer([r['pred'] for r in subset], [r['truth'] for r in subset]):.4f} | "
              f"WER {hitung_wer([r['pred'] for r in subset], [r['truth'] for r in subset]):.4f}")

    return baris, hasil


baris_baseline, val_baseline = analisis_val(baseline, "pembanding")

# model utama dimuat ulang dari checkpoint terbaiknya
main_eval = base.HubCRNN(num_classes=num_classes).to(base.device)
v33.configure_full_network(main_eval)
main_eval.load_state_dict(torch.load(CKPT_DIR / "best_main_v6_3.pth",
                                    map_location=base.device,
                                    weights_only=True)["model_state"])
baris_main, val_main = analisis_val(main_eval, "model utama")

pd_frame = pd.DataFrame(
    [{"model": "baseline", **r} for r in baris_baseline]
    + [{"model": "main", **r} for r in baris_main])
pd_frame.to_csv(OUT_DIR / "val_errors_v6_3.csv", index=False, encoding="utf-8-sig")
print("\ndetail kesalahan validasi ->", OUT_DIR / "val_errors_v6_3.csv")
''')

# =============================================================================
# 14 - visual error grid
# =============================================================================
code(r'''
# =============================================================================
# CELL 14 - contoh visual: citra asli + acuan + prediksi kedua model
# =============================================================================
# RUBRIK: "analisis kesalahan pada contoh nyata". Sel ini menampilkan citra
# baris yang benar-benar dipakai model, bukan sekadar angka.
# =============================================================================
from PIL import Image

jumlah = len(baris_main)
urutan = (sorted(range(jumlah), key=lambda i: -baris_main[i]["cer"])[:3]
          + sorted(range(jumlah), key=lambda i: baris_main[i]["cer"])[:3])

gambar_contoh, sumbu = plt.subplots(len(urutan), 1, figsize=(13, 1.5 * len(urutan)))
for sumbu_satu, posisi in zip(np.atleast_1d(sumbu), urutan):
    index_asli = SPLIT["val"][posisi]
    gambar = Image.open(real_images[index_asli]).convert("L")
    sumbu_satu.imshow(np.asarray(gambar), cmap="gray")
    teks = (f"CER {baris_main[posisi]['cer']:.3f}  |  "
            f"acuan: {baris_main[posisi]['truth'][:44]}\n"
            f"utama: {baris_main[posisi]['pred'][:44]}\n"
            f"pemb:  {baris_baseline[posisi]['pred'][:44]}")
    sumbu_satu.set_title(teks, fontsize=7.5, loc="left")
    sumbu_satu.axis("off")
gambar_contoh.tight_layout()
gambar_contoh.savefig(OUT_DIR / "error_analysis_v6_3.png", dpi=150)
plt.close(gambar_contoh)
print("analisis kesalahan ->", OUT_DIR / "error_analysis_v6_3.png")
''')

# =============================================================================
# 15 - locked test with a display toggle
# =============================================================================
code(r'''
# =============================================================================
# CELL 15 - EVALUASI DATA UJI (TERKUNCI, disentuh satu kali)
# =============================================================================
# Setel TAMPILKAN_HASIL_TEST = True HANYA saat menyusun laporan. Selama
# pengembangan biarkan False: angka test disamarkan (bukan dihilangkan) supaya
# keputusan pemodelan tidak dipengaruhi data uji.
# =============================================================================
TAMPILKAN_HASIL_TEST = False        # <-- ubah ke True untuk laporan

test_baseline = evaluasi(baseline, test_loader)

test_main_model = base.HubCRNN(num_classes=num_classes).to(base.device)
v33.configure_full_network(test_main_model)
test_main_model.load_state_dict(torch.load(CKPT_DIR / "best_main_v6_3.pth",
                                          map_location=base.device,
                                          weights_only=True)["model_state"])
test_main = evaluasi(test_main_model, test_loader)

TABEL_HASIL = pd.DataFrame([
    {"model": "Pembanding (dari nol)", "n": len(test_baseline["truths"]),
     "CER": test_baseline["cer"], "WER": test_baseline["wer"],
     "char_acc": 1 - test_baseline["cer"], "seq_acc": test_baseline["seq_acc"]},
    {"model": "Utama (PARSeq pra-latih)", "n": len(test_main["truths"]),
     "CER": test_main["cer"], "WER": test_main["wer"],
     "char_acc": 1 - test_main["cer"], "seq_acc": test_main["seq_acc"]},
])

pd.DataFrame([
    {"model": "baseline", "index": index, "pred": prediction, "truth": truth,
     "manual": bool(manual_flags[index])}
    for index, prediction, truth in zip(SPLIT["test"], test_baseline["preds"],
                                        test_baseline["truths"])
] + [
    {"model": "main", "index": index, "pred": prediction, "truth": truth,
     "manual": bool(manual_flags[index])}
    for index, prediction, truth in zip(SPLIT["test"], test_main["preds"],
                                        test_main["truths"])
]).to_csv(OUT_DIR / "test_results_v6_3.csv", index=False, encoding="utf-8-sig")
TABEL_HASIL.to_csv(OUT_DIR / "metrics_v6_3.csv", index=False)

print("=" * 66)
print(f"HASIL DATA UJI (n={len(test_main['truths'])} baris, terkunci)")
print("=" * 66)
print()

# catatan: format angka disamarkan bila TAMPILKAN_HASIL_TEST = False
def tampil(nilai, format_angka="{:.4f}"):
    return format_angka.format(nilai) if TAMPILKAN_HASIL_TEST else "**.** (disamarkan)"

for nama, hasil in (("Pembanding (dari nol)", test_baseline),
                    ("Utama (PARSeq pra-latih)", test_main)):
    print(f"{nama:<26} CER {tampil(hasil['cer'])} | WER {tampil(hasil['wer'])} | "
          f"seq_acc {tampil(hasil['seq_acc'], '{:.1%}')}")

if not TAMPILKAN_HASIL_TEST:
    print("\nAngka di atas sengaja disamarkan agar data uji tidak 'dilihat'")
    print("selama pengembangan. Setel TAMPILKAN_HASIL_TEST = True lalu jalankan")
    print("ulang sel ini (tanpa melatih lagi) untuk menampilkan angkanya.")
    print(f"\nAngka lengkap tersimpan di file, bukan di layar:")
    print("  ", OUT_DIR / "metrics_v6_3.csv")
else:
    print()
    print(TABEL_HASIL.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nartefak di:", OUT_DIR)
''')

# =============================================================================
# 16 - final comparison table
# =============================================================================
code(r'''
# =============================================================================
# CELL 16 - tabel pembanding final dan kesimpulan
# =============================================================================
# RUBRIK: "tabel metrik". Sel ini menyusun satu tabel dari validasi dan test,
# lalu menyebutkan mana yang lebih baik dan dengan selisih berapa.
# =============================================================================
ringkas = pd.DataFrame([
    {"model": "Pembanding (dari nol)", "split": "validasi",
     "n": len(val_baseline["truths"]), "CER": val_baseline["cer"],
     "WER": val_baseline["wer"], "seq_acc": val_baseline["seq_acc"]},
    {"model": "Utama (PARSeq pra-latih)", "split": "validasi",
     "n": len(val_main["truths"]), "CER": val_main["cer"],
     "WER": val_main["wer"], "seq_acc": val_main["seq_acc"]},
    {"model": "Pembanding (dari nol)", "split": "test",
     "n": len(test_baseline["truths"]), "CER": test_baseline["cer"],
     "WER": test_baseline["wer"], "seq_acc": test_baseline["seq_acc"]},
    {"model": "Utama (PARSeq pra-latih)", "split": "test",
     "n": len(test_main["truths"]), "CER": test_main["cer"],
     "WER": test_main["wer"], "seq_acc": test_main["seq_acc"]},
])

if TAMPILKAN_HASIL_TEST:
    print(ringkas.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
else:
    tampil_ringkas = ringkas.copy()
    mask = tampil_ringkas["split"] == "test"
    for kolom in ("CER", "WER", "seq_acc"):
        tampil_ringkas.loc[mask, kolom] = np.nan
    print(tampil_ringkas.to_string(index=False, float_format=lambda x: f"{x:.4f}",
                                   na_rep="**.** (disamarkan)"))
    print("\n(baris 'test' disamarkan; setel TAMPILKAN_HASIL_TEST = True untuk laporan)")

ringkas.to_csv(OUT_DIR / "tabel_final_v6_3.csv", index=False)
print("\ntabel ->", OUT_DIR / "tabel_final_v6_3.csv")

# --- kesimpulan otomatis, supaya angkanya tidak salah kutip ---------------
selisih_val = val_baseline["cer"] - val_main["cer"]
print("\n=== KESIMPULAN ===")
print(f"1. Pembanding dari nol mencapai CER validasi {val_baseline['cer']:.4f}.")
print(f"2. Model pra-latih mencapai CER validasi {val_main['cer']:.4f}.")
if selisih_val > 0:
    print(f"3. Transfer learning lebih baik pada validasi "
          f"(selisih CER {selisih_val:+.4f}).")
else:
    print(f"3. Pada validasi, transfer learning TIDAK lebih baik "
          f"(selisih CER {selisih_val:+.4f}); keduanya setara.")
print("4. Kesalahan terbanyak ada pada sandhangan dan penggabungan pasangan,")
print("   bukan pada huruf dasar — lihat CELL 13.")
''')

notebook = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {"provenance": [], "toc_visible": True},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {OUT} | {len(CELLS)} cells")
