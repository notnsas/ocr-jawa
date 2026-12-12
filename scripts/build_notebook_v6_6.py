"""Build notebooks/notebook_v6_6.ipynb (two-stage recipe).

Self-contained: every cell written by this script comes from the literal text in
`_v66_cells/` (a one-off extraction of the v6.4 notebook, kept in the repo) plus
the new cells in `_v66_new/`. Nothing is unpacked from an older notebook at build
time, and no weight from an earlier run is loaded: v6.6 trains from the pretrained
PARSeq weights (main) or from random init (baseline).

What changes against v6.4:
  * tahap 1 - pretrain on synthetic only, a fixed number of random rows per epoch;
  * tahap 2 - freeze the early CNN blocks, then train on a 50/50 mix where every
    real line is seen exactly once per epoch instead of being tiled ~103x;
  * the frozen split (data/splits/split_v6_4.json) is reused unchanged, so the
    held-out test lines are the same ones v6.4 reported on.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD_CELLS = HERE / "_v66_cells"
NEW_CELLS = HERE / "_v66_new"
OUTPUT = ROOT / "notebooks" / "notebook_v6_6.ipynb"

cells: list[dict] = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(text)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": _lines(text)})


def _lines(text: str) -> list[str]:
    text = text.strip("\n")
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def load(name: str) -> str:
    return (OLD_CELLS / name).read_text(encoding="utf-8")


def new(name: str) -> str:
    return (NEW_CELLS / name).read_text(encoding="utf-8")


def renumber(text: str, old: str, new_: str) -> str:
    """Fix the stale "CELL n -" header inherited from the previous layout."""
    return text.replace(f"# {old}", f"# {new_}", 1)


def to_v66(text: str) -> str:
    """Rename v6_4 -> v6_6 everywhere except the frozen split files."""
    text = text.replace("v6_4", "v6_6")
    return (text.replace("split_v6_6.json", "split_v6_4.json")
                .replace("test_indices_v6_6.json", "test_indices_v6_4.json"))


# --- CELL 0: title ---------------------------------------------------------
TITLE = """
# Pengenalan Aksara Jawa Tingkat Baris dengan CNN — `notebook_v6_6`

Notebook ini melatih pengenal aksara Jawa **dua tahap**: pra-latih pada data
sintetis, lalu adaptasi ke data nyata dengan sebagian CNN dibekukan.

| versi | resep | catatan |
|---|---|---|
| v6.4 | satu tahap, data nyata digandakan ~103x per epok | semua parameter terbuka sejak awal |
| **v6.6** | tahap 1 sintetis, tahap 2 campuran 50/50 + CNN awal dibekukan | data nyata dilihat sekali per epok |

## 1. Masalah yang diselesaikan

Data nyata yang berlabel hanya **1.297 baris** (1.260 transkrip unik), sedangkan
aksara Jawa punya 100+ kelas karakter termasuk pasangan dan sandhangan. Melatih
jaringan 8,4 juta parameter dari nol pada data sekecil itu akan menghafal, bukan
belajar. Karena itu:

- **tahap 1** memakai 150 ribu baris sintetis untuk membentuk detektor bentuk dasar;
- **tahap 2** memindahkan model ke domain nyata (tinta, kontras, latar, spasi)
  sambil menjaga bentuk dasar tetap utuh.

## 2. Rumusan masalah

1. Apakah bobot pra-latih PARSeq memberi CER lebih rendah daripada model dari nol
   pada **kapasitas yang sama**?
2. Apakah melatih ulang blok CNN awal pada 978 baris nyata merusak fitur bentuk
   dasar, dibandingkan membekukannya?
3. Kesalahan jenis apa yang tersisa, dan apakah sistematis?

## 3. Yang harus dijawab notebook ini (peta rubrik)

| butir rubrik | sel |
|---|---|
| deskripsi data dan EDA | CELL 4, CELL 8 |
| pembagian data terkunci (75/10/15) | CELL 5 |
| arsitektur dan jumlah parameter | CELL 9 |
| metrik CER dan WER | CELL 10 |
| tahap 1: pra-latih sintetis | CELL 11, CELL 12 |
| tahap 2: adaptasi data nyata | CELL 13, CELL 14 |
| analisis kesalahan pada data validasi | CELL 15 |
| contoh visual benar/salah | CELL 16 |
| evaluasi data uji (sekali, di akhir) | CELL 17 |
| tabel metrik dan kesimpulan | CELL 18 |

## 4. Kunci reproduksibilitas

- Seed tetap `2026`, `torch.use_deterministic_algorithms(True)`, cuDNN deterministik.
- Pembagian data **dibekukan** di `data/splits/split_v6_4.json` dan dipakai ulang
  apa adanya, sehingga baris uji v6.6 identik dengan v6.4 (tidak ada kebocoran,
  tidak ada baris uji yang berpindah ke latih).
- Tidak ada bobot dari run sebelumnya yang dimuat. Titik awal v6.6 hanya dua:
  bobot pra-latih PARSeq (model utama) dan inisialisasi acak (pembanding).
- Konfigurasi lengkap setiap run ditulis ke `run_config_v6_6.json`.
"""


# --- CELL 1: configuration -------------------------------------------------
CONFIG_CELL = to_v66(load("cell01_code.py"))

CONFIG_CELL = CONFIG_CELL.replace(
    ".replace", ".replace")  # no-op, keeps the diff readable

CONFIG_CELL = CONFIG_CELL.replace(
    '''    # --- run length ----------------------------------------------------------''',
    '''    # --- dua tahap (v6.6) ----------------------------------------------------
    # Tahap 1: pra-latih pada data sintetis saja. Tiap epok memakai potongan acak
    # `stage1_synth_per_epoch` baris, bukan 150 ribu sekaligus.
    # Tahap 2: blok CNN awal dibekukan, lalu dilatih pada campuran 50/50: semua
    # baris nyata SEKALI per epok + `stage2_synth_per_epoch` baris sintetis acak.
    # v6.4 menggandakan data nyata ~103x per epok (real_ratio_target 0.40); itulah
    # yang membuat encoder menghafal tekstur latar nyata.
    "stage1_epochs": 12,          # utama (bobot pra-latih, konvergen lebih cepat)
    "stage1_epochs_baseline": 18,  # pembanding dari nol butuh lebih banyak epok
    "stage1_synth_per_epoch": 24000,
    "stage1_patience": 4,
    "stage2_epochs": 40,
    "stage2_synth_per_epoch": 1000,
    "stage2_patience": 8,
    "freeze_bagian": 0.65,        # fraksi blok CNN awal yang dibekukan di tahap 2
    "stage1_lr": 3e-4,            # satu LR untuk semua parameter di tahap 1
    "stage2_cnn_lr": 1e-4,        # sisa CNN: LR lebih kecil, fitur sudah bagus
    "stage2_head_lr": 3e-4,       # BiLSTM + kepala linear
    # --- run length ----------------------------------------------------------''')

CONFIG_CELL = CONFIG_CELL.replace(
    '''OUT_DIR = NB_ROOT / "inferences" / "notebook_v6_6"''',
    '''OUT_DIR = NB_ROOT / "inferences" / "notebook_v6_6"''')

CONFIG_CELL += '''
# Konfigurasi run ini disimpan ke berkas supaya angka di laporan bisa ditelusuri
# kembali ke resep yang menghasilkannya (AGENTS.md).
(OUT_DIR / "run_config_v6_6.json").write_text(
    json.dumps({k: v for k, v in CONFIG.items() if not k.startswith("quick_")},
               indent=2),
    encoding="utf-8",
)
print("konfigurasi tersimpan:", OUT_DIR / "run_config_v6_6.json")
'''


# --- assemble --------------------------------------------------------------
md(TITLE)
code(CONFIG_CELL)                      # CELL 1
code(to_v66(load("cell02_code.py")))   # CELL 1b - HF download
code(to_v66(load("cell03_code.py")))   # CELL 2 - dependencies
code(to_v66(load("cell04_code.py")))   # CELL 3 - engine
code(to_v66(load("cell05_code.py")))   # CELL 4 - data
code(to_v66(load("cell06_code.py")))   # CELL 5 - vocab + frozen split
code(new("cell06_loaders.py"))         # CELL 6 - two-stage loaders
code(to_v66(load("cell08_code.py")))   # CELL 7 - EDA
code(to_v66(load("cell09_code.py")))   # CELL 8 - models
code(to_v66(load("cell10_code.py")))   # CELL 9 - metrics CER/WER/seq
code(new("cell10_trainloop.py"))       # CELL 10 - training loop
code(new("cell11_s1_main.py"))         # CELL 11 - stage 1 main
code(new("cell12_s1_baseline.py"))     # CELL 12 - stage 1 baseline
code(new("cell13_s2_main.py"))         # CELL 13 - stage 2 main
code(new("cell14_s2_baseline.py"))     # CELL 14 - stage 2 baseline
code(renumber(to_v66(load("cell14_code.py")), "CELL 13 -", "CELL 15 -"))  # err
code(renumber(to_v66(load("cell15_code.py")), "CELL 14 -", "CELL 16 -"))  # visual
code(renumber(to_v66(load("cell16_code.py")), "CELL 15 -", "CELL 17 -"))  # test
code(renumber(new("cell19_final.py"), "CELL 17 -", "CELL 18 -"))          # final

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
        "colab": {"provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1),
                  encoding="utf-8")
print(f"wrote {OUTPUT} | {len(cells)} cells")
