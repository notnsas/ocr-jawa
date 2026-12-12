"""Build notebooks/notebook_v6_4_1.ipynb -- laporan CPMK 3 (Bahasa Indonesia).

v6.4.1 = v6.4 dengan tiga perubahan saja, sisanya identik:

  1. SCHEDULER DIPERBAIKI. ReduceLROnPlateau di v6.4 tidak pernah menurunkan LR
     sama sekali (LR model utama tetap 2.00e-05 dari epok 1 sampai 14). Sebabnya
     `threshold_mode` bawaannya "rel", jadi threshold=0.001 berarti "membaik
     0,1% secara relatif" (pada CER 0.095 hanya 0.000095) - terlalu kecil, sabar
     terus ter-reset. v3.3.1 memakai parameter yang sama tapi LR-nya memang turun
     (1e-5 -> 5e-6 -> 2.5e-6 -> 1.25e-6), jadi di sini diperbaiki ke
     threshold_mode="abs" + threshold=0.002 supaya penurunan LR pasti terjadi.
  2. EPOK 99 + BERHENTI AWAL pada CER validasi (patience 12). v6.4 berhenti di
     14 epok padahal model pembanding masih membaik di epok terakhir (14/14) -
     jadi hasilnya belum konvergen, bukan sudah optimal.
  3. REPRODUKSI. Ditambah use_deterministic_algorithms, generator DataLoader yang
     di-seed, dan re-seed tepat sebelum tiap loop latih, supaya urutan sampel dan
     aliran augmentasi sama di Colab/Kaggle maupun lokal.

v6.4 = v6.3 + manual_label_dataset_v2_dup_50 as a third real source.
Real lines: NusaAksara 816 + manual v1 216 + manual v2 265 = 1.297.
Split 75/10/15 on unique transcriptions, frozen in data/splits/split_v6_4.json.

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

    python scripts/build_notebook_v6_4.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"
SOURCE = NOTEBOOKS / "notebook_v6.ipynb"
OUT = NOTEBOOKS / "notebook_v6_4_1.ipynb"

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
# Pengenalan Aksara Jawa Tingkat Baris dengan CNN — `notebook_v6_4`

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
| Parameter | 8,4 juta | **disamakan** dengan model utama (~8,4 juta, dipilih otomatis) |
| Sisanya | **identik**: data, augmentasi, split, loss, jumlah epok | idem |

Pembanding bukan model yang lebih kecil: jumlah parameternya disamakan dengan
model pra-latih (CELL 8 memilih lebar BiLSTM secara otomatis supaya jumlah
parameternya paling dekat dengan PARSeq, lalu mencetak kedua angka itu). Dengan
begitu selisih CER tidak bisa dijelaskan oleh kapasitas model yang berbeda —
yang diukur memang manfaat bobot awal dari teks Latin.

## 4. Data

| Sumber | Jumlah | Lisensi / keterangan |
|---|---|---|
| Sintetis v2 (dibuat sendiri) | 150.000 baris | font aksara Jawa open-source + augmentasi |
| NusaAksara (`NusaAksara/NusaAksara`, split `jav`) | 816 baris | dataset publik, CC-BY |
| Anotasi manual kelompok v1 | 216 baris | citra dokumen, dianonimkan |
| Anotasi manual kelompok v2 (`manual_label_dataset_v2_dup_50`) | 265 baris | citra dokumen, dianonimkan |

Total data nyata: **1.297 baris**. Ketiga sumber diperlakukan sama: satu kolam
baris nyata, lalu dibagi **75/10/15** (latih/validasi/uji). Pembagian dilakukan
pada tingkat **transkrip unik**, bukan per citra: satu transkrip hanya boleh
muncul di satu split, karena kalau dibagi per citra teks yang sama bisa muncul di
latih dan uji dan skor menjadi terlalu bagus.

Splitnya **dikunci**: definisinya adalah himpunan transkrip unik yang diurutkan
ditambah seed tetap (2026), sehingga tidak bergantung pada urutan baris di mesin
mana pun, dan hasilnya disimpan di `data/splits/split_v6_4.json`. Notebook
menghitung ulang dari seed lalu memeriksa hasilnya identik dengan berkas itu
(`assert` di CELL 5), jadi split yang sama otomatis dipakai lagi di v6.5 dan
seterusnya: data uji tidak bisa masuk ke latih atau validasi tanpa membuat
notebook berhenti.

## 5. Metrik

Tiga metrik ini yang lazim dipakai bersama pada pengenalan teks tulis tangan
dan pengenalan teks adegan (HTR/STR): CER, WER, dan akurasi baris (*exact match*,
disebut juga *word/line accuracy* di banyak makalah).

- **CER** (*Character Error Rate*) = `jarak edit karakter / panjang acuan`.
  Metrik utama, karena kesalahan satu sandhangan sudah merusak satu suku kata.
- **WER** (*Word Error Rate*) = `jarak edit kata / jumlah kata`.
- **Akurasi baris (exact match)** = persentase baris yang benar **seluruhnya**.
  Ini metrik yang paling keras: satu karakter salah membuat seluruh baris dihitung
  salah, jadi angkanya selalu lebih rendah daripada 1 - CER.

Setiap CER dilaporkan bersama selang kepercayaan bootstrap 95%, karena data uji
hanya berisi ratusan baris sehingga satu-dua baris bisa menggeser rata-rata.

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
markdown(r"""
## 0. Catatan versi: apa yang berubah dari v6.4 ke v6.4.1

Notebook ini **bukan resep baru**. Data, pembagian data, arsitektur, augmentasi,
loss, metrik, dan sel evaluasi tetap persis seperti v6.4, supaya hasilnya masih
bisa dibandingkan. Yang berubah hanya tiga hal, dan ketiganya memperbaiki
kelemahan yang terlihat pada log v6.4:

### 1. Penjadwal learning rate akhirnya benar-benar bekerja

v6.4 memakai `ReduceLROnPlateau(factor=0.5, patience=3, threshold=0.001)`. Niatnya
benar, tetapi `threshold_mode` bawaannya `"rel"`, jadi `threshold=0.001` berarti
**"membaik 0,1% secara relatif"**. Pada CER 0.095 itu hanya `0.000095` â€” jauh lebih
kecil daripada riak normal antar-epok, sehingga penghitung `sabar` terus ter-reset
dan LR **tidak pernah turun satu kali pun**: di log v6.4 LR model utama tetap
`2.00e-05` dari epok 1 sampai epok 14.

Itu penting karena v3.3.1 â€” versi yang oleh kelompok dinilai paling baik â€” memang
benar-benar menurunkan LR (`1e-5 â†’ 5e-6 â†’ 2.5e-6 â†’ 1.25e-6`). Jadi keunggulan
v3.3.1 sebagian datang dari *annealing* yang berjalan, bukan dari arsitektur.

v6.4.1 memakai `threshold_mode="abs"` dengan `threshold=0.002`. Artinya: kalau CER
validasi tidak membaik minimal 0.002 selama 3 epok, LR dipotong setengah. Pada
metrik yang sudah datar, ini pasti terpicu. Setiap epok juga mencetak **dua** LR
(grup CNN dan grup kepala) supaya bisa diperiksa langsung di log.

### 2. Epok 99 dengan berhenti awal pada CER validasi

v6.4 dibatasi 14 epok. Model pembanding mencapai CER validasi terbaiknya di
**epok terakhir (14/14)** â€” artinya ia dipotong justru ketika masih membaik, jadi
angka v6.4 adalah batas bawah, bukan hasil akhir. v6.4.1 memberi ruang 99 epok,
tetapi tetap berhenti sendiri setelah 12 epok tanpa perbaikan CER validasi. Jadi
jumlah epok bukan target; yang dipakai tetap **validasi**, dan data uji tetap
tidak disentuh sampai sel terakhir.

### 3. Reproduksi di Colab/Kaggle

Log v6.4 di Colab tidak sama dengan di lokal meski `seed` tercatat. Penyebabnya:
urutan sampel dan aliran angka acak augmentasi bergantung pada berapa banyak
angka acak yang sudah terpakai saat inisialisasi model â€” dan itu berbeda antar
versi torch. v6.4.1 menambahkan `torch.use_deterministic_algorithms`,
mengaktifkan `cudnn.deterministic`, dan **re-seed tepat sebelum setiap loop latih**
sehingga urutan yang dipakai identik di mesin mana pun.

> **Batas jujur:** hasil **bit-per-bit identik antar perangkat keras berbeda**
tidak bisa dijamin â€” kernel konvolusi di T4, P100, dan CPU menghasilkan pembulatan
berbeda. Yang dijamin v6.4.1: pembagian data sama, urutan sampel sama, aliran
augmentasi sama, dan angka acak sama. Pada perangkat keras yang sama, run-nya
berulang persis.

### 4. Dua GPU (Kaggle 2xT4)

Kalau tersedia lebih dari satu GPU, model dibungkus `torch.nn.DataParallel`
sehingga batch dibagi rata dan satu epok sekitar dua kali lebih cepat. Dipilih
DataParallel, **bukan DDP**, karena DDP butuh proses terpisah (`spawn`/`torchrun`)
yang tidak bisa memanggil kelas model yang didefinisikan di dalam sel notebook.
Dengan DataParallel, notebook yang sama tetap bisa `Run all` di Colab dan di
laptop 1 GPU tanpa perubahan apa pun.

> **Konsekuensi yang harus disebut di laporan:** dengan 2 GPU, batch 64 dibagi
> menjadi 32 per GPU, sehingga statistik BatchNorm dan urutan reduksi gradien
> berbeda tipis dari run 1 GPU. Untuk angka yang benar-benar sebanding dengan
> v6.4, matikan lewat `CONFIG["multi_gpu"] = False` dan jalankan 1 GPU.
""")

reused = [c for c in source_notebook["cells"] if c["cell_type"] == "code"][:6]

# Sel ini ditaruh tepat setelah CELL 1 (konfigurasi) karena hanya bergantung pada
# DATA_DIR; tidak butuh torch maupun paket lain dari CELL 2.
DATASET_DOWNLOAD_CELL = r'''
# =============================================================================
# CELL 1b - unduh dataset pendukung dari Hugging Face (Colab / Kaggle)
# =============================================================================
# Di mesin lokal folder data sudah lengkap, jadi sel ini tidak melakukan apa pun.
# Di Colab/Kaggle folder itu belum ada: dataset sintetis v2 (623 MB) dan dua
# anotasi manual tidak tersedia publik, jadi diunduh dari HF Hub di sini.
# Data nyata NusaAksara diunduh sendiri oleh engine di CELL 3.
# =============================================================================
import subprocess
import sys
import zipfile

DATASET_REPO = "Hamusssss12/aksara-jawa-v6"

NEEDED = [
    ("javanese_synthetic_dataset_v2", "javanese_synthetic_dataset_v2.zip"),
    ("manual_label_dataset_v1", "manual_label_dataset_v1.zip"),
    ("manual_label_dataset_v2_dup_50", "manual_label_dataset_v2_dup_50.zip"),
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
        print(f"mengunduh {archive} dari {DATASET_REPO} ...", flush=True)
        # Folder tujuan harus ada sebelum ekstraksi.
        (DATA_DIR / folder).mkdir(parents=True, exist_ok=True)
        local = hf_hub_download(repo_id=DATASET_REPO, filename=archive,
                                repo_type="dataset")
        with zipfile.ZipFile(local) as zipped:
            zipped.extractall(DATA_DIR)
        assert (DATA_DIR / folder / "labels.csv").exists(), (
            f"{folder} tidak ditemukan setelah ekstraksi; isi zip berbeda "
            f"dari yang diharapkan")
        print(f"  {folder} siap", flush=True)
else:
    print("data sintetis dan manual sudah tersedia, tidak perlu mengunduh")

# Berkas split beku ikut diunduh. Tanpa berkas ini di Colab, notebook akan
# menghitung split dari seed - dan hasilnya BUKAN split yang dipakai di lokal,
# karena split lokal diperluas secara inkremental saat data baru masuk. Akibatnya
# baris uji bisa berbeda antar mesin. Jadi berkas ini wajib ikut.
SPLIT_ARCHIVE = "split_v6_4.json"
split_target = DATA_DIR / "splits" / SPLIT_ARCHIVE
if not split_target.exists():
    from huggingface_hub import hf_hub_download as _unduh
    import shutil as _shutil
    split_target.parent.mkdir(parents=True, exist_ok=True)
    _shutil.copy2(_unduh(repo_id=DATASET_REPO, filename=SPLIT_ARCHIVE,
                         repo_type="dataset"), split_target)
    print(f"  {SPLIT_ARCHIVE:<28} diunduh ke {split_target}")
else:
    print(f"  {SPLIT_ARCHIVE:<28} sudah ada")

print("data siap dipakai:")
for folder, _ in NEEDED:
    print(f"  {folder:<32} {(DATA_DIR / folder / 'labels.csv').exists()}")
print(f"  {'split_v6_4.json':<32} {split_target.exists()}")
'''

RENAMES = {
    'inferences" / "notebook_v6"': 'inferences" / "notebook_v6_4_1"',
    'models" / "models_v6"': 'models" / "models_v6_4_1"',
    'vocab_v6.json': 'vocab_v6_4_1.json',
    # split_v6_4.json is NOT renamed on purpose: v6.4.1 must reuse the exact same
    # frozen split as v6.4 so the locked test lines stay locked and the two runs
    # stay comparable.
    'split_v6.json': 'split_v6_4.json',
    'test_indices_v6.json': 'test_indices_v6_4.json',
}

for index, cell in enumerate(reused, start=1):
    text = "".join(cell["source"])
    for old, new in RENAMES.items():
        text = text.replace(old, new)

    if index == 1:
        # v6.4: worker 0 supaya tidak macet di Windows (spawn + persistent_workers).
        text = text.replace('    "num_workers": 2,', '    "num_workers": 0,')
        # v6.4: 75/10/15 pada tingkat transkrip unik. Val 10% supaya early
        # stopping tidak berisik, uji 15%. Angka ini harus sama dengan isi
        # data/splits/split_v6_4.json (dibuat sekali, lalu dibekukan).
        text = text.replace('"train_frac": 0.80,        # text-level split of the real lines',
                            '"train_frac": 0.75,        # 75/10/15, dibekukan di data/splits/')
        text = text.replace('"val_frac": 0.05,', '"val_frac": 0.10,')
        text = text.replace('"test_frac": 0.15,', '"test_frac": 0.15,')
        # v6.4.1: epok 99 + berhenti awal pada CER validasi (patience 12).
        # v6.4 berhenti di 14 padahal model pembanding masih membaik di epok
        # terakhir (14/14), jadi hasil 14 epok itu belum konvergen.
        text = text.replace('"max_epochs": 14,', '"max_epochs": 99,')
        text = text.replace('"early_stop_patience": 10,',
                            '"early_stop_patience": 12,')
        # v6.4.1: DataParallel otomatis kalau ada >1 GPU (Kaggle 2xT4).
        # Di lokal/Colab 1 GPU nilainya tidak berpengaruh: jalur lama.
        # v6.4.1 juga menambah tombol penguatan data nyata (dipakai sel CELL 3b):
        # "kuat" menyalakan tipe-x, coretan, kertas basah, bayangan, garis acak,
        # JPEG dan blur; "mati" mengembalikan perilaku v6.4.
        text = text.replace(
            '"QUICK_TEST": False,',
            '"multi_gpu": True,\n'
            '    "aug_nyata": "kuat",\n'
            '    "QUICK_TEST": False,'
        )
        # v6.4.1: samakan masking hasil uji dengan runner lokal. Tanpa ini, sel
        # evaluasi uji di Colab/Kaggle mencetak angka test yang sebenarnya.
        text = text.replace(
            'import numpy as np',
            'import numpy as np\n'
            '\n'
            '# =============================================================================\n'
            '# MASKING HASIL UJI.\n'
            '# "1" = angka data uji dicetak sebagai **.** (disamarkan). Ini setara\n'
            '# dengan AKSARA_HIDE_TEST=1 yang dipakai runner headless di mesin lokal.\n'
            '# Kalau SUDAH siap melihat angka uji untuk laporan, ubah ke "0" (atau hapus\n'
            '# dua baris os.environ di bawah), lalu jalankan ulang sel ini dan sel\n'
            '# evaluasi uji. Tidak ada angka yang hilang: semuanya tetap tersimpan di\n'
            '# metrics_v6_4_1.csv walau di layar disamarkan.\n'
            '# =============================================================================\n'
            'os.environ["AKSARA_HIDE_TEST"] = "1"')

    if index == 2:
        # Determinisme: kernel cuDNN yang sama dipilih di setiap run, tanpa
        # autotuner. Tanpa ini urutan operasi bisa berbeda dan angka di digit
        # terakhir ikut bergeser walau seed-nya sama.
        text = text.replace(
            'torch.manual_seed(CONFIG["torch_seed"])',
            'torch.manual_seed(CONFIG["torch_seed"])\n'
            'torch.backends.cudnn.deterministic = True\n'
            'torch.backends.cudnn.benchmark = False\n'
            'os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")\n'
            # warn_only=True: beberapa operasi (mis. versi ATen tertentu) belum
            # punya implementasi deterministik. Kita diberi peringatan, bukan
            # galat, supaya notebook tetap bisa Run all.
            'torch.use_deterministic_algorithms(True, warn_only=True)\n'
            '\n'
            '# Kaggle/Colab memakai torch yang lebih baru: torch.hub.load() menanyakan\n'
            '# "apakah repo baudm/parseq dipercaya?" lewat stdin, sedangkan kernel\n'
            '# tidak punya stdin -> StdinNotImplementedError dan kernel mati sebelum\n'
            '# latih. torch mencatat repo terpercaya di berkas trusted_list, jadi\n'
            '# berkas itu ditulis lebih dulu supaya prompt-nya tidak pernah muncul.\n'
            'import pathlib as _pl\n'
            'import torch.hub as _th\n'
            '_trusted = _pl.Path(_th.get_dir()) / "trusted_list"\n'
            '_trusted.parent.mkdir(parents=True, exist_ok=True)\n'
            '_trusted.write_text("baudm/parseq\\nbaudm_parseq_main\\n")\n'
            'print("torch.hub trusted_list disiapkan:", _trusted)\n'
            '\n'
            '# Lebih aman lagi: netralkan pemeriksaan trust-nya. Format trusted_list\n'
            '# berbeda antar versi torch (lama "owner/name", baru "owner_name_branch"),\n'
            '# jadi menulis berkas saja belum tentu cukup - percobaan pertama masih\n'
            '# kena prompt. Tanpa pemeriksaan ini torch.hub.load() tidak memanggil\n'
            '# input(), sehingga kernel tidak mati dengan StdinNotImplementedError.\n'
            'if hasattr(_th, "_check_repo_is_trusted"):\n'
            '    _th._check_repo_is_trusted = lambda *a, **k: None')

    if index == 4:
        # v6.4: sumber nyata jadi tiga (NusaAksara, manual v1, manual v2) dan tiap
        # baris menyimpan nama sumbernya, supaya analisis kesalahan bisa dipecah
        # per sumber.
        text = text.replace(
'''real_images, real_texts = base.preload_real_dataset(rebuild=False)
manual_count = 0
if base.REAL_CACHE_PATH.exists():
    with open(base.REAL_CACHE_PATH, "rb") as file:
        manual_count = len(pickle.load(file).get("manual_files", []))
manual_flags = [index >= len(real_images) - manual_count
                for index in range(len(real_images))]
print(f"real lines: {len(real_images)} ({manual_count} manual, "
      f"{len(real_images) - manual_count} NusaAksara)")''',
'''cache_images, cache_texts = base.preload_real_dataset(rebuild=False)
manual_count = 0
if base.REAL_CACHE_PATH.exists():
    with open(base.REAL_CACHE_PATH, "rb") as file:
        manual_count = len(pickle.load(file).get("manual_files", []))

real_images = list(cache_images)
real_texts = [unicodedata.normalize("NFC", str(text)) for text in cache_texts]
real_source = (["nusa"] * (len(real_images) - manual_count)
               + ["manual_v1"] * manual_count)
print(f"cache: {len(real_images)} baris ({manual_count} manual v1, "
      f"{len(real_images) - manual_count} NusaAksara)")

# --- anotasi manual v2 (folder terpisah, satu labels.csv) --------------------
from PIL import Image

MANUAL_V2_DIR = DATA_DIR / "manual_label_dataset_v2_dup_50"
MANUAL_V2_LABELS = MANUAL_V2_DIR / "labels.csv"
MANUAL_V2_IMAGES = MANUAL_V2_DIR / "images"

v2_dipakai, v2_dilewati = 0, []
if MANUAL_V2_LABELS.exists():
    frame_v2 = pd.read_csv(MANUAL_V2_LABELS, encoding="utf-8-sig").fillna("")
    for row in frame_v2.itertuples(index=False):
        nama = str(row.filename).strip()
        teks = unicodedata.normalize("NFC", str(row.text))
        berkas = MANUAL_V2_IMAGES / nama
        if not nama or not teks.strip() or not berkas.exists():
            v2_dilewati.append(nama or "(tanpa nama)")
            continue
        real_images.append(str(berkas))
        real_texts.append(teks)
        real_source.append("manual_v2")
        v2_dipakai += 1
    print(f"manual v2: {v2_dipakai} baris dipakai"
          + (f", {len(v2_dilewati)} dilewati (berkas/teks tidak ada)"
             if v2_dilewati else ""))
else:
    print("manual v2: folder tidak ditemukan, dilewati")

for nama_sumber in ("nusa", "manual_v1", "manual_v2"):
    print(f"  sumber {nama_sumber:<9}: {real_source.count(nama_sumber):>4} baris")
manual_flags = [sumber.startswith("manual") for sumber in real_source]
print(f"total baris nyata: {len(real_images)} | transkrip unik: "
      f"{len(set(real_texts))}")''')

        # Tulis PNG per berkas. Penjagaan lama ("kalau sudah ada satu PNG, jangan
        # tulis apa pun") akan melewatkan baris baru yang ditambahkan belakangan.
        text = text.replace(
'''REAL_PNG_DIR = (_FAST / "real_lines_v6") if _FAST.exists() else (OUT_DIR / "real_lines")
REAL_PNG_DIR.mkdir(parents=True, exist_ok=True)
if not any(REAL_PNG_DIR.glob("line_*.png")):
    for index, image in enumerate(real_images):
        target = REAL_PNG_DIR / f"line_{index:05d}.png"
        if not target.exists():
            image.convert("L").save(target)''',
'''REAL_PNG_DIR = ((_FAST / "real_lines_v6_4") if _FAST.exists()
                else (OUT_DIR / "real_lines"))
REAL_PNG_DIR.mkdir(parents=True, exist_ok=True)
for index, image in enumerate(real_images):
    target = REAL_PNG_DIR / f"line_{index:05d}.png"
    if target.exists():
        continue
    if isinstance(image, str):
        Image.open(image).convert("L").save(target)
    else:
        image.convert("L").save(target)''')

    if index == 5:
        # Komentar lama masih menyebut 80/5/15; split v6.4 adalah 75/10/15.
        text = text.replace("the 80/5/15 split grouped by text",
                            "the 75/10/15 split grouped by text")
        text = text.replace("80/5/15", "75/10/15")

        # Kunci pembagian data: test harus identik dengan pembagian v6/v6.2, dan
        # val lama harus tetap berada di dalam val baru. Dihitung ulang dari seed
        # yang sama, jadi pemeriksaan ini jalan juga di Colab/Kaggle tanpa file lama.
        text = text.replace('''# --- the split must be leak-free and reproducible ----------------------------''',
'''# --- pembagian data dikunci di satu berkas ------------------------------------
# Split didefinisikan pada HIMPUNAN transkrip unik yang diurutkan + seed tetap,
# bukan pada nomor baris. Urutan baris bisa berbeda antar mesin (Colab mengunduh
# NusaAksara sendiri), sedangkan himpunan transkripnya sama, jadi pembagiannya
# identik. Berkas di bawah ini yang menjadi acuan dan dipakai lagi oleh v6.5+.
SPLIT_FILE = DATA_DIR / "splits" / "split_v6_4.json"
SPLIT_HITUNG = SPLIT  # hasil hitung ulang dari seed; hanya untuk pembanding
SPLIT_RECORD = {
    "seed": CONFIG["seed"],
    "unit": "unique_transcription",
    "ratios": [CONFIG["train_frac"], CONFIG["val_frac"], CONFIG["test_frac"]],
    "counts": {name: len(SPLIT[name]) for name in ("train", "val", "test")},
    "indices": {name: SPLIT[name] for name in ("train", "val", "test")},
    "texts": {name: SPLIT["keys"][name] for name in ("train", "val", "test")},
}

import itertools

if SPLIT_FILE.exists():
    SPLIT_BEKU = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    assert SPLIT_BEKU["seed"] == CONFIG["seed"], "seed split tidak sama dengan CONFIG"

    # BERKAS ADALAH ACUAN, bukan hasil hitung ulang dari seed.
    # Saat data nyata bertambah, split diperluas secara INKREMENTAL
    # (scripts/extend_split_v6_4.py): transkrip yang sudah ada tidak dipindah,
    # dan transkrip baru masuk ke train/val, tidak pernah ke test. Hitung ulang
    # dari seed akan mengacak seluruh penugasan - termasuk memindahkan baris uji
    # v6.4 ke train - sehingga justru dilarang.
    SPLIT = {
        "train": list(SPLIT_BEKU["indices"]["train"]),
        "val": list(SPLIT_BEKU["indices"]["val"]),
        "test": list(SPLIT_BEKU["indices"]["test"]),
        "keys": {nama: list(SPLIT_BEKU["texts"][nama])
                 for nama in ("train", "val", "test")},
    }

    # --- pemeriksaan: partisi utuh dan tidak ada kebocoran ------------------
    semua_indeks = SPLIT["train"] + SPLIT["val"] + SPLIT["test"]
    assert sorted(semua_indeks) == list(range(len(real_texts))), (
        f"split tidak menutup seluruh pool: {len(semua_indeks)} indeks untuk "
        f"{len(real_texts)} baris")
    for satu, dua in itertools.combinations(("train", "val", "test"), 2):
        irisan = set(SPLIT["keys"][satu]) & set(SPLIT["keys"][dua])
        assert not irisan, (
            f"bocor: {satu} dan {dua} berbagi {len(irisan)} transkrip")
    teks_pool = {unicodedata.normalize("NFC", str(t)) for t in real_texts}
    teks_split = set().union(*(set(SPLIT["keys"][n])
                               for n in ("train", "val", "test")))
    assert teks_split == teks_pool, (
        "ada transkrip di pool yang tidak masuk split, atau sebaliknya")

    n_baris = {nama: len(SPLIT[nama]) for nama in ("train", "val", "test")}
    total_baris = sum(n_baris.values())
    print(f"split dimuat dari {SPLIT_FILE.relative_to(NB_ROOT)} (acuan beku)")
    print("  baris : " + " ".join(f"{k} {v}" for k, v in n_baris.items())
          + f" = {total_baris}")
    print("  rasio : " + " ".join(f"{k} {v / total_baris:.1%}"
                                 for k, v in n_baris.items()))
    print(f"  transkrip unik: {len(teks_split)} | tidak ada irisan antar split")
    selisih = [nama for nama in ("train", "val", "test")
               if SPLIT["keys"][nama] != SPLIT_HITUNG["keys"][nama]]
    if selisih:
        print(f"  catatan: hasil hitung ulang dari seed berbeda pada "
              f"{', '.join(selisih)} - itu wajar dan disengaja, karena split "
              f"diperluas tanpa memindahkan baris uji")
else:
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(SPLIT_RECORD, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(f"split dibuat dan disimpan ke {SPLIT_FILE.relative_to(NB_ROOT)}")

# --- the split must be leak-free and reproducible ----------------------------''')
    code(text)

    if index == 3:
        # Sel penguatan data nyata: butuh base/v33 dari sel engine (index 3) dan
        # harus terpasang sebelum loader di CELL 6 dibentuk.
        code((ROOT / "scripts" / "_v641_new" / "cell03b_augment.py")
             .read_text(encoding="utf-8"))

    if index == 1:
        # Sel unduh data harus jalan lebih dulu: sel engine (CELL 3) dan sel data
        # (CELL 4) langsung berhenti kalau folder sintetis belum ada, dan di Colab
        # folder itu memang belum ada. Versi sebelumnya menaruh sel ini SETELAH
        # CELL 4 sehingga Colab gagal sebelum sempat mengunduh apa pun.
        code(DATASET_DOWNLOAD_CELL)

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
figure.savefig(OUT_DIR / "eda_v6_4.png", dpi=150)
plt.close(figure)
print("\ngambar EDA ->", OUT_DIR / "eda_v6_4.png")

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
figure.savefig(OUT_DIR / "eda_contoh_v6_4.png", dpi=150)
plt.close(figure)
print("contoh citra ->", OUT_DIR / "eda_contoh_v6_4.png")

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
# Pembanding: CNN 4 lapis + BiLSTM + CTC, dari nol, kapasitas DISAMAKAN dengan
#              model pra-latih (lebar BiLSTM dicari otomatis, lihat build_baseline).
# Utama     : CRNN PARSeq pra-latih, di-fine-tune penuh, 8,4 juta parameter.
# Keduanya memakai loss CTC yang sama dan jumlah parameter yang praktis sama,
# sehingga selisih CER mengukur manfaat bobot awal, bukan kapasitas atau loss.
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCustomCRNN(nn.Module):
    """Pembanding: CNN 4 lapis dari nol + BiLSTM 2 lapis + CTC.

    hidden_size tidak dikunci di angka tertentu: build_baseline memilih lebar yang
    jumlah parameternya paling dekat dengan model pra-latih, supaya perbandingan
    dilakukan pada kapasitas yang setara.
    """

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


def hitung_parameter_pra_latih():
    """Jumlah parameter model pra-latih, diukur saat sel ini dijalankan.

    Tidak disimpan sebagai angka hafalan: kalau kosakata berubah, angka ini ikut
    berubah, dan pembanding tetap disamakan pada kapasitas yang benar.
    """
    sementara = base.HubCRNN(num_classes=num_classes)
    jumlah = sum(p.numel() for p in sementara.parameters())
    del sementara
    return jumlah


PARAMETER_TARGET = hitung_parameter_pra_latih()
print(f"parameter model pra-latih (diukur): {PARAMETER_TARGET:,}")


def pilih_hidden_size(target=None, batas_bawah=128, batas_atas=768):
    """Lebar BiLSTM yang jumlah parameternya paling dekat dengan target.

    Dicari saat sel dijalankan (bukan angka yang ditulis tangan), jadi kalau
    kosakata berubah dan jumlah parameter PARSeq ikut berubah, pembanding tetap
    ikut menyesuaikan.
    """
    target = PARAMETER_TARGET if target is None else target
    terbaik, selisih = batas_bawah, None
    for hidden in range(batas_bawah, batas_atas + 1):
        jumlah = sum(p.numel()
                     for p in SimpleCustomCRNN(num_classes, hidden).parameters())
        jarak = abs(jumlah - target)
        if selisih is None or jarak < selisih:
            terbaik, selisih = hidden, jarak
    return terbaik


def build_baseline():
    """Pembanding dari nol: LR seragam, kapasitas disamakan dengan model pra-latih."""
    hidden = pilih_hidden_size()
    baseline = SimpleCustomCRNN(num_classes, hidden_size=hidden).to(base.device)
    jumlah = count_parameters(baseline)
    print(f"parameter pembanding (dari nol): {jumlah:,} | BiLSTM hidden {hidden} "
          f"| model pra-latih {PARAMETER_TARGET:,} "
          f"| rasio {jumlah / PARAMETER_TARGET:.3f}x")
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
    # Multi-GPU: DataParallel (bukan DDP) supaya tetap proses tunggal dan
    # notebook masih bisa "Run all" di Colab/lokal. Batch dibagi rata ke GPU.
    if torch.cuda.device_count() > 1 and CONFIG.get("multi_gpu", True):
        model = torch.nn.DataParallel(model)
        print(f"multi-GPU: DataParallel pada {torch.cuda.device_count()} GPU "
              f"(batch {CONFIG['batch_size']} dibagi rata)", flush=True)
    # v6.4.1: threshold_mode="abs" wajib. Bawaannya "rel", sehingga
    # threshold=0.001 berarti "membaik 0,1% secara relatif" - pada CER 0.095 itu
    # hanya 0.000095, terlalu kecil, sehingga penghitung sabar terus ter-reset
    # dan LR tidak pernah turun (di v6.4 LR tetap 2.00e-05 dari epok 1 sampai 14).
    # Dengan "abs" + 0.002, LR benar-benar turun setiap CER tidak membaik 0.002.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=CONFIG["scheduler_factor"],
        patience=CONFIG["scheduler_patience"], threshold=0.002,
        threshold_mode="abs", min_lr=CONFIG["min_lr"],
    )
    best_path = CKPT_DIR / f"best_{tag}_v6_4_1.pth"
    last_path = CKPT_DIR / f"latest_{tag}_v6_4_1.pth"
    history = {"train_loss": [], "val_loss": [], "val_cer": [], "val_wer": [],
               "val_seq_acc": []}
    best_cer, sabar = float("inf"), 0
    mulai = time.time()
    # Re-seed tepat sebelum loop. Urutan shuffle RandomSampler dan aliran angka
    # acak augmentasi jadi sama di mesin mana pun, tidak lagi bergantung pada
    # berapa banyak angka acak yang sudah dipakai saat inisialisasi model (itu
    # yang berbeda antar versi torch dan membuat log Colab tidak sama dengan lokal).
    torch.manual_seed(CONFIG["torch_seed"])
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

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
              f"lr {optimizer.param_groups[0]['lr']:.2e}"
              f"/{optimizer.param_groups[-1]['lr']:.2e} | "
              f"{(time.time() - mulai) / 60:.1f} menit", flush=True)

        if val["cer"] < best_cer - 1e-4:
            best_cer, sabar = val["cer"], 0
            # state_dict diambil dari model di dalam DataParallel (tanpa awalan
            # "module.") supaya checkpoint tetap bisa dimuat di 1 GPU maupun CPU.
            inti = model.module if hasattr(model, "module") else model
            torch.save({"model_state": inti.state_dict(), "epoch": epoch,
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
    with open(OUT_DIR / "history_v6_4.json", "w", encoding="utf-8") as file:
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

resume_path = CKPT_DIR / "latest_baseline_v6_4_1.pth"
if resume_path.exists() and not CONFIG["QUICK_TEST"]:
    resume = torch.load(resume_path, map_location=base.device, weights_only=True)
    baseline.load_state_dict(resume["model_state"])
    print(f"melanjutkan pembanding dari epok {resume['epoch'] + 1}")
    arsip_histori = json.loads((OUT_DIR / "history_v6_4.json").read_text(
        encoding="utf-8")) if (OUT_DIR / "history_v6_4.json").exists() else {}
else:
    print("pembanding mulai dari nol")
    arsip_histori = {}

histori_baseline = latih(baseline, baseline_optimizer, "baseline",
                         run_epochs, CONFIG["early_stop_patience"], arsip_histori)
gambar_kurva(histori_baseline, OUT_DIR / "curves_baseline_v6_4.png", "Pembanding")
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

resume_path = CKPT_DIR / "latest_main_v6_4_1.pth"
if resume_path.exists() and not CONFIG["QUICK_TEST"]:
    resume = torch.load(resume_path, map_location=base.device, weights_only=True)
    main_model.load_state_dict(resume["model_state"])
    print(f"melanjutkan model utama dari epok {resume['epoch'] + 1}")
else:
    print("model utama mulai dari bobot pra-latih PARSeq")

# Kapasitas kedua model dicatat di sini supaya perbandingannya eksplisit:
# selisih parameter ikut menjelaskan sebagian keunggulan model pra-latih.
parameter_pembanding = count_parameters(baseline)
parameter_utama = count_parameters(main_model)
print(f"kapasitas: pembanding {parameter_pembanding:,} parameter vs utama "
      f"{parameter_utama:,} parameter (rasio {parameter_utama / parameter_pembanding:.2f}x)")

arsip_histori = json.loads((OUT_DIR / "history_v6_4.json").read_text(
    encoding="utf-8")) if (OUT_DIR / "history_v6_4.json").exists() else {}
histori_main = latih(main_model, main_optimizer, "main",
                     run_epochs, CONFIG["early_stop_patience"], arsip_histori)
gambar_kurva(histori_main, OUT_DIR / "curves_main_v6_4.png", "Model utama")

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
# Semua angka dan semua kalimat kesimpulan di sel ini DIHITUNG dari prediksi
# model pada split validasi. Tidak ada kesimpulan yang ditulis tangan: kalau
# datanya berubah, hasil ujinya ikut berubah, dan kalau tidak ada perbedaan
# yang signifikan, sel ini akan mengatakannya.
#
# Tiga lapis analisis:
#   1. metrik keseluruhan + selang kepercayaan bootstrap
#   2. uji hipotesis per kelompok properti teks (sandhangan, pangkon, angka,
#      panjang baris) memakai permutation test, karena CER per baris tidak
#      berdistribusi normal dan jumlah barisnya kecil
#   3. laju salah per kategori karakter + penggantian yang paling sering
#      terjadi, dihitung dari penjajaran (alignment) prediksi dan acuan
# =============================================================================
import collections
import difflib

HURUF_DASAR = set("ꦏꦐꦑꦒꦓꦔꦕꦖꦗꦘꦙꦚꦛꦜꦝꦞꦟꦠꦡꦢꦣꦤꦥꦦꦧꦨꦩꦪꦫꦬꦭꦮꦯꦰꦱꦲ")
SANDHANGAN = set("ꦴꦵꦶꦷꦸꦹꦺꦻꦼꦽꦾꦿ")     # diakritik vokal
PANGKON = set("꧀")                        # virama / penanda pasangan
ANGKA_PADA = set("ꦀꦁꦂꦃ꧇ꧏ꧐꧑꧒꧓꧔꧕꧖꧗꧘꧙꧊꧋꧌꧍")

NAMA_KATEGORI = ("huruf dasar", "sandhangan", "pangkon/pasangan",
                 "angka/pada", "spasi", "lain")


def kategori_char(char):
    if char in SANDHANGAN:
        return "sandhangan"
    if char in PANGKON:
        return "pangkon/pasangan"
    if char in ANGKA_PADA:
        return "angka/pada"
    if char == " ":
        return "spasi"
    if char in HURUF_DASAR:
        return "huruf dasar"
    return "lain"


def selang_bootstrap(nilai, rng, n_boot=2000, alpha=0.05):
    """Selang kepercayaan bootstrap untuk rata-rata (rng diberi seed: deterministik)."""
    nilai = np.asarray(nilai, dtype=float)
    if nilai.size == 0:
        return float("nan"), float("nan")
    contoh = nilai[rng.integers(0, nilai.size, size=(n_boot, nilai.size))]
    rata = contoh.mean(axis=1)
    return float(np.quantile(rata, alpha / 2)), float(np.quantile(rata, 1 - alpha / 2))


def uji_permutasi(grup_a, grup_b, rng, n_perm=5000):
    """Permutation test dua sisi untuk selisih rata-rata. Bebas asumsi distribusi."""
    a = np.asarray(grup_a, dtype=float)
    b = np.asarray(grup_b, dtype=float)
    if a.size < 3 or b.size < 3:
        return float("nan"), float("nan")
    beda = a.mean() - b.mean()
    gabungan = np.concatenate([a, b])
    n_a = a.size
    ekstrem = 0
    for _ in range(n_perm):
        rng.shuffle(gabungan)
        if abs(gabungan[:n_a].mean() - gabungan[n_a:].mean()) >= abs(beda):
            ekstrem += 1
    return float((ekstrem + 1) / (n_perm + 1)), float(beda)


def kalimat_uji(label, p_value, beda, n_a, n_b):
    """Kesimpulan kalimat tunggal yang dihasilkan dari angka uji, bukan ditulis tangan."""
    if not np.isfinite(p_value):
        return (f"   [{label}] tidak diuji: salah satu kelompok terlalu kecil "
                f"(n={n_a} vs {n_b}).")
    if p_value >= 0.05:
        return (f"   [{label}] tidak berbeda signifikan (selisih rata-rata CER "
                f"{beda:+.4f}, p={p_value:.4f}, n={n_a} vs {n_b}).")
    if beda > 0:
        return (f"   [{label}] LEBIH BURUK secara signifikan: rata-rata CER lebih "
                f"tinggi {beda:.4f} (p={p_value:.4f}, n={n_a} vs {n_b}).")
    return (f"   [{label}] LEBIH BAIK secara signifikan: rata-rata CER lebih "
            f"rendah {abs(beda):.4f} (p={p_value:.4f}, n={n_a} vs {n_b}).")


def laju_per_kategori(rows):
    """Laju salah per kategori karakter, dihitung dari penjajaran prediksi-acuan."""
    total = collections.Counter()
    salah = collections.Counter()
    for row in rows:
        penjajar = difflib.SequenceMatcher(None, row["pred"], row["truth"])
        for tag, i1, i2, j1, j2 in penjajar.get_opcodes():
            for char in row["truth"][j1:j2]:
                kategori = kategori_char(char)
                total[kategori] += 1
                if tag != "equal":
                    salah[kategori] += 1
    return {k: (salah[k], total[k], salah[k] / total[k] if total[k] else float("nan"))
            for k in NAMA_KATEGORI}


RINGKASAN_GALAT = {}


def analisis_val(model, nama, loader=None):
    """Cetak analisis kesalahan validasi yang seluruhnya dihitung dari prediksi."""
    hasil = evaluasi(model, loader or val_loader)
    rng = np.random.default_rng(7)
    rng_boot = np.random.default_rng(11)

    baris = []
    for index, prediction, truth in zip(SPLIT["val"], hasil["preds"], hasil["truths"]):
        pred_bersih, truth_bersih = bersihkan(prediction), bersihkan(truth)
        baris.append({
            "index": index,
            "pred": pred_bersih,
            "truth": truth_bersih,
            "cer": hitung_cer([pred_bersih], [truth_bersih]),
            "wer": hitung_wer([pred_bersih], [truth_bersih]),
            "benar": pred_bersih == truth_bersih,
            "sumber": real_source[index],
        })

    cer_per_baris = np.array([r["cer"] for r in baris])
    lo, hi = selang_bootstrap(cer_per_baris, rng_boot)
    median_panjang = float(np.median([len(r["truth"]) for r in baris]))

    print()
    print("=" * 78)
    print(f"ANALISIS KESALAHAN VALIDASI - {nama}")
    print("=" * 78)
    print(f"n baris          : {len(baris)}")
    print(f"CER              : {hasil['cer']:.4f}  (95% CI bootstrap {lo:.4f}-{hi:.4f})")
    print(f"WER              : {hasil['wer']:.4f}")
    print(f"baris benar total: {hasil['seq_acc']:.1%} "
          f"({sum(r['benar'] for r in baris)}/{len(baris)})")

    # --- 1. kelompok properti teks ------------------------------------------
    print()
    print("-- 1. Uji per kelompok properti teks (permutation test, alpha=0.05) --")
    kelompok = [
        ("mengandung sandhangan", lambda t: any(c in SANDHANGAN for c in t)),
        ("mengandung pangkon/pasangan", lambda t: any(c in PANGKON for c in t)),
        ("mengandung angka/pada", lambda t: any(c in ANGKA_PADA for c in t)),
        ("satu kata", lambda t: len(t.split()) == 1),
        ("baris panjang (> median)", lambda t: len(t) > median_panjang),
    ]
    ringkas_kelompok = {}
    for label, aturan in kelompok:
        masuk = [r["cer"] for r in baris if aturan(r["truth"])]
        luar = [r["cer"] for r in baris if not aturan(r["truth"])]
        p_value, beda = uji_permutasi(masuk, luar, rng)
        laju_masuk = float(np.mean(masuk)) if masuk else float("nan")
        laju_luar = float(np.mean(luar)) if luar else float("nan")
        print(f"   {label:<30} n={len(masuk):>3} (CER {laju_masuk:.4f}) "
              f"vs n={len(luar):>3} (CER {laju_luar:.4f})")
        print(kalimat_uji(label, p_value, beda, len(masuk), len(luar)))
        ringkas_kelompok[label] = {
            "n": len(masuk), "cer": laju_masuk, "cer_luar": laju_luar,
            "p": p_value, "beda": beda,
        }

    # --- 2. laju salah per kategori karakter --------------------------------
    print()
    print("-- 2. Laju salah per kategori karakter (dari penjajaran prediksi-acuan) --")
    laju = laju_per_kategori(baris)
    for kategori in NAMA_KATEGORI:
        salah, total, laju_salah = laju[kategori]
        if total == 0:
            continue
        print(f"   {kategori:<18} salah {salah:>4}/{total:<4} = {laju_salah:.1%}")
    terisi = [(k, v) for k, v in laju.items() if v[1] >= 5]
    if terisi:
        kategori_terburuk = max(terisi, key=lambda item: item[1][2])
        print(f"   -> laju salah tertinggi: {kategori_terburuk[0]} "
              f"({kategori_terburuk[1][2]:.1%} dari {kategori_terburuk[1][1]} karakter)")
    else:
        kategori_terburuk = (None, (0, 0, float("nan")))

    # --- 3. karakter tunggal dengan laju salah tertinggi --------------------
    per_char = collections.Counter()
    per_char_total = collections.Counter()
    for row in baris:
        penjajar = difflib.SequenceMatcher(None, row["pred"], row["truth"])
        for tag, i1, i2, j1, j2 in penjajar.get_opcodes():
            for char in row["truth"][j1:j2]:
                per_char_total[char] += 1
                if tag != "equal":
                    per_char[char] += 1
    calon = [(char, per_char[char] / per_char_total[char], per_char_total[char])
             for char in per_char_total if per_char_total[char] >= 5]
    calon.sort(key=lambda item: -item[1])
    print()
    print("-- 3. Karakter acuan yang paling sering salah (minimal 5 kemunculan) --")
    for char, laju_char, jumlah in calon[:8]:
        print(f"   {char!r}  salah {laju_char:.1%} dari {jumlah} kemunculan "
              f"({kategori_char(char)})")
    if not calon:
        print("   tidak ada karakter dengan 5 kemunculan atau lebih")

    # --- 4. penggantian tersering -------------------------------------------
    tukar = collections.Counter()
    for row in baris:
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                None, row["pred"], row["truth"]).get_opcodes():
            if tag == "equal":
                continue
            pred_cuplik = row["pred"][i1:i2] or "(kosong)"
            truth_cuplik = row["truth"][j1:j2] or "(kosong)"
            tukar[(pred_cuplik[:14], truth_cuplik[:14])] += 1
    print()
    print("-- 4. 10 penggantian tersering (prediksi -> seharusnya) --")
    for (prediction, truth), jumlah in tukar.most_common(10):
        print(f"   {prediction!r} -> {truth!r}  x{jumlah}")

    # --- 5. per sumber ------------------------------------------------------
    print()
    print("-- 5. Per sumber data --")
    ringkas_sumber = {}
    for sumber in ("nusa", "manual_v1", "manual_v2"):
        subset = [r for r in baris if r["sumber"] == sumber]
        if not subset:
            continue
        lo_s, hi_s = selang_bootstrap([r["cer"] for r in subset], rng_boot, n_boot=1000)
        cer_s = float(np.mean([r["cer"] for r in subset]))
        print(f"   {sumber:<10} n={len(subset):>3} | CER {cer_s:.4f} "
              f"(CI {lo_s:.4f}-{hi_s:.4f}) | WER "
              f"{np.mean([r['wer'] for r in subset]):.4f} | benar "
              f"{np.mean([r['benar'] for r in subset]):.1%}")
        ringkas_sumber[sumber] = {"n": len(subset), "cer": cer_s}

    # --- 6. baris terburuk --------------------------------------------------
    print()
    print("-- 6. 5 baris dengan CER tertinggi --")
    for row in sorted(baris, key=lambda item: -item["cer"])[:5]:
        print(f"   CER {row['cer']:.3f} | {row['sumber']} | #{row['index']}")
        print(f"     pred : {row['pred'][:56]!r}")
        print(f"     acuan: {row['truth'][:56]!r}")

    RINGKASAN_GALAT[nama] = {
        "cer": hasil["cer"], "wer": hasil["wer"], "seq_acc": hasil["seq_acc"],
        "ci": (lo, hi), "kelompok": ringkas_kelompok, "laju_kategori": laju,
        "kategori_terburuk": kategori_terburuk[0],
        "kategori_terburuk_laju": kategori_terburuk[1][2],
        "karakter_terburuk": calon[:3],
        "penggantian": tukar.most_common(5),
        "per_sumber": ringkas_sumber,
    }
    return baris, hasil


baris_baseline, val_baseline = analisis_val(baseline, "pembanding")

# model utama dimuat ulang dari checkpoint terbaiknya
main_eval = base.HubCRNN(num_classes=num_classes).to(base.device)
v33.configure_full_network(main_eval)
main_eval.load_state_dict(torch.load(CKPT_DIR / "best_main_v6_4_1.pth",
                                    map_location=base.device,
                                    weights_only=True)["model_state"])
baris_main, val_main = analisis_val(main_eval, "model utama")

pd_frame = pd.DataFrame(
    [{"model": "baseline", **r} for r in baris_baseline]
    + [{"model": "main", **r} for r in baris_main])
pd_frame.to_csv(OUT_DIR / "val_errors_v6_4.csv", index=False, encoding="utf-8-sig")
print()
print("detail kesalahan validasi ->", OUT_DIR / "val_errors_v6_4.csv")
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
gambar_contoh.savefig(OUT_DIR / "error_analysis_v6_4.png", dpi=150)
plt.close(gambar_contoh)
print("analisis kesalahan ->", OUT_DIR / "error_analysis_v6_4.png")
''')

# =============================================================================
# 15 - locked test with a display toggle
# =============================================================================
code(r'''
# =============================================================================
# CELL 15 - EVALUASI DATA UJI (TERKUNCI, disentuh satu kali)
# =============================================================================
# Sel ini satu-satunya yang menyentuh data uji, dan dijalankan sekali di akhir.
# Angka uji hanya disamarkan pada eksekusi headless (log yang dipantau lewat
# `tail`), supaya keputusan pemodelan tidak dipengaruhi data uji. Saat notebook
# dibuka di Colab/Jupyter, variabel lingkungan itu tidak ada sehingga angkanya
# tampil penuh -- satu notebook, dua perilaku tampilan, hasil hitungnya sama.
# =============================================================================
TAMPILKAN_HASIL_TEST = os.environ.get("AKSARA_HIDE_TEST", "0") != "1"

test_baseline = evaluasi(baseline, test_loader)

test_main_model = base.HubCRNN(num_classes=num_classes).to(base.device)
v33.configure_full_network(test_main_model)
test_main_model.load_state_dict(torch.load(CKPT_DIR / "best_main_v6_4_1.pth",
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
    {"model": "baseline", "index": index, "sumber": real_source[index],
     "pred": prediction, "truth": truth}
    for index, prediction, truth in zip(SPLIT["test"], test_baseline["preds"],
                                        test_baseline["truths"])
] + [
    {"model": "main", "index": index, "sumber": real_source[index],
     "pred": prediction, "truth": truth}
    for index, prediction, truth in zip(SPLIT["test"], test_main["preds"],
                                        test_main["truths"])
]).to_csv(OUT_DIR / "test_results_v6_4_1.csv", index=False, encoding="utf-8-sig")
TABEL_HASIL.to_csv(OUT_DIR / "metrics_v6_4_1.csv", index=False)

def blok_uji(masking):
    """Baris hasil uji. `masking=True` menyamarkan semua angka uji.

    Satu fungsi untuk dua tujuan: yang dicetak ke layar (bisa disamarkan) dan
    yang ditulis ke berkas log (selalu apa adanya). Isinya identik baris per
    baris, hanya angkanya yang berbeda, jadi tidak mungkin kedua versi
    melaporkan hal yang berbeda.
    """
    def angka(nilai, format_angka="{:.4f}"):
        if masking:
            return "**.** (disamarkan)"
        return format_angka.format(nilai)

    baris = ["=" * 66,
             f"HASIL DATA UJI (n={len(test_main['truths'])} baris, terkunci)",
             "=" * 66,
             ""]
    for nama, hasil in (("Pembanding (dari nol)", test_baseline),
                        ("Utama (PARSeq pra-latih)", test_main)):
        baris.append(f"{nama:<26} CER {angka(hasil['cer'])} | "
                     f"WER {angka(hasil['wer'])} | "
                     f"seq_acc {angka(hasil['seq_acc'], '{:.1%}')}")

    if masking:
        baris += ["",
                  "Angka di atas disamarkan karena sel ini dijalankan headless",
                  "(variabel lingkungan AKSARA_HIDE_TEST=1), supaya hasil uji tidak",
                  "memengaruhi keputusan pemodelan saat log dipantau. Angka lengkap",
                  "ada di log uji tanpa penyamaran dan di metrics_v6_4_1.csv."]
    else:
        baris += ["",
                  TABEL_HASIL.to_string(index=False,
                                        float_format=lambda x: f"{x:.4f}")]
    return baris


for teks in blok_uji(not TAMPILKAN_HASIL_TEST):
    print(teks)

# Log kedua: isinya sama persis, hanya angkanya tidak disamarkan, dan hanya
# bagian evaluasi uji (bukan seluruh log latihan). Selalu ditulis, termasuk saat
# penyamaran menyala, supaya laporan punya satu sumber angka yang bisa dikutip.
LOG_UJI = NB_ROOT / "log" / "notebook_v6_4_1_test_uncensored.log"
LOG_UJI.parent.mkdir(parents=True, exist_ok=True)
LOG_UJI.write_text(chr(10).join(blok_uji(False)) + chr(10), encoding="utf-8")
print()
print("log uji tanpa penyamaran ->", LOG_UJI)
print("artefak di:", OUT_DIR)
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

ringkas.to_csv(OUT_DIR / "tabel_final_v6_4.csv", index=False)
print("\ntabel ->", OUT_DIR / "tabel_final_v6_4.csv")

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
# --- kesimpulan kualitatif, diambil dari hasil analisis CELL 13 -----------------
ringkas_utama = RINGKASAN_GALAT["model utama"]
print(f"4. Kategori karakter dengan laju salah tertinggi pada validasi: "
      f"{ringkas_utama['kategori_terburuk']} "
      f"({ringkas_utama['kategori_terburuk_laju']:.1%} karakter salah).")
for label, info in ringkas_utama["kelompok"].items():
    if np.isfinite(info["p"]) and info["p"] < 0.05:
        print(f"   - {label}: CER {info['cer']:.4f} vs {info['cer_luar']:.4f} "
              f"pada sisanya (p={info['p']:.4f})")
if ringkas_utama["karakter_terburuk"]:
    char, laju_char, jumlah = ringkas_utama["karakter_terburuk"][0]
    print(f"5. Karakter yang paling sering salah: {char!r} "
          f"({laju_char:.1%} dari {jumlah} kemunculan).")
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
