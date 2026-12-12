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

print("data siap dipakai:")
for folder, _ in NEEDED:
    print(f"  {folder:<32} {(DATA_DIR / folder / 'labels.csv').exists()}")