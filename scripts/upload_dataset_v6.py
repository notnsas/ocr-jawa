"""Publish the two local datasets to the HF Hub so notebook v6.2 runs on Colab.

The real Javanese lines already come from the public NusaAksara/NusaAksara
dataset, so only the two sets that exist solely on this machine need hosting:

  data/javanese_synthetic_dataset_v2.zip  (150,000 synthetic lines, 624 MB)
  data/manual_label_dataset_v1.zip        (216 hand-annotated lines, 10 MB)

Both are uploaded to one dataset repo. The notebook downloads them only when the
folders are absent, so the same code path stays local-first.

    python scripts/upload_dataset_v6.py
"""

import re
from pathlib import Path

from huggingface_hub import HfApi

REPO = "Hamusssss12/aksara-jawa-v6"
ROOT = Path(__file__).resolve().parent.parent

FILES = [
    (ROOT / "data" / "javanese_synthetic_dataset_v2.zip",
     "javanese_synthetic_dataset_v2.zip"),
    (ROOT / "data" / "manual_label_dataset_v1.zip",
     "manual_label_dataset_v1.zip"),
]


def main():
    token = re.search(r"HF_TOKEN\s*=\s*(\S+)",
                      (ROOT / ".env").read_text(encoding="utf-8")).group(1)
    token = token.strip().strip('"').strip("'")
    api = HfApi(token=token)

    api.create_repo(repo_id=REPO, repo_type="dataset", exist_ok=True)
    print("repo ready:", REPO)

    for path, name in FILES:
        if not path.exists():
            print("missing, skipped:", path)
            continue
        size_mb = path.stat().st_size / 1e6
        print(f"uploading {name} ({size_mb:.0f} MB) ...", flush=True)
        api.upload_file(path_or_fileobj=str(path), path_in_repo=name,
                        repo_id=REPO, repo_type="dataset")
        print("  done:", name, flush=True)

    print("dataset URL: https://huggingface.co/datasets/" + REPO)


if __name__ == "__main__":
    main()
