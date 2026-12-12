# =============================================================================
# CELL 2 - dependencies
# =============================================================================
# Kaggle and Colab both ship a usable torch. The CRNN backbone comes from
# torch.hub, whose hubconf imports pytorch_lightning, timm and nltk, so those
# three have to be present even though this notebook never calls them directly.
# Locally (env `deeplearning`) everything is already installed and this cell
# prints "all present".
# =============================================================================
import importlib
import subprocess
import sys

REQUIRED = {
    "torch": "torch",
    "torchvision": "torchvision",
    "timm": "timm",
    "pytorch_lightning": "pytorch-lightning",
    "nltk": "nltk",
    "Levenshtein": "Levenshtein",
    "albumentations": "albumentations",
    "cv2": "opencv-python-headless",
    "pandas": "pandas",
    "datasets": "datasets",   # imported by the engine for the NusaAksara fallback
}

missing = []
for module_name, pip_name in REQUIRED.items():
    try:
        importlib.import_module(module_name)
    except Exception:
        missing.append(pip_name)

if missing and os.environ.get("AKSARA_SKIP_INSTALL"):
    print("missing but AKSARA_SKIP_INSTALL is set, not installing:", missing)
elif missing:
    print("installing:", missing)
    # Never fatal: a failed install must not kill a run whose packages are in fact
    # importable (this happened once when pip crashed mid-install).
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing],
                       check=True)
    except Exception as error:
        print("pip failed, continuing anyway:", error)
else:
    print("all present")

import torch

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CONFIG["torch_seed"])
torch.manual_seed(CONFIG["torch_seed"])
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
print("torch", torch.__version__, "| device", torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"))

try:
    import datasets  # for the NusaAksara download fallback in CELL 4
    print("datasets present")
except Exception:
    print("datasets missing (only needed when the real-data cache is absent)")