"""Execute notebooks/notebook_v6_4_1.ipynb cell by cell, teeing output to a log.

The notebook can also be opened in Jupyter/Kaggle/Colab; this runner exists so the
same cells can be executed head-lessly here and watched with `tail -f`.

    python scripts/run_notebook_v6_4_1.py --smoke          # 1 tiny epoch, checks it runs
    python scripts/run_notebook_v6_4_1.py                  # the real run
    tail -f log/notebook_v6_4_1.log                        # watch it live
"""

import argparse
import io
import json
import os
import re
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "notebook_v6_4_1.ipynb"
LOG_DIR = ROOT / "log"


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            try:
                stream.write(text)
                stream.flush()
            except Exception:
                pass
        return len(text)

    def flush(self):
        for stream in self.streams:
            try:
                stream.flush()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="Run notebook_v6_4_1 head-lessly.")
    parser.add_argument("--smoke", action="store_true",
                        help="Shrink the data and run one epoch, only to prove the "
                             "notebook executes. Numbers are meaningless.")
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a CONFIG value, e.g. --set max_epochs=1")
    parser.add_argument("--start-at", type=int, default=0,
                        help="First cell index to execute (cells are 0-based).")
    args = parser.parse_args()

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    log_path = args.log or LOG_DIR / ("notebook_v6_4_1_smoke.log" if args.smoke
                                      else "notebook_v6_4_1.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"]
               if cell["cell_type"] == "code"]

    if args.set:
        patched = []
        for source in sources:
            for item in args.set:
                key, _, value = item.partition("=")
                pattern = '"' + key + '": ([^,}\n]+)'
                source = re.sub(pattern, lambda m, v=value: '"' + key + '": ' + v, source)
            patched.append(source)
        sources = patched

    if args.smoke:
        patched = []
        for source in sources:
            source = source.replace('"QUICK_TEST": False', '"QUICK_TEST": True')
            source = source.replace('"max_epochs": 1', '"max_epochs": 1')
            patched.append(source)
        sources = patched

    namespace = {"__name__": "__main__"}
    started = time.time()

    with log_path.open("a", encoding="utf-8") as log_file:
        tee = Tee(sys.stdout, log_file)
        with redirect_stdout(tee), redirect_stderr(tee):
            print("=" * 78)
            print(f"notebook_v6_4_1 {'SMOKE' if args.smoke else 'full run'} | "
                  f"{time.strftime('%Y-%m-%d %H:%M:%S')} | log {log_path}")
            print("=" * 78)
            for index, source in enumerate(sources):
                if index < args.start_at:
                    continue
                header = next((line for line in source.splitlines()
                               if "CELL" in line), f"cell {index}")
                print(f"\n########## cell {index}: {header.strip()} ##########")
                try:
                    exec(compile(source, f"<cell {index}>", "exec"), namespace)
                except Exception:
                    print(f"\n!!! cell {index} failed after "
                          f"{(time.time() - started) / 60:.1f} min")
                    traceback.print_exc()
                    raise SystemExit(1)
            print(f"\nfinished in {(time.time() - started) / 60:.1f} min | log {log_path}")


if __name__ == "__main__":
    main()
