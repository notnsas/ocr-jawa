"""Brute-force check of the 2-D CTC DP on a tiny lattice.

Enumerates every monotone path and every symbol assignment on a 2x3 grid, sums
the probability of all those that collapse to the target, and compares that with
log_2d_ctc_loss. If the two disagree, the DP is wrong.

    python scripts/verify_2d_ctc.py
"""

import itertools
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from two_d_ctc import log_2d_ctc_loss  # noqa: E402

ROWS, COLS, CLASSES = 2, 3, 3          # class 0 = blank, 1..2 = labels
BLANK = 0


def monotone_paths(rows, cols):
    """All right/down paths from (0,0) to (rows-1, cols-1), as cell lists."""
    paths = []

    def walk(row, col, trail):
        if row == rows - 1 and col == cols - 1:
            paths.append(list(trail))
            return
        if row + 1 < rows:
            walk(row + 1, col, trail + [(row + 1, col)])
        if col + 1 < cols:
            walk(row, col + 1, trail + [(row, col + 1)])

    walk(0, 0, [(0, 0)])
    return paths


def collapse(sequence):
    out, previous = [], None
    for symbol in sequence:
        if symbol != previous and symbol != BLANK:
            out.append(symbol)
        previous = symbol
    return out


def brute_force(grid, target):
    """Sum of path probabilities whose collapsed reading equals `target`."""
    paths = monotone_paths(ROWS, COLS)
    total = 0.0
    for symbols in itertools.product(range(CLASSES), repeat=ROWS * COLS):
        for path in paths:
            reading = collapse([symbols[row * COLS + col] for (row, col) in path])
            if reading != list(target):
                continue
            probability = 1.0
            for (row, col) in path:
                probability *= math.exp(grid[row][col][symbols[row * COLS + col]])
            total += probability
    return total


def main():
    torch.manual_seed(0)
    logits = torch.randn(1, ROWS, COLS, CLASSES) * 2.0
    log_probs = torch.log_softmax(logits, dim=3)

    grid = log_probs[0].tolist()
    for target in ([1], [2], [1, 2], [2, 1], [1, 1]):
        targets = torch.tensor([target], dtype=torch.long)
        lengths = torch.tensor([len(target)], dtype=torch.long)
        loss = log_2d_ctc_loss(log_probs, targets, lengths, ROWS, COLS).item()

        prob = brute_force(grid, target)
        expected = -math.log(prob) if prob > 0 else float("inf")
        status = "OK" if abs(loss - expected) < 1e-3 else "MISMATCH"
        print(f"target={target} | dp_loss={loss:9.4f} | brute_force={expected:9.4f} "
              f"| prob={prob:.6f} {status}")

    # total probability over every possible reading must be <= 1
    everything = 0.0
    paths = monotone_paths(ROWS, COLS)
    for symbols in itertools.product(range(CLASSES), repeat=ROWS * COLS):
        for path in paths:
            probability = 1.0
            for (row, col) in path:
                probability *= math.exp(grid[row][col][symbols[row * COLS + col]])
            everything += probability
    print(f"\nsum over ALL readings (path x assignment) = {everything:.4f}  "
          f"(> 1 means the DP counts mass twice)")


if __name__ == "__main__":
    main()
