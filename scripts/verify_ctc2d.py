"""Brute-force verification of scripts/ctc2d_wan2019.py against the paper.

The 2D-CTC path probability (Wan et al. 2019, Eq. 13) is a sum over every
combination of (row path, per-column class). This script enumerates all of them
explicitly for a tiny grid and compares the result with the dynamic program.

A DP that is not literally summing the same set of paths will disagree here.

    python scripts/verify_ctc2d.py
"""

import itertools
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctc2d_wan2019 import greedy_2d_decode, log_2d_ctc_loss  # noqa: E402

BLANK = 0


def collapse(sequence):
    out, previous = [], None
    for symbol in sequence:
        if symbol != previous and symbol != BLANK:
            out.append(symbol)
        previous = symbol
    return out


def brute_force(grid, target, rows, cols):
    """Sum P(row path) * P(classes) over all row paths and all class assignments.

    With the uniform-transition assumption (Eq. 14) every row path that starts on
    row h has probability (1/H)^(cols-1) times the initial 1/H... but the paper's
    Gamma is folded into column 1, so each full path weighs (1/H) * (1/H)^(cols-1).
    """
    total = 0.0
    classes = len(grid[0][0])
    for start in range(rows):
        for moves in itertools.product(range(rows), repeat=cols - 1):
            path = [start] + list(moves)
            weight = (1.0 / rows) * (1.0 / rows) ** (cols - 1)
            for symbols in itertools.product(range(classes), repeat=cols):
                if collapse(list(symbols)) != list(target):
                    continue
                probability = 1.0
                for col, (row, symbol) in enumerate(zip(path, symbols)):
                    probability *= math.exp(grid[row][col][symbol])
                total += weight * probability
    return total


def main():
    torch.manual_seed(0)
    ok = True

    for rows, cols in ((2, 3), (3, 2), (2, 2), (4, 3)):
        classes = 3
        log_probs = torch.log_softmax(torch.randn(1, rows, cols, classes), dim=3)
        grid = log_probs[0].tolist()
        print(f"\n--- grid {rows}x{cols}, {classes} classes ---")
        for target in ([1], [2], [1, 2], [2, 1], [1, 1]):
            if len(target) > cols:
                continue
            loss = log_2d_ctc_loss(
                log_probs, torch.tensor([target]),
                torch.tensor([len(target)]), reduction="none").item()
            probability = brute_force(grid, target, rows, cols)
            expected = -math.log(probability) if probability > 0 else float("inf")
            if math.isinf(expected):
                match = math.isinf(loss)
            else:
                match = abs(loss - expected) < 1e-3
            ok &= match
            print(f"  target={str(target):8s} dp={loss:9.4f} brute={expected:9.4f} "
                  f"prob={probability:.6f} {'OK' if match else 'MISMATCH'}")

    # total probability over EVERY possible reading must equal the sum over paths
    rows, cols, classes = 2, 3, 3
    log_probs = torch.log_softmax(torch.randn(1, rows, cols, classes), dim=3)
    grid = log_probs[0].tolist()
    total = 0.0
    for start in range(rows):
        for moves in itertools.product(range(rows), repeat=cols - 1):
            path = [start] + list(moves)
            weight = (1.0 / rows) ** cols
            weight = (1.0 / rows) * (1.0 / rows) ** (cols - 1)
            for symbols in itertools.product(range(classes), repeat=cols):
                probability = 1.0
                for col, (row, symbol) in enumerate(zip(path, symbols)):
                    probability *= math.exp(grid[row][col][symbol])
                total += weight * probability
    print(f"\nsum over all readings = {total:.6f} "
          f"(expect ~{(1.0 / rows) * (1.0/rows)**(cols-1) * rows ** cols * (cols):.3f} "
          f"= #paths * (1/H)^cols ; must be <= 1 for exact paths)")

    # greedy decode smoke test
    torch.manual_seed(0)
    log_probs = torch.log_softmax(torch.randn(2, 3, 5, 4), dim=3)
    print("\ngreedy decode:", greedy_2d_decode(log_probs))
    print("\nALL OK" if ok else "\nSTILL WRONG")


if __name__ == "__main__":
    main()
