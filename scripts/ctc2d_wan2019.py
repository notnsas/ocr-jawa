"""2D-CTC after Wan, Xie, Liu, Bai & Yao (2019), "2D-CTC for Scene Text Recognition".

Why this instead of 1-D CTC for aksara Jawa: 1-D CTC first collapses the feature
map's height with a global pool, so a sandhangan above the base glyph and the base
glyph itself land in the same frame and the model cannot tell a pepet from nothing.
2D-CTC keeps the height dimension and sums over all *paths* through it.

The paper's recurrences, as implemented here (Eq. 9-14 of the paper):

    Y* = [eps, y1, eps, y2, ..., yL, eps]            (length S = 2L+1)

    beta[s,h,w] = X'[h,w,Y*_s] * sum_j ( beta[s,j,w-1]
                                        + beta[s-1,j,w-1]
                                        [+ beta[s-2,j,w-1]  if s-1 may be skipped]
                                       ) * Psi[j,w-1,h]

    beta[s,h,1] = Gamma[h] * X'[h,1,Y*_s]   for s <= 2, else 0
    P(Y|X')     = sum_h ( beta[2L,h,W] + beta[2L+1,h,W] )

Eq. 14 ("simplified transition"): the transition probabilities leaving a location
(h, w) are equal for every destination row, Psi[h,w,i] == Psi[h,w,j]. Then the sum
over j no longer depends on the *destination* row h', so the column update collapses
to a row-marginal vector and the cost drops from O(S*W*H^2) to O(S*W*H). This is the
variant the paper recommends and the one their reported numbers use.

Everything is in log space. Autograd handles the backward pass, so there is no
separate beta (backward) recursion to get wrong.
"""

from __future__ import annotations

import math

import torch

NEG = -1e30


def _extended_labels(targets: torch.Tensor, target_lengths: torch.Tensor):
    """Y* = [eps, y1, eps, y2, ...] as (B, S) label ids, plus a validity mask.

    Class 0 is the blank, so even states point at the blank and odd states at the
    next target symbol.
    """
    batch, max_len = targets.shape
    states = 2 * max_len + 1
    device = targets.device

    extended = torch.zeros(batch, states, dtype=torch.long, device=device)
    extended[:, 1::2] = targets                    # odd states carry the labels
    valid = (torch.arange(states, device=device)[None, :]
             < (2 * target_lengths + 1)[:, None])
    return extended, valid


def log_2d_ctc_loss(log_probs, targets, target_lengths, weight=None, reduction="mean"):
    """Negative log likelihood of `targets` under the 2D-CTC path sum.

    log_probs       : (B, H, W, C) log-softmax, class 0 = blank
    targets         : (B, Lmax) int64, padded with 0
    target_lengths  : (B,) int64
    weight          : optional (B, W-1, H) log path-transition map Psi_hat.
                      None means the uniform transition log(1/H).
    """
    if log_probs.dim() != 4:
        raise ValueError(f"expected (B,H,W,C) log-probs, got {tuple(log_probs.shape)}")

    batch, rows, cols, _ = log_probs.shape
    device = log_probs.device
    max_len = targets.shape[1]
    states = 2 * max_len + 1

    extended, valid = _extended_labels(targets, target_lengths)

    # emission: the class probability of every extended state at every cell
    # (B, H, W, S) -- gather along the class dimension
    emit = torch.gather(
        log_probs, 3,
        extended[:, None, None, :].expand(batch, rows, cols, states),
    )
    emit = torch.where(valid[:, None, None, :], emit,
                       torch.full_like(emit, NEG))

    # uniform path transition: every row hands over with probability 1/H
    if weight is None:
        log_psi = torch.full((batch, max(cols - 1, 1), rows),
                             -math.log(rows), device=device)
    else:
        log_psi = weight

    # --- s-1 / s-2 skip rule ------------------------------------------------
    # A label state s (odd) may skip the blank at s-1 when the two neighbouring
    # labels differ; blank states and repeated labels must pass through it.
    state = torch.arange(states, device=device)
    is_label = (state % 2) == 1
    label_of = torch.zeros(batch, states, dtype=torch.long, device=device)
    label_of[:, 1::2] = targets
    label_before = torch.zeros_like(label_of)
    label_before[:, 3::2] = targets[:, :-1]
    can_skip = ((is_label & (state >= 3)).unsqueeze(0)
                & (label_of != label_before))            # (B, S)

    # --- forward recursion over columns ------------------------------------
    # beta[:, :, w, :] is (B, H, S): log-prob of ending column w on row h in state s
    beta = torch.full((batch, rows, states), NEG, device=device)
    gamma = -math.log(rows)                              # uniform initial row prior
    # Eq. 12: only the first two states may open the sequence
    opening = (state < 2)
    beta = torch.where(opening[None, None, :],
                       gamma + emit[:, :, 0, :],
                       torch.full_like(beta, NEG))

    for col in range(1, cols):
        previous = beta                                # (B, H, S)

        # stay  : previous[s]
        # step  : previous[s-1]
        # skip  : previous[s-2] where allowed
        step = torch.full_like(previous, NEG)
        step[:, :, 1:] = previous[:, :, :-1]
        skip = torch.full_like(previous, NEG)
        skip[:, :, 2:] = previous[:, :, :-2]
        skip = torch.where(can_skip[:, None, :], skip,
                           torch.full_like(skip, NEG))

        combined = torch.logsumexp(torch.stack([previous, step, skip]), dim=0)

        # Eq. 9 + Eq. 14: marginalise the source row with the transition weights;
        # the result does not depend on the destination row.
        marginal = torch.logsumexp(combined + log_psi[:, col - 1, :, None], dim=1)

        updated = emit[:, :, col, :] + marginal[:, None, :]
        beta = torch.where(valid[:, None, :], updated, torch.full_like(updated, NEG))

    # Eq. 13: close on the last two states, summed over the final row
    final = torch.full((batch,), NEG, device=device)
    for index in range(batch):
        length = int(target_lengths[index])
        if length == 0:
            final[index] = torch.logsumexp(beta[index, :, 0], dim=0)
            continue
        # sum over the last two states, then over the final row (Eq. 13)
        closing = torch.logsumexp(
            torch.stack([beta[index, :, 2 * length],
                         beta[index, :, 2 * length - 1]]), dim=0)
        final[index] = torch.logsumexp(closing, dim=0)

    # A target that cannot be laid out over this many columns has probability 0.
    # Report it as +inf instead of the finite number the NEG floor would give, so
    # an impossible batch fails loudly rather than training on a constant.
    impossible = final <= NEG / 2
    loss = -final
    loss = torch.where(impossible, torch.full_like(loss, float("inf")), loss)

    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


@torch.no_grad()
def greedy_2d_decode(log_probs):
    """Paper Sec. 3.2: per column, take the best row and class, then CTC-collapse.

    Returns a list of class-index sequences with blanks removed and repeats merged.
    """
    batch, rows, cols, _ = log_probs.shape
    # best (row, class) per column
    flat = log_probs.permute(0, 2, 1, 3).reshape(batch, cols, rows * log_probs.shape[3])
    best = flat.argmax(dim=2)                       # (B, W)
    classes = log_probs.shape[3]
    decoded = []
    for index in range(batch):
        sequence = []
        previous = None
        for value in best[index].tolist():
            symbol = value % classes                # row = value // classes
            if symbol != previous and symbol != 0:
                sequence.append(symbol)
            previous = symbol
        decoded.append(sequence)
    return decoded


def collapse_blank_runs(indices):
    """Drop blanks and merge consecutive repeats - the 1-D reading rule."""
    out, previous = [], None
    for index in indices:
        if index != previous and index != 0:
            out.append(index)
        previous = index
    return out
