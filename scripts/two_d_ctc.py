"""2-D CTC: a monotone-lattice generalisation of CTC for stacked scripts.

Why: aksara Jawa writes sandhangan above/below the base glyph, so the reading
order is not the left-to-right scan that 1-D CTC assumes. Here the network emits
one distribution per cell of an HxW grid, and a label sequence is scored by EVERY
monotone path from the top-left cell to the bottom-right cell (moves: right or
down). Blank cells emit nothing, and a repeated label needs a blank between the
two emissions - exactly the 1-D collapsing rule, applied on the lattice.

  reference: Graves & Schmidhuber (2009), MDLSTM + CTC on 2-D handwriting;
             Zhang, Mouchere & Viard-Gaudin (2016) adapt CTC to 2-D languages.

Loss is computed in log space over the extended label sequence
    Z = [blank, z1, blank, z2, ..., zL, blank]      (length 2L+1)
with the usual skip rule (a label may jump over the blank before it only when the
two neighbouring labels differ).
"""

import torch

NEG = -1e30


def _extended_length(lengths):
    return 2 * lengths + 1


def log_2d_ctc_loss(log_probs, targets, target_lengths, input_rows, input_cols):
    """Negative log likelihood of `targets` over every monotone 2-D path.

    log_probs       : (B, H, W, C) log-softmax, class 0 = blank
    targets         : (B, Lmax) int64, padded with 0
    target_lengths  : (B,) int64
    returns         : scalar mean loss (always >= 0 for a correct DP)

    The DP keeps one alpha per lattice cell: alpha[(r, c)][b, s] is the log-prob
    of all paths reaching cell (r, c) whose last emission corresponds to extended
    label state s. Cell (r, c) may only be entered from (r-1, c) or (r, c-1), so
    every path is monotone in both axes; probability mass is never counted twice.
    """
    batch, rows, cols, classes = log_probs.shape
    device = log_probs.device
    max_len = targets.shape[1]
    states = 2 * max_len + 1

    label_of_state = torch.zeros(batch, states, dtype=torch.long, device=device)
    label_of_state[:, 1::2] = targets
    previous_label = torch.zeros_like(label_of_state)
    previous_label[:, 3::2] = targets[:, :-1]

    state_index = torch.arange(states, device=device)
    is_label = (state_index % 2 == 1)
    skip_ok = ((is_label & (state_index >= 3)).unsqueeze(0)
               & (label_of_state != previous_label))          # (B, S)

    emit = torch.gather(
        log_probs, 3,
        label_of_state[:, None, None, :].expand(batch, rows, cols, states))

    valid = state_index[None, :] < (2 * target_lengths + 1)[:, None]
    neg_inf = torch.full((batch, states), NEG, device=device)

    alpha_grid = {}
    first = neg_inf.clone()
    first[:, 0] = emit[:, 0, 0, 0]
    if states > 1:
        first[:, 1] = torch.where(valid[:, 1], emit[:, 0, 0, 1], neg_inf[:, 0])
    alpha_grid[(0, 0)] = first

    for row in range(rows):
        for col in range(cols):
            if row == 0 and col == 0:
                continue
            sources = []
            if row > 0:
                sources.append(alpha_grid[(row - 1, col)])
            if col > 0:
                sources.append(alpha_grid[(row, col - 1)])
            same = torch.logsumexp(torch.stack(sources), dim=0)

            shifted = torch.full_like(same, NEG)
            shifted[:, 1:] = same[:, :-1]
            jump = torch.full_like(same, NEG)
            jump[:, 2:] = same[:, :-2]
            jump = torch.where(skip_ok, jump, torch.full_like(jump, NEG))

            alpha = torch.logsumexp(torch.stack([same, shifted, jump]), dim=0)
            alpha = alpha + emit[:, row, col, :]
            alpha_grid[(row, col)] = torch.where(valid, alpha, neg_inf)

    last = alpha_grid[(rows - 1, cols - 1)]
    finals = torch.full((batch,), NEG, device=device)
    for b in range(batch):
        n = int(target_lengths[b])
        if n == 0:
            finals[b] = last[b, 0]
        else:
            finals[b] = torch.logsumexp(
                torch.stack([last[b, 2 * n], last[b, 2 * n - 1]]), dim=0)

    return (-finals).mean()


@torch.no_grad()
def greedy_2d_decode(log_probs):
    """Greedy 2-D decode: walk each column top-to-bottom, columns left-to-right.

    That sweep is one of the monotone paths the loss sums over, so it reads the
    model the same way training scored it. Blanks and repeats are collapsed.
    """
    labels = log_probs.argmax(dim=3)             # (B, H, W)
    batch, rows, cols = labels.shape
    decoded = []
    for b in range(batch):
        sequence = []
        for col in range(cols):
            for row in range(rows):
                sequence.append(int(labels[b, row, col]))
        decoded.append(collapse_blank_runs(sequence))
    return decoded


def collapse_blank_runs(indices):
    """Drop blanks (0) and collapse consecutive duplicates - the CTC reading rule."""
    collapsed = []
    previous = None
    for index in indices:
        if index != previous and index != 0:
            collapsed.append(index)
        previous = index
    return collapsed
