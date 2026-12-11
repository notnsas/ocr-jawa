"""Overfit sanity check for 2D-CTC (Wan et al. 2019) on 8 real Javanese lines.

A loss that cannot drive 8 samples to CER 0 is broken, no matter what the DP
verification says. This trains a small from-scratch CNN + 2D-CTC head with no
augmentation and no shuffling (so predictions line up with the texts) and prints
CER every 50 steps.

    python scripts/sanity_ctc2d.py
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as base  # noqa: E402
from ctc2d_wan2019 import greedy_2d_decode, log_2d_ctc_loss  # noqa: E402

SYNTH = Path("C:/Users/ramap/fast_dataset/javanese_synthetic_dataset_v2")
VOCAB = Path("models/models_v6/vocab_v6.json")


class GridCRNN(nn.Module):
    """CNN -> (H', W', C) probability map; H' is kept, never pooled to 1."""

    def __init__(self, num_classes, rows=8, cols=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d((2, 2)),                      # 32 x 256
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d((2, 2)),                      # 16 x 128
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                      # 8  x 128
            nn.Conv2d(128, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(True),
            nn.Conv2d(192, 192, 3, padding=1, groups=192), nn.ReLU(True),
        )
        # two heads, as in the paper (Sec. 3.1): the class map and the path
        # transition map. Without a learned transition map, uniform 1/H weights
        # cap the achievable likelihood and the model cannot converge.
        self.class_head = nn.Conv2d(192, num_classes, 1)
        self.transition_head = nn.Conv2d(192, 1, 1)

    def forward(self, images):
        features = self.cnn(images)                    # (B, 192, 8, 128)
        class_logits = self.class_head(features)       # (B, C, 8, 128)
        log_probs = F.log_softmax(class_logits.permute(0, 2, 3, 1), dim=3)
        # transition map Psi_hat[b, w, h]: probability of leaving row h at column w.
        # The spatial height of this single-channel map IS the source row, and the
        # distribution is normalised over those rows for each column.
        trans = self.transition_head(features).squeeze(1)   # (B, 8, 128)
        trans = trans.permute(0, 2, 1)[:, :-1, :]           # (B, W-1, H)
        log_psi = F.log_softmax(trans, dim=2)
        return log_probs, log_psi


def main():
    char_to_idx = json.loads(VOCAB.read_text(encoding="utf-8"))
    idx_to_char = {int(i): c for c, i in char_to_idx.items()}

    import pandas as pd
    frame = pd.read_csv(SYNTH / "labels.csv", encoding="utf-8-sig").head(8)
    images = [str(SYNTH / "images" / n) for n in frame["filename"]]
    texts = frame["text"].astype(str).tolist()

    dataset = base.NusaAksaraJavaneseDataset(
        images, texts, char_to_idx, 64, 512, apply_aug=False)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=8, shuffle=False, collate_fn=base.collate_fn)

    model = GridCRNN(len(char_to_idx) + 1).to(base.device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"grid: {8} rows x {128} cols | max target len {max(len(t) for t in texts)}")

    for step in range(1, 601):
        for batch_images, flat_targets, lengths in loader:
            batch_images = batch_images.to(base.device)
            flat = flat_targets.to(base.device)
            lengths_dev = lengths.to(base.device)
            padded = torch.zeros(batch_images.shape[0], int(lengths.max()),
                                 dtype=torch.long, device=base.device)
            start = 0
            for row, length in enumerate(lengths.tolist()):
                padded[row, :length] = flat[start:start + length]
                start += length

            log_probs, log_psi = model(batch_images)
            loss = log_2d_ctc_loss(log_probs, padded, lengths_dev, weight=log_psi)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()

        if step % 50 == 0 or step == 1:
            with torch.no_grad():
                decoded = greedy_2d_decode(model(batch_images)[0])
            preds = ["".join(idx_to_char.get(i, "") for i in ids) for ids in decoded]
            cer = sum(base.calculate_cer([p], [t]) for p, t in zip(preds, texts)) / len(texts)
            print(f"step {step:4d} | loss {loss.item():.4f} | CER {cer:.4f}", flush=True)
            if step % 100 == 0:
                print(f"   pred: {preds[0][:40]!r}")
                print(f"   true: {texts[0][:40]!r}", flush=True)
        if loss.item() < 0.02:
            print(f"converged at step {step}: loss {loss.item():.4f}")
            break


if __name__ == "__main__":
    main()
