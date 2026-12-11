"""Sanity check for the 2-D CTC loss: can the model overfit 8 lines?

If a loss implementation is correct, a small model can memorise a handful of
samples, driving the loss to ~0 and reproducing the target strings exactly.
If the loss is wrong (bad alignment, broken gradient), CER plateaus instead.

    python scripts/sanity_2d_ctc.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as base  # noqa: E402
from two_d_ctc import greedy_2d_decode, log_2d_ctc_loss  # noqa: E402

SYNTH = Path("C:/Users/ramap/fast_dataset/javanese_synthetic_dataset_v2")
VOCAB = Path("models/models_v6/vocab_v6.json")


class TwoDCTCRNN(nn.Module):
    """From-scratch CNN that keeps a 4-row grid, + per-row BiLSTM, CTC head."""

    def __init__(self, num_classes, hidden=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d((2, 2)),                                    # 32 x 256
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                                    # 16 x 256
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                                    # 8 x 256
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                                    # 4 x 256
        )
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, images):
        features = self.cnn(images)                  # (B, 256, 4, 256)
        batch, channels, rows, cols = features.shape
        # one sequence per row: rows stay separate so vertical order is preserved
        per_row = features.permute(0, 2, 3, 1).reshape(batch * rows, cols, channels)
        sequence, _ = self.rnn(per_row)
        logits = self.fc(sequence)                    # (B*H, W, C)
        logits = logits.view(batch, rows, cols, -1)
        return F.log_softmax(logits, dim=3)


def main():
    char_to_idx = json.loads(VOCAB.read_text(encoding="utf-8"))
    idx_to_char = {int(index): char for char, index in char_to_idx.items()}
    frame = pd.read_csv(SYNTH / "labels.csv", encoding="utf-8-sig").head(8)
    images = [str(SYNTH / "images" / name) for name in frame["filename"]]
    texts = frame["text"].astype(str).tolist()

    dataset = base.NusaAksaraJavaneseDataset(
        images, texts, char_to_idx, 64, 512, apply_aug=False)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=8, shuffle=True, collate_fn=base.collate_fn)

    model = TwoDCTCRNN(len(char_to_idx) + 1).to(base.device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")
    print("targets:", [t[:20] for t in texts[:3]])

    for step in range(1, 401):
        for batch_images, targets, lengths in loader:
            batch_images = batch_images.to(base.device)
            flat = targets.to(base.device)
            lengths = lengths.to(base.device)
            padded = torch.zeros(batch_images.shape[0], int(lengths.max()),
                                 dtype=torch.long, device=base.device)
            start = 0
            for row, length in enumerate(lengths.tolist()):
                padded[row, :length] = flat[start:start + length]
                start += length

            log_probs = model(batch_images)
            loss = log_2d_ctc_loss(log_probs, padded, lengths,
                                   log_probs.shape[1], log_probs.shape[2])
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()

        if step % 50 == 0 or step == 1:
            with torch.no_grad():
                log_probs = model(batch_images)
                decoded = greedy_2d_decode(log_probs)
            preds = ["".join(idx_to_char.get(i, "") for i in ids) for ids in decoded]
            cer = sum(base.calculate_cer([p], [t]) for p, t in zip(preds, texts)) / len(texts)
            print(f"step {step:4d} | loss {loss.item():.4f} | CER {cer:.4f}")
            if step % 100 == 0:
                print(f"   pred: {preds[0][:40]!r}")
                print(f"   true: {texts[0][:40]!r}")
        if loss.item() < 0.02:
            print(f"converged at step {step}: loss {loss.item():.4f}")
            break


if __name__ == "__main__":
    main()
