"""Sanity check: column-major CTC over a 4-row grid can overfit 8 lines.

The grid keeps 4 rows (so sandhangan above/below a glyph survive), and the
sequence fed to CTC is the grid read column-major: all 4 rows of column 0, then
column 1, ... That is a monotone 2-D reading, restricted to one path family,
which makes it trainable with the standard, well-tested CTC loss.

    python scripts/sanity_colctc.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as base  # noqa: E402

SYNTH = Path("C:/Users/ramap/fast_dataset/javanese_synthetic_dataset_v2")
VOCAB = Path("models/models_v6/vocab_v6.json")


class ColumnGridCRNN(nn.Module):
    """CNN -> 4 x W feature grid -> per-cell logits, read column-major."""

    def __init__(self, num_classes, hidden=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d((2, 2)),                       # 32 x 256
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                       # 16 x 256
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                       # 8  x 256
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                       # 4  x 256
        )
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, images):
        features = self.cnn(images)                     # (B, 256, 4, W)
        batch, channels, rows, cols = features.shape
        # column-major: for each column, its 4 rows in top-to-bottom order
        grid = features.permute(0, 3, 2, 1)             # (B, W, 4, C)
        sequence = grid.reshape(batch, cols * rows, channels)
        out, _ = self.rnn(sequence)
        logits = self.fc(out)                           # (B, W*4, classes)
        return logits.log_softmax(dim=2)


def main():
    char_to_idx = json.loads(VOCAB.read_text(encoding="utf-8"))
    idx_to_char = {int(index): char for char, index in char_to_idx.items()}
    frame = pd.read_csv(SYNTH / "labels.csv", encoding="utf-8-sig").head(8)
    images = [str(SYNTH / "images" / name) for name in frame["filename"]]
    texts = frame["text"].astype(str).tolist()

    dataset = base.NusaAksaraJavaneseDataset(
        images, texts, char_to_idx, 64, 512, apply_aug=False)
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False,
                                         collate_fn=base.collate_fn)

    model = ColumnGridCRNN(len(char_to_idx) + 1).to(base.device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    for step in range(1, 301):
        for batch_images, targets, lengths in loader:
            batch_images = batch_images.to(base.device)
            logits = model(batch_images)                      # (B, T, C)
            logits = logits.permute(1, 0, 2)                  # (T, B, C)
            input_lengths = torch.full((batch_images.shape[0],), logits.shape[0],
                                       dtype=torch.long, device=base.device)
            loss = criterion(logits, targets.to(base.device), input_lengths,
                             lengths.to(base.device))
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()

        if step % 50 == 0 or step == 1:
            with torch.no_grad():
                predictions = model(batch_images)
            decoded = base.decode_predictions(predictions, idx_to_char)
            cer = base.calculate_cer(decoded, texts)
            print(f"step {step:4d} | loss {loss.item():.4f} | CER {cer:.4f}", flush=True)
            if step % 100 == 0:
                print(f"   pred: {decoded[0][:36]!r}")
                print(f"   true: {texts[0][:36]!r}")
        if loss.item() < 0.02:
            print(f"converged at step {step}: loss {loss.item():.4f}")
            break


if __name__ == "__main__":
    main()
