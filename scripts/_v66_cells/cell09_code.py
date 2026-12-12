# =============================================================================
# CELL 8 - model utama (pra-latih) dan pembanding (dari nol)
# =============================================================================
# Pembanding: CNN 4 lapis + BiLSTM + CTC, dari nol, kapasitas DISAMAKAN dengan
#              model pra-latih (lebar BiLSTM dicari otomatis, lihat build_baseline).
# Utama     : CRNN PARSeq pra-latih, di-fine-tune penuh, 8,4 juta parameter.
# Keduanya memakai loss CTC yang sama dan jumlah parameter yang praktis sama,
# sehingga selisih CER mengukur manfaat bobot awal, bukan kapasitas atau loss.
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCustomCRNN(nn.Module):
    """Pembanding: CNN 4 lapis dari nol + BiLSTM 2 lapis + CTC.

    hidden_size tidak dikunci di angka tertentu: build_baseline memilih lebar yang
    jumlah parameternya paling dekat dengan model pra-latih, supaya perbandingan
    dilakukan pada kapasitas yang setara.
    """

    def __init__(self, num_classes, hidden_size=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(256, hidden_size, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, images):
        features = self.cnn(images)
        features = F.adaptive_avg_pool2d(features, (1, None))
        features = features.squeeze(2).permute(0, 2, 1)
        sequence, _ = self.rnn(features)
        return F.log_softmax(self.fc(sequence), dim=2)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def hitung_parameter_pra_latih():
    """Jumlah parameter model pra-latih, diukur saat sel ini dijalankan.

    Tidak disimpan sebagai angka hafalan: kalau kosakata berubah, angka ini ikut
    berubah, dan pembanding tetap disamakan pada kapasitas yang benar.
    """
    sementara = base.HubCRNN(num_classes=num_classes)
    jumlah = sum(p.numel() for p in sementara.parameters())
    del sementara
    return jumlah


PARAMETER_TARGET = hitung_parameter_pra_latih()
print(f"parameter model pra-latih (diukur): {PARAMETER_TARGET:,}")


def pilih_hidden_size(target=None, batas_bawah=128, batas_atas=768):
    """Lebar BiLSTM yang jumlah parameternya paling dekat dengan target.

    Dicari saat sel dijalankan (bukan angka yang ditulis tangan), jadi kalau
    kosakata berubah dan jumlah parameter PARSeq ikut berubah, pembanding tetap
    ikut menyesuaikan.
    """
    target = PARAMETER_TARGET if target is None else target
    terbaik, selisih = batas_bawah, None
    for hidden in range(batas_bawah, batas_atas + 1):
        jumlah = sum(p.numel()
                     for p in SimpleCustomCRNN(num_classes, hidden).parameters())
        jarak = abs(jumlah - target)
        if selisih is None or jarak < selisih:
            terbaik, selisih = hidden, jarak
    return terbaik


def build_baseline():
    """Pembanding dari nol: LR seragam, kapasitas disamakan dengan model pra-latih."""
    hidden = pilih_hidden_size()
    baseline = SimpleCustomCRNN(num_classes, hidden_size=hidden).to(base.device)
    jumlah = count_parameters(baseline)
    print(f"parameter pembanding (dari nol): {jumlah:,} | BiLSTM hidden {hidden} "
          f"| model pra-latih {PARAMETER_TARGET:,} "
          f"| rasio {jumlah / PARAMETER_TARGET:.3f}x")
    optimizer = torch.optim.AdamW(
        baseline.parameters(), lr=CONFIG["baseline_lr"],
        weight_decay=CONFIG["weight_decay"],
    )
    return baseline, optimizer


def build_main():
    """Model utama: PARSeq pra-latih, fine-tune penuh, LR diferensial."""
    main_model = base.HubCRNN(num_classes=num_classes).to(base.device)
    v33.configure_full_network(main_model)
    print(f"parameter model utama (pra-latih): {count_parameters(main_model):,}")
    optimizer = v33.make_optimizer(
        main_model, cnn_lr=CONFIG["cnn_lr"], head_lr=CONFIG["head_lr"],
    )
    return main_model, optimizer