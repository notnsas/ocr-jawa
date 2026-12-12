# =============================================================================
# CELL 9 - metrik: CER, WER, dan akurasi urutan
# =============================================================================
# Dipakai identik untuk validasi dan test, supaya angkanya benar-benar banding.
# ZWSP (zero-width space) dibuang lebih dulu: NusaAksara menyisipkannya sebagai
# penanda, bukan bagian aksara, dan menghitungnya sebagai karakter akan
# melebihkan CER.
# =============================================================================
import Levenshtein

ZWSP = "\u200b"


def bersihkan(text):
    return str(text).replace(ZWSP, "")


def hitung_cer(preds, truths):
    """CER = rata-rata (jarak edit karakter / panjang acuan)."""
    nilai = []
    for prediction, truth in zip(preds, truths):
        prediction, truth = bersihkan(prediction), bersihkan(truth)
        if not truth:
            nilai.append(0.0 if not prediction else 1.0)
            continue
        nilai.append(Levenshtein.distance(prediction, truth) / len(truth))
    return sum(nilai) / len(nilai) if nilai else 0.0


def hitung_wer(preds, truths):
    """WER = rata-rata (jarak edit KATA / jumlah kata acuan)."""
    nilai = []
    for prediction, truth in zip(preds, truths):
        kata_acuan = bersihkan(truth).split()
        kata_pred = bersihkan(prediction).split()
        if not kata_acuan:
            nilai.append(0.0 if not kata_pred else 1.0)
            continue
        nilai.append(Levenshtein.distance(kata_pred, kata_acuan) / len(kata_acuan))
    return sum(nilai) / len(nilai) if nilai else 0.0


def akurasi_urutan(preds, truths):
    """Persentase baris yang benar seluruhnya (exact match)."""
    cocok = sum(1 for p, t in zip(preds, truths) if bersihkan(p) == bersihkan(t))
    return cocok / len(preds) if preds else 0.0


@torch.no_grad()
def evaluasi(model, loader):
    """Kembalikan dict metrik + daftar prediksi dan acuan untuk analisis."""
    model.eval()
    preds, truths = [], []
    total_loss, batches = 0.0, 0
    for images, flat_targets, target_lengths in loader:
        images = images.to(base.device)
        with base.autocast_context():
            logits = model(images)
        for row, length in zip(logits, target_lengths.tolist()):
            preds.append(base.decode_predictions(row.unsqueeze(0), idx_to_char)[0])
        truths.extend(base.decode_targets(flat_targets, target_lengths, idx_to_char))

        if target_lengths.sum() > 0:
            permuted = logits.permute(1, 0, 2)
            input_lengths = torch.full((images.shape[0],), permuted.shape[0],
                                       dtype=torch.long, device=base.device)
            loss = base.loss_fn(permuted.float(), flat_targets.to(base.device),
                                input_lengths, target_lengths.to(base.device))
            if torch.isfinite(loss):
                total_loss += loss.item()
                batches += 1
    model.train()
    return {
        "loss": total_loss / max(batches, 1),
        "cer": hitung_cer(preds, truths),
        "wer": hitung_wer(preds, truths),
        "seq_acc": akurasi_urutan(preds, truths),
        "preds": preds,
        "truths": truths,
    }