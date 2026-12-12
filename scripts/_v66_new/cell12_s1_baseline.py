# =============================================================================
# CELL 12 - TAHAP 1: pra-latih pembanding pada data sintetis
# =============================================================================
# Pembanding menjalani protokol yang SAMA PERSIS dengan model utama - data, aug,
# jumlah epok, jadwal LR - dan hanya berbeda pada titik awal: acak, bukan bobot
# pra-latih PARSeq. Dengan begitu selisih hasil tahap 2 mengukur manfaat bobot
# awal, bukan perbedaan resep pelatihan.
# =============================================================================
hidden_pembanding = pilih_hidden_size()
baseline = SimpleCustomCRNN(num_classes, hidden_size=hidden_pembanding).to(base.device)
print(f"parameter pembanding: {count_parameters(baseline):,} | BiLSTM hidden "
      f"{hidden_pembanding} | rasio terhadap pra-latih "
      f"{count_parameters(baseline) / PARAMETER_TARGET:.3f}x")

optimizer_tahap1_baseline = torch.optim.AdamW(
    baseline.parameters(), lr=CONFIG["stage1_lr"],
    weight_decay=CONFIG["weight_decay"],
)

histori_tahap1_baseline = latih(
    baseline, optimizer_tahap1_baseline, "stage1_baseline",
    CONFIG["quick_epochs"] if CONFIG["QUICK_TEST"] else CONFIG["stage1_epochs_baseline"],
    # Sama seperti model utama: tahap 1 tidak berhenti awal.
    CONFIG["quick_epochs"] if CONFIG["QUICK_TEST"] else CONFIG["stage1_epochs_baseline"],
    muat_sintetis, arsip_histori,
)
gambar_kurva(histori_tahap1_baseline, OUT_DIR / "curves_stage1_baseline_v6_6.png",
             "Tahap 1 - pembanding (sintetis saja)")

del baseline
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
