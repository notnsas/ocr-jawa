# =============================================================================
# CELL 11 - TAHAP 1: pra-latih model utama pada data sintetis
# =============================================================================
# Model dimulai dari bobot pra-latih PARSeq, lalu dilatih pada data sintetis saja.
# Tujuannya bukan angka akhir, tapi menyesuaikan encoder ke bentuk aksara Jawa
# (glyph, sandhangan, tanda baca) tanpa satu pun baris data nyata. Hasil tahap ini
# disimpan sebagai titik awal tahap 2.
# =============================================================================
main_model = base.HubCRNN(num_classes=num_classes).to(base.device)
v33.configure_full_network(main_model)
print(f"parameter model utama: {count_parameters(main_model):,}")

optimizer_tahap1_main = torch.optim.AdamW(
    main_model.parameters(), lr=CONFIG["stage1_lr"],
    weight_decay=CONFIG["weight_decay"],
)

arsip_histori = json.loads((OUT_DIR / "history_v6_6.json").read_text(encoding="utf-8")) \
    if (OUT_DIR / "history_v6_6.json").exists() else {}

histori_tahap1_main = latih(
    main_model, optimizer_tahap1_main, "stage1_main",
    CONFIG["quick_epochs"] if CONFIG["QUICK_TEST"] else CONFIG["stage1_epochs"],
    # Tanpa berhenti awal: CER validasi NYATA bukan tujuan tahap ini, jadi
    # patience dibuat sama dengan jumlah epok supaya pra-latih selalu selesai.
    CONFIG["quick_epochs"] if CONFIG["QUICK_TEST"] else CONFIG["stage1_epochs"],
    muat_sintetis, arsip_histori,
)
gambar_kurva(histori_tahap1_main, OUT_DIR / "curves_stage1_main_v6_6.png",
             "Tahap 1 - utama (sintetis saja)")

import gc
del main_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
