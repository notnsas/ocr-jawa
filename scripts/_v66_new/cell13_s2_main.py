# =============================================================================
# CELL 13 - TAHAP 2: adaptasi model utama ke data nyata (CNN awal dibekukan)
# =============================================================================
# Bobot tahap 1 dimuat, blok CNN paling awal dibekukan (detektor tepi/lekuk yang
# sudah umum), sisanya dilatih pada campuran 50/50 tiap epok: semua 978 baris
# nyata sekali + 1.000 baris sintetis acak. Data nyata tidak lagi digandakan
# ~103x per epok seperti v6.4.
# =============================================================================
main_model = base.HubCRNN(num_classes=num_classes).to(base.device)
main_model.load_state_dict(torch.load(CKPT_DIR / "best_stage1_main_v6_6.pth",
                                      map_location=base.device,
                                      weights_only=True)["model_state"])
print("model utama dimuat dari bobot tahap 1 (best_stage1_main_v6_6.pth)")

bekukan_blok_awal(main_model)
optimizer_tahap2_main = kelompok_parameter(
    main_model, cnn_lr=CONFIG["stage2_cnn_lr"], head_lr=CONFIG["stage2_head_lr"])

histori_main = latih(
    main_model, optimizer_tahap2_main, "main",
    CONFIG["quick_epochs"] if CONFIG["QUICK_TEST"] else CONFIG["stage2_epochs"],
    CONFIG["stage2_patience"], muat_campuran, arsip_histori,
)
gambar_kurva(histori_main, OUT_DIR / "curves_main_v6_6.png",
             "Tahap 2 - utama (campuran 50/50)")

parameter_utama = count_parameters(main_model)
print(f"parameter dilatih pada tahap 2 (utama): {parameter_utama:,}")
