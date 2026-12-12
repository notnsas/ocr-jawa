# =============================================================================
# CELL 14 - TAHAP 2: adaptasi pembanding ke data nyata (blok CNN awal dibekukan)
# =============================================================================
# Perlakuan sama dengan model utama: bobot tahap 1, pembekuan blok CNN awal,
# campuran 50/50. Hanya titik awalnya yang berbeda (acak vs pra-latih).
# =============================================================================
baseline = SimpleCustomCRNN(num_classes, hidden_size=hidden_pembanding).to(base.device)
baseline.load_state_dict(torch.load(CKPT_DIR / "best_stage1_baseline_v6_6.pth",
                                    map_location=base.device,
                                    weights_only=True)["model_state"])
print("pembanding dimuat dari bobot tahap 1 (best_stage1_baseline_v6_6.pth)")

bekukan_blok_awal(baseline)
optimizer_tahap2_baseline = kelompok_parameter(
    baseline, cnn_lr=CONFIG["stage2_cnn_lr"], head_lr=CONFIG["stage2_head_lr"])

histori_baseline = latih(
    baseline, optimizer_tahap2_baseline, "baseline",
    CONFIG["quick_epochs"] if CONFIG["QUICK_TEST"] else CONFIG["stage2_epochs"],
    CONFIG["stage2_patience"], muat_campuran, arsip_histori,
)
gambar_kurva(histori_baseline, OUT_DIR / "curves_baseline_v6_6.png",
             "Tahap 2 - pembanding (campuran 50/50)")

parameter_pembanding = count_parameters(baseline)
print(f"parameter dilatih pada tahap 2 (pembanding): {parameter_pembanding:,}")
print(f"rasio kapasitas utama/pembanding: {parameter_utama / parameter_pembanding:.3f}x")
