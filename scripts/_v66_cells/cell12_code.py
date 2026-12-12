# =============================================================================
# CELL 11 - latih pembanding (dari nol)
# =============================================================================
run_epochs = CONFIG["quick_epochs"] if CONFIG["QUICK_TEST"] else CONFIG["max_epochs"]
baseline, baseline_optimizer = build_baseline()

resume_path = CKPT_DIR / "latest_baseline_v6_4.pth"
if resume_path.exists() and not CONFIG["QUICK_TEST"]:
    resume = torch.load(resume_path, map_location=base.device, weights_only=True)
    baseline.load_state_dict(resume["model_state"])
    print(f"melanjutkan pembanding dari epok {resume['epoch'] + 1}")
    arsip_histori = json.loads((OUT_DIR / "history_v6_4.json").read_text(
        encoding="utf-8")) if (OUT_DIR / "history_v6_4.json").exists() else {}
else:
    print("pembanding mulai dari nol")
    arsip_histori = {}

histori_baseline = latih(baseline, baseline_optimizer, "baseline",
                         run_epochs, CONFIG["early_stop_patience"], arsip_histori)
gambar_kurva(histori_baseline, OUT_DIR / "curves_baseline_v6_4.png", "Pembanding")