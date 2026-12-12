# =============================================================================
# CELL 12 - latih model utama (PARSeq pra-latih)
# =============================================================================
# Dibangun setelah pembanding selesai supaya hanya satu model di VRAM.
# =============================================================================
main_model, main_optimizer = build_main()

resume_path = CKPT_DIR / "latest_main_v6_4.pth"
if resume_path.exists() and not CONFIG["QUICK_TEST"]:
    resume = torch.load(resume_path, map_location=base.device, weights_only=True)
    main_model.load_state_dict(resume["model_state"])
    print(f"melanjutkan model utama dari epok {resume['epoch'] + 1}")
else:
    print("model utama mulai dari bobot pra-latih PARSeq")

# Kapasitas kedua model dicatat di sini supaya perbandingannya eksplisit:
# selisih parameter ikut menjelaskan sebagian keunggulan model pra-latih.
parameter_pembanding = count_parameters(baseline)
parameter_utama = count_parameters(main_model)
print(f"kapasitas: pembanding {parameter_pembanding:,} parameter vs utama "
      f"{parameter_utama:,} parameter (rasio {parameter_utama / parameter_pembanding:.2f}x)")

arsip_histori = json.loads((OUT_DIR / "history_v6_4.json").read_text(
    encoding="utf-8")) if (OUT_DIR / "history_v6_4.json").exists() else {}
histori_main = latih(main_model, main_optimizer, "main",
                     run_epochs, CONFIG["early_stop_patience"], arsip_histori)
gambar_kurva(histori_main, OUT_DIR / "curves_main_v6_4.png", "Model utama")

import gc
del main_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()