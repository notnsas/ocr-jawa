# =============================================================================
# CELL 15 - EVALUASI DATA UJI (TERKUNCI, disentuh satu kali)
# =============================================================================
# Sel ini satu-satunya yang menyentuh data uji, dan dijalankan sekali di akhir.
# Angka uji hanya disamarkan pada eksekusi headless (log yang dipantau lewat
# `tail`), supaya keputusan pemodelan tidak dipengaruhi data uji. Saat notebook
# dibuka di Colab/Jupyter, variabel lingkungan itu tidak ada sehingga angkanya
# tampil penuh -- satu notebook, dua perilaku tampilan, hasil hitungnya sama.
# =============================================================================
TAMPILKAN_HASIL_TEST = os.environ.get("AKSARA_HIDE_TEST", "0") != "1"

test_baseline = evaluasi(baseline, test_loader)

test_main_model = base.HubCRNN(num_classes=num_classes).to(base.device)
v33.configure_full_network(test_main_model)
test_main_model.load_state_dict(torch.load(CKPT_DIR / "best_main_v6_4.pth",
                                          map_location=base.device,
                                          weights_only=True)["model_state"])
test_main = evaluasi(test_main_model, test_loader)

TABEL_HASIL = pd.DataFrame([
    {"model": "Pembanding (dari nol)", "n": len(test_baseline["truths"]),
     "CER": test_baseline["cer"], "WER": test_baseline["wer"],
     "char_acc": 1 - test_baseline["cer"], "seq_acc": test_baseline["seq_acc"]},
    {"model": "Utama (PARSeq pra-latih)", "n": len(test_main["truths"]),
     "CER": test_main["cer"], "WER": test_main["wer"],
     "char_acc": 1 - test_main["cer"], "seq_acc": test_main["seq_acc"]},
])

pd.DataFrame([
    {"model": "baseline", "index": index, "sumber": real_source[index],
     "pred": prediction, "truth": truth}
    for index, prediction, truth in zip(SPLIT["test"], test_baseline["preds"],
                                        test_baseline["truths"])
] + [
    {"model": "main", "index": index, "sumber": real_source[index],
     "pred": prediction, "truth": truth}
    for index, prediction, truth in zip(SPLIT["test"], test_main["preds"],
                                        test_main["truths"])
]).to_csv(OUT_DIR / "test_results_v6_4.csv", index=False, encoding="utf-8-sig")
TABEL_HASIL.to_csv(OUT_DIR / "metrics_v6_4.csv", index=False)

print("=" * 66)
print(f"HASIL DATA UJI (n={len(test_main['truths'])} baris, terkunci)")
print("=" * 66)
print()

# catatan: format angka disamarkan bila TAMPILKAN_HASIL_TEST = False
def tampil(nilai, format_angka="{:.4f}"):
    return format_angka.format(nilai) if TAMPILKAN_HASIL_TEST else "**.** (disamarkan)"

for nama, hasil in (("Pembanding (dari nol)", test_baseline),
                    ("Utama (PARSeq pra-latih)", test_main)):
    print(f"{nama:<26} CER {tampil(hasil['cer'])} | WER {tampil(hasil['wer'])} | "
          f"seq_acc {tampil(hasil['seq_acc'], '{:.1%}')}")

if not TAMPILKAN_HASIL_TEST:
    print("\nAngka di atas disamarkan karena sel ini dijalankan headless")
    print("(variabel lingkungan AKSARA_HIDE_TEST=1), supaya hasil uji tidak")
    print("memengaruhi keputusan pemodelan saat log dipantau. Buka notebook ini")
    print("di Colab/Jupyter lalu jalankan sel ini lagi tanpa melatih ulang untuk")
    print("melihat angkanya.")
    print(f"\nAngka lengkap tersimpan di file, bukan di layar:")
    print("  ", OUT_DIR / "metrics_v6_4.csv")
else:
    print()
    print(TABEL_HASIL.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nartefak di:", OUT_DIR)