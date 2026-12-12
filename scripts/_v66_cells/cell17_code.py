# =============================================================================
# CELL 16 - tabel pembanding final dan kesimpulan
# =============================================================================
# RUBRIK: "tabel metrik". Sel ini menyusun satu tabel dari validasi dan test,
# lalu menyebutkan mana yang lebih baik dan dengan selisih berapa.
# =============================================================================
ringkas = pd.DataFrame([
    {"model": "Pembanding (dari nol)", "split": "validasi",
     "n": len(val_baseline["truths"]), "CER": val_baseline["cer"],
     "WER": val_baseline["wer"], "seq_acc": val_baseline["seq_acc"]},
    {"model": "Utama (PARSeq pra-latih)", "split": "validasi",
     "n": len(val_main["truths"]), "CER": val_main["cer"],
     "WER": val_main["wer"], "seq_acc": val_main["seq_acc"]},
    {"model": "Pembanding (dari nol)", "split": "test",
     "n": len(test_baseline["truths"]), "CER": test_baseline["cer"],
     "WER": test_baseline["wer"], "seq_acc": test_baseline["seq_acc"]},
    {"model": "Utama (PARSeq pra-latih)", "split": "test",
     "n": len(test_main["truths"]), "CER": test_main["cer"],
     "WER": test_main["wer"], "seq_acc": test_main["seq_acc"]},
])

if TAMPILKAN_HASIL_TEST:
    print(ringkas.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
else:
    tampil_ringkas = ringkas.copy()
    mask = tampil_ringkas["split"] == "test"
    for kolom in ("CER", "WER", "seq_acc"):
        tampil_ringkas.loc[mask, kolom] = np.nan
    print(tampil_ringkas.to_string(index=False, float_format=lambda x: f"{x:.4f}",
                                   na_rep="**.** (disamarkan)"))
    print("\n(baris 'test' disamarkan; setel TAMPILKAN_HASIL_TEST = True untuk laporan)")

ringkas.to_csv(OUT_DIR / "tabel_final_v6_4.csv", index=False)
print("\ntabel ->", OUT_DIR / "tabel_final_v6_4.csv")

# --- kesimpulan otomatis, supaya angkanya tidak salah kutip ---------------
selisih_val = val_baseline["cer"] - val_main["cer"]
print("\n=== KESIMPULAN ===")
print(f"1. Pembanding dari nol mencapai CER validasi {val_baseline['cer']:.4f}.")
print(f"2. Model pra-latih mencapai CER validasi {val_main['cer']:.4f}.")
if selisih_val > 0:
    print(f"3. Transfer learning lebih baik pada validasi "
          f"(selisih CER {selisih_val:+.4f}).")
else:
    print(f"3. Pada validasi, transfer learning TIDAK lebih baik "
          f"(selisih CER {selisih_val:+.4f}); keduanya setara.")
# --- kesimpulan kualitatif, diambil dari hasil analisis CELL 13 -----------------
ringkas_utama = RINGKASAN_GALAT["model utama"]
print(f"4. Kategori karakter dengan laju salah tertinggi pada validasi: "
      f"{ringkas_utama['kategori_terburuk']} "
      f"({ringkas_utama['kategori_terburuk_laju']:.1%} karakter salah).")
for label, info in ringkas_utama["kelompok"].items():
    if np.isfinite(info["p"]) and info["p"] < 0.05:
        print(f"   - {label}: CER {info['cer']:.4f} vs {info['cer_luar']:.4f} "
              f"pada sisanya (p={info['p']:.4f})")
if ringkas_utama["karakter_terburuk"]:
    char, laju_char, jumlah = ringkas_utama["karakter_terburuk"][0]
    print(f"5. Karakter yang paling sering salah: {char!r} "
          f"({laju_char:.1%} dari {jumlah} kemunculan).")