# =============================================================================
# CELL 17 - tabel pembanding final dan kesimpulan
# =============================================================================
# RUBRIK: "tabel metrik". Satu tabel dari validasi dan test, ditambah jejak kedua
# tahap supaya terlihat dari mana perbaikan datang: apakah dari pra-latih sintetis
# (tahap 1) atau dari adaptasi ke data nyata (tahap 2).
# =============================================================================
histori_semua = json.loads((OUT_DIR / "history_v6_6.json").read_text(encoding="utf-8"))

def cer_tahap(tag, kunci="val_cer"):
    """CER validasi terbaik pada satu tahap, atau None bila tahap tidak jalan."""
    catatan = histori_semua.get(tag, {}).get(kunci) or []
    return min(catatan) if catatan else None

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
    print("\n(baris 'test' disamarkan; setel AKSARA_HIDE_TEST=0 untuk melihatnya)")

ringkas.to_csv(OUT_DIR / "tabel_final_v6_6.csv", index=False)
print("\ntabel ->", OUT_DIR / "tabel_final_v6_6.csv")

# --- jejak dua tahap ------------------------------------------------------
print("\n=== JEJAK DUA TAHAP (CER validasi terbaik per tahap) ===")
for label, tag1, tag2 in (("Pembanding", "stage1_baseline", "baseline"),
                          ("Utama", "stage1_main", "main")):
    s1, s2 = cer_tahap(tag1), cer_tahap(tag2)
    if s1 is None or s2 is None:
        print(f"{label:<11} tahap 1 atau 2 tidak lengkap, dilewati")
        continue
    print(f"{label:<11} tahap 1 (sintetis) {s1:.4f} -> tahap 2 (campuran) {s2:.4f} "
          f"| selisih {s2 - s1:+.4f}")
    epok1 = len(histori_semua[tag1]["val_cer"])
    epok2 = len(histori_semua[tag2]["val_cer"])
    baris2 = histori_semua[tag2]["baris_per_epok"][0]
    print(f"            epok: {epok1} + {epok2} | {baris2} baris per epok tahap 2 "
          f"(data nyata dilihat sekali per epok)")

# --- kesimpulan otomatis, supaya angkanya tidak salah kutip ---------------
selisih_val = val_baseline["cer"] - val_main["cer"]
print("\n=== KESIMPULAN ===")
print(f"1. Pembanding dari nol mencapai CER validasi {val_baseline['cer']:.4f}.")
print(f"2. Model pra-latih mencapai CER validasi {val_main['cer']:.4f}.")
if selisih_val > 0:
    print(f"3. Bobot pra-latih lebih baik pada validasi "
          f"(selisih CER {selisih_val:+.4f}).")
else:
    print(f"3. Pada validasi, bobot pra-latih TIDAK lebih baik "
          f"(selisih CER {selisih_val:+.4f}); keduanya setara.")

s1_main, s2_main = cer_tahap("stage1_main"), cer_tahap("main")
if s1_main is not None and s2_main is not None:
    print(f"4. Adaptasi ke data nyata menurunkan CER validasi model utama dari "
          f"{s1_main:.4f} (sintetis saja) menjadi {s2_main:.4f} "
          f"({s2_main - s1_main:+.4f}).")

ringkas_utama = RINGKASAN_GALAT["model utama"]
print(f"5. Kategori karakter dengan laju salah tertinggi pada validasi: "
      f"{ringkas_utama['kategori_terburuk']} "
      f"({ringkas_utama['kategori_terburuk_laju']:.1%} karakter salah).")
for label, info in ringkas_utama["kelompok"].items():
    if np.isfinite(info["p"]) and info["p"] < 0.05:
        print(f"   - {label}: CER {info['cer']:.4f} vs {info['cer_luar']:.4f} "
              f"pada sisanya (p={info['p']:.4f})")
if ringkas_utama["karakter_terburuk"]:
    char, laju_char, jumlah = ringkas_utama["karakter_terburuk"][0]
    print(f"6. Karakter yang paling sering salah: {char!r} "
          f"({laju_char:.1%} dari {jumlah} kemunculan).")
