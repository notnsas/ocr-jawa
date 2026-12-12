# =============================================================================
# CELL 13 - analisis kesalahan pada data VALIDASI
# =============================================================================
# Semua angka dan semua kalimat kesimpulan di sel ini DIHITUNG dari prediksi
# model pada split validasi. Tidak ada kesimpulan yang ditulis tangan: kalau
# datanya berubah, hasil ujinya ikut berubah, dan kalau tidak ada perbedaan
# yang signifikan, sel ini akan mengatakannya.
#
# Tiga lapis analisis:
#   1. metrik keseluruhan + selang kepercayaan bootstrap
#   2. uji hipotesis per kelompok properti teks (sandhangan, pangkon, angka,
#      panjang baris) memakai permutation test, karena CER per baris tidak
#      berdistribusi normal dan jumlah barisnya kecil
#   3. laju salah per kategori karakter + penggantian yang paling sering
#      terjadi, dihitung dari penjajaran (alignment) prediksi dan acuan
# =============================================================================
import collections
import difflib

HURUF_DASAR = set("ꦏꦐꦑꦒꦓꦔꦕꦖꦗꦘꦙꦚꦛꦜꦝꦞꦟꦠꦡꦢꦣꦤꦥꦦꦧꦨꦩꦪꦫꦬꦭꦮꦯꦰꦱꦲ")
SANDHANGAN = set("ꦴꦵꦶꦷꦸꦹꦺꦻꦼꦽꦾꦿ")     # diakritik vokal
PANGKON = set("꧀")                        # virama / penanda pasangan
ANGKA_PADA = set("ꦀꦁꦂꦃ꧇ꧏ꧐꧑꧒꧓꧔꧕꧖꧗꧘꧙꧊꧋꧌꧍")

NAMA_KATEGORI = ("huruf dasar", "sandhangan", "pangkon/pasangan",
                 "angka/pada", "spasi", "lain")


def kategori_char(char):
    if char in SANDHANGAN:
        return "sandhangan"
    if char in PANGKON:
        return "pangkon/pasangan"
    if char in ANGKA_PADA:
        return "angka/pada"
    if char == " ":
        return "spasi"
    if char in HURUF_DASAR:
        return "huruf dasar"
    return "lain"


def selang_bootstrap(nilai, rng, n_boot=2000, alpha=0.05):
    """Selang kepercayaan bootstrap untuk rata-rata (rng diberi seed: deterministik)."""
    nilai = np.asarray(nilai, dtype=float)
    if nilai.size == 0:
        return float("nan"), float("nan")
    contoh = nilai[rng.integers(0, nilai.size, size=(n_boot, nilai.size))]
    rata = contoh.mean(axis=1)
    return float(np.quantile(rata, alpha / 2)), float(np.quantile(rata, 1 - alpha / 2))


def uji_permutasi(grup_a, grup_b, rng, n_perm=5000):
    """Permutation test dua sisi untuk selisih rata-rata. Bebas asumsi distribusi."""
    a = np.asarray(grup_a, dtype=float)
    b = np.asarray(grup_b, dtype=float)
    if a.size < 3 or b.size < 3:
        return float("nan"), float("nan")
    beda = a.mean() - b.mean()
    gabungan = np.concatenate([a, b])
    n_a = a.size
    ekstrem = 0
    for _ in range(n_perm):
        rng.shuffle(gabungan)
        if abs(gabungan[:n_a].mean() - gabungan[n_a:].mean()) >= abs(beda):
            ekstrem += 1
    return float((ekstrem + 1) / (n_perm + 1)), float(beda)


def kalimat_uji(label, p_value, beda, n_a, n_b):
    """Kesimpulan kalimat tunggal yang dihasilkan dari angka uji, bukan ditulis tangan."""
    if not np.isfinite(p_value):
        return (f"   [{label}] tidak diuji: salah satu kelompok terlalu kecil "
                f"(n={n_a} vs {n_b}).")
    if p_value >= 0.05:
        return (f"   [{label}] tidak berbeda signifikan (selisih rata-rata CER "
                f"{beda:+.4f}, p={p_value:.4f}, n={n_a} vs {n_b}).")
    if beda > 0:
        return (f"   [{label}] LEBIH BURUK secara signifikan: rata-rata CER lebih "
                f"tinggi {beda:.4f} (p={p_value:.4f}, n={n_a} vs {n_b}).")
    return (f"   [{label}] LEBIH BAIK secara signifikan: rata-rata CER lebih "
            f"rendah {abs(beda):.4f} (p={p_value:.4f}, n={n_a} vs {n_b}).")


def laju_per_kategori(rows):
    """Laju salah per kategori karakter, dihitung dari penjajaran prediksi-acuan."""
    total = collections.Counter()
    salah = collections.Counter()
    for row in rows:
        penjajar = difflib.SequenceMatcher(None, row["pred"], row["truth"])
        for tag, i1, i2, j1, j2 in penjajar.get_opcodes():
            for char in row["truth"][j1:j2]:
                kategori = kategori_char(char)
                total[kategori] += 1
                if tag != "equal":
                    salah[kategori] += 1
    return {k: (salah[k], total[k], salah[k] / total[k] if total[k] else float("nan"))
            for k in NAMA_KATEGORI}


RINGKASAN_GALAT = {}


def analisis_val(model, nama, loader=None):
    """Cetak analisis kesalahan validasi yang seluruhnya dihitung dari prediksi."""
    hasil = evaluasi(model, loader or val_loader)
    rng = np.random.default_rng(7)
    rng_boot = np.random.default_rng(11)

    baris = []
    for index, prediction, truth in zip(SPLIT["val"], hasil["preds"], hasil["truths"]):
        pred_bersih, truth_bersih = bersihkan(prediction), bersihkan(truth)
        baris.append({
            "index": index,
            "pred": pred_bersih,
            "truth": truth_bersih,
            "cer": hitung_cer([pred_bersih], [truth_bersih]),
            "wer": hitung_wer([pred_bersih], [truth_bersih]),
            "benar": pred_bersih == truth_bersih,
            "sumber": real_source[index],
        })

    cer_per_baris = np.array([r["cer"] for r in baris])
    lo, hi = selang_bootstrap(cer_per_baris, rng_boot)
    median_panjang = float(np.median([len(r["truth"]) for r in baris]))

    print()
    print("=" * 78)
    print(f"ANALISIS KESALAHAN VALIDASI - {nama}")
    print("=" * 78)
    print(f"n baris          : {len(baris)}")
    print(f"CER              : {hasil['cer']:.4f}  (95% CI bootstrap {lo:.4f}-{hi:.4f})")
    print(f"WER              : {hasil['wer']:.4f}")
    print(f"baris benar total: {hasil['seq_acc']:.1%} "
          f"({sum(r['benar'] for r in baris)}/{len(baris)})")

    # --- 1. kelompok properti teks ------------------------------------------
    print()
    print("-- 1. Uji per kelompok properti teks (permutation test, alpha=0.05) --")
    kelompok = [
        ("mengandung sandhangan", lambda t: any(c in SANDHANGAN for c in t)),
        ("mengandung pangkon/pasangan", lambda t: any(c in PANGKON for c in t)),
        ("mengandung angka/pada", lambda t: any(c in ANGKA_PADA for c in t)),
        ("satu kata", lambda t: len(t.split()) == 1),
        ("baris panjang (> median)", lambda t: len(t) > median_panjang),
    ]
    ringkas_kelompok = {}
    for label, aturan in kelompok:
        masuk = [r["cer"] for r in baris if aturan(r["truth"])]
        luar = [r["cer"] for r in baris if not aturan(r["truth"])]
        p_value, beda = uji_permutasi(masuk, luar, rng)
        laju_masuk = float(np.mean(masuk)) if masuk else float("nan")
        laju_luar = float(np.mean(luar)) if luar else float("nan")
        print(f"   {label:<30} n={len(masuk):>3} (CER {laju_masuk:.4f}) "
              f"vs n={len(luar):>3} (CER {laju_luar:.4f})")
        print(kalimat_uji(label, p_value, beda, len(masuk), len(luar)))
        ringkas_kelompok[label] = {
            "n": len(masuk), "cer": laju_masuk, "cer_luar": laju_luar,
            "p": p_value, "beda": beda,
        }

    # --- 2. laju salah per kategori karakter --------------------------------
    print()
    print("-- 2. Laju salah per kategori karakter (dari penjajaran prediksi-acuan) --")
    laju = laju_per_kategori(baris)
    for kategori in NAMA_KATEGORI:
        salah, total, laju_salah = laju[kategori]
        if total == 0:
            continue
        print(f"   {kategori:<18} salah {salah:>4}/{total:<4} = {laju_salah:.1%}")
    terisi = [(k, v) for k, v in laju.items() if v[1] >= 5]
    if terisi:
        kategori_terburuk = max(terisi, key=lambda item: item[1][2])
        print(f"   -> laju salah tertinggi: {kategori_terburuk[0]} "
              f"({kategori_terburuk[1][2]:.1%} dari {kategori_terburuk[1][1]} karakter)")
    else:
        kategori_terburuk = (None, (0, 0, float("nan")))

    # --- 3. karakter tunggal dengan laju salah tertinggi --------------------
    per_char = collections.Counter()
    per_char_total = collections.Counter()
    for row in baris:
        penjajar = difflib.SequenceMatcher(None, row["pred"], row["truth"])
        for tag, i1, i2, j1, j2 in penjajar.get_opcodes():
            for char in row["truth"][j1:j2]:
                per_char_total[char] += 1
                if tag != "equal":
                    per_char[char] += 1
    calon = [(char, per_char[char] / per_char_total[char], per_char_total[char])
             for char in per_char_total if per_char_total[char] >= 5]
    calon.sort(key=lambda item: -item[1])
    print()
    print("-- 3. Karakter acuan yang paling sering salah (minimal 5 kemunculan) --")
    for char, laju_char, jumlah in calon[:8]:
        print(f"   {char!r}  salah {laju_char:.1%} dari {jumlah} kemunculan "
              f"({kategori_char(char)})")
    if not calon:
        print("   tidak ada karakter dengan 5 kemunculan atau lebih")

    # --- 4. penggantian tersering -------------------------------------------
    tukar = collections.Counter()
    for row in baris:
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                None, row["pred"], row["truth"]).get_opcodes():
            if tag == "equal":
                continue
            pred_cuplik = row["pred"][i1:i2] or "(kosong)"
            truth_cuplik = row["truth"][j1:j2] or "(kosong)"
            tukar[(pred_cuplik[:14], truth_cuplik[:14])] += 1
    print()
    print("-- 4. 10 penggantian tersering (prediksi -> seharusnya) --")
    for (prediction, truth), jumlah in tukar.most_common(10):
        print(f"   {prediction!r} -> {truth!r}  x{jumlah}")

    # --- 5. per sumber ------------------------------------------------------
    print()
    print("-- 5. Per sumber data --")
    ringkas_sumber = {}
    for sumber in ("nusa", "manual_v1", "manual_v2"):
        subset = [r for r in baris if r["sumber"] == sumber]
        if not subset:
            continue
        lo_s, hi_s = selang_bootstrap([r["cer"] for r in subset], rng_boot, n_boot=1000)
        cer_s = float(np.mean([r["cer"] for r in subset]))
        print(f"   {sumber:<10} n={len(subset):>3} | CER {cer_s:.4f} "
              f"(CI {lo_s:.4f}-{hi_s:.4f}) | WER "
              f"{np.mean([r['wer'] for r in subset]):.4f} | benar "
              f"{np.mean([r['benar'] for r in subset]):.1%}")
        ringkas_sumber[sumber] = {"n": len(subset), "cer": cer_s}

    # --- 6. baris terburuk --------------------------------------------------
    print()
    print("-- 6. 5 baris dengan CER tertinggi --")
    for row in sorted(baris, key=lambda item: -item["cer"])[:5]:
        print(f"   CER {row['cer']:.3f} | {row['sumber']} | #{row['index']}")
        print(f"     pred : {row['pred'][:56]!r}")
        print(f"     acuan: {row['truth'][:56]!r}")

    RINGKASAN_GALAT[nama] = {
        "cer": hasil["cer"], "wer": hasil["wer"], "seq_acc": hasil["seq_acc"],
        "ci": (lo, hi), "kelompok": ringkas_kelompok, "laju_kategori": laju,
        "kategori_terburuk": kategori_terburuk[0],
        "kategori_terburuk_laju": kategori_terburuk[1][2],
        "karakter_terburuk": calon[:3],
        "penggantian": tukar.most_common(5),
        "per_sumber": ringkas_sumber,
    }
    return baris, hasil


baris_baseline, val_baseline = analisis_val(baseline, "pembanding")

# model utama dimuat ulang dari checkpoint terbaiknya
main_eval = base.HubCRNN(num_classes=num_classes).to(base.device)
v33.configure_full_network(main_eval)
main_eval.load_state_dict(torch.load(CKPT_DIR / "best_main_v6_4.pth",
                                    map_location=base.device,
                                    weights_only=True)["model_state"])
baris_main, val_main = analisis_val(main_eval, "model utama")

pd_frame = pd.DataFrame(
    [{"model": "baseline", **r} for r in baris_baseline]
    + [{"model": "main", **r} for r in baris_main])
pd_frame.to_csv(OUT_DIR / "val_errors_v6_4.csv", index=False, encoding="utf-8-sig")
print()
print("detail kesalahan validasi ->", OUT_DIR / "val_errors_v6_4.csv")