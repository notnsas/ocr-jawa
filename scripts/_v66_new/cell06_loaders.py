# =============================================================================
# CELL 6 - loader dua tahap
# =============================================================================
# Tahap 1 (pra-latih) hanya data sintetis: tiap epok mengambil
# `stage1_synth_per_epoch` baris acak, bukan 150 ribu baris sekaligus, supaya satu
# epok tetap selesai dalam hitungan menit.
#
# Tahap 2 (adaptasi ke data nyata) memakai campuran 50/50: SEMUA baris nyata
# dilatih tepat SATU kali per epok (978 baris), ditambah `stage2_synth_per_epoch`
# baris sintetis acak. v6.4 menggandakan data nyata ~103x per epok
# (real_ratio_target 0.40 terhadap 150 ribu baris sintetis); penggandaan itulah
# yang membuat encoder menghafal tekstur latar nyata dalam beberapa epok.
#
# Baris sintetis disubsampel ulang tiap epok dengan seed berbeda, jadi dalam
# beberapa epok model tetap melihat sebagian besar kosakata sintetis dan karakter
# langka (aksara murda, pasangan jarang) tidak hilang dari gradien.
# =============================================================================
real_train_images = [real_images[i] for i in SPLIT["train"]]
real_train_texts = [real_texts[i] for i in SPLIT["train"]]
val_images = [real_images[i] for i in SPLIT["val"]]
val_texts = [real_texts[i] for i in SPLIT["val"]]
test_images = [real_images[i] for i in SPLIT["test"]]
test_texts = [real_texts[i] for i in SPLIT["test"]]

if CONFIG["synth_in_train"] < 1.0:
    keep = int(CONFIG["synth_in_train"] * len(synth_images))
    synth_images, synth_texts = synth_images[:keep], synth_texts[:keep]

if CONFIG["QUICK_TEST"]:
    synth_images = synth_images[:CONFIG["quick_synth"]]
    synth_texts = synth_texts[:CONFIG["quick_synth"]]
    real_train_images = real_train_images[:CONFIG["quick_real"]]
    real_train_texts = real_train_texts[:CONFIG["quick_real"]]

print(f"latih nyata: {len(real_train_images)} baris | sintetis tersedia: "
      f"{len(synth_images)} baris")


def _ambil(daftar, jumlah, seed):
    """Ambil `jumlah` indeks acak tanpa pengembalian, deterministik per epok."""
    if jumlah >= len(daftar):
        return list(range(len(daftar)))
    return np.random.default_rng(seed).choice(len(daftar), size=jumlah,
                                              replace=False).tolist()


def muat_sintetis(epok, tag="tahap1"):
    """Loader tahap 1: potongan acak data sintetis untuk epok ini."""
    jumlah = CONFIG["stage1_synth_per_epoch"]
    if CONFIG["QUICK_TEST"]:
        jumlah = min(jumlah, len(synth_images))
    idx = _ambil(synth_images, jumlah, CONFIG["seed"] + 1000 * epok)
    dataset = v33.make_dataset(
        [synth_images[i] for i in idx], [synth_texts[i] for i in idx],
        char_to_idx, True, v33.PADDED_SYNTH_TRANSFORM,
    )
    return torch.utils.data.DataLoader(
        dataset, batch_size=CONFIG["batch_size"], shuffle=True,
        collate_fn=base.collate_fn, pin_memory=False, num_workers=0,
    )


def muat_campuran(epok):
    """Loader tahap 2: semua baris nyata (sekali) + subsampel acak sintetis."""
    jumlah = CONFIG["stage2_synth_per_epoch"]
    if CONFIG["QUICK_TEST"]:
        jumlah = min(jumlah, len(synth_images))
    idx = _ambil(synth_images, jumlah, CONFIG["seed"] + 7 * epok + 13)
    return v33.make_mixed_loader(
        [synth_images[i] for i in idx], [synth_texts[i] for i in idx],
        real_train_images, real_train_texts, char_to_idx, CONFIG["batch_size"],
    )


val_loader = v33.make_loader(val_images, val_texts, char_to_idx,
                             CONFIG["batch_size"], apply_aug=False)
test_loader = v33.make_loader(test_images, test_texts, char_to_idx,
                              CONFIG["batch_size"], apply_aug=False)

_contoh_tahap2 = muat_campuran(1)
print(f"tahap 1: {CONFIG['stage1_synth_per_epoch']} baris sintetis/epok")
print(f"tahap 2: {CONFIG['stage2_synth_per_epoch']} sintetis + "
      f"{len(real_train_images)} nyata = "
      f"{CONFIG['stage2_synth_per_epoch'] + len(real_train_images)} baris/epok "
      f"({len(_contoh_tahap2)} batch) | rasio nyata "
      f"{len(real_train_images) / max(len(_contoh_tahap2.dataset), 1):.3f}")
print(f"val: {len(val_images)} baris | test: {len(test_images)} baris (tidak dibuka di sel ini)")
del _contoh_tahap2
