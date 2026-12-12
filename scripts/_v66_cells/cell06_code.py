# =============================================================================
# CELL 5 - vocabulary, then the 75/10/15 split grouped by text
# =============================================================================
# Vocabulary: the same builder v3.3.1 called (v2 labels + every real text).
# Split: v3.3.1 shuffled *images*, which can put one transcription in both train
# and test. Here the unit is the unique transcription, so a text string lands in
# exactly one split. Deterministic: keys are sorted before the permutation.
# =============================================================================
char_to_idx, idx_to_char, num_classes = base.build_or_load_vocab(
    SYNTH_CSV, real_texts
)
print(f"vocab: {len(char_to_idx)} chars | {num_classes} classes "
      f"-> {base.VOCAB_SAVE_PATH}")

with open(CKPT_DIR / "vocab_v6_4.json", "w", encoding="utf-8") as file:
    json.dump(char_to_idx, file, ensure_ascii=False, indent=2)


def text_level_split(texts, manual_flags, train_frac, val_frac, seed):
    """Split line indices so that all lines sharing a transcription stay together."""
    groups: dict[str, list[int]] = {}
    for index, text in enumerate(texts):
        groups.setdefault(unicodedata.normalize("NFC", str(text)), []).append(index)

    keys = sorted(groups)                      # sorted -> order independent of dict
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))

    n_train = int(round(train_frac * len(keys)))
    n_val = int(round(val_frac * len(keys)))
    train_keys = [keys[i] for i in order[:n_train]]
    val_keys = [keys[i] for i in order[n_train:n_train + n_val]]
    test_keys = [keys[i] for i in order[n_train + n_val:]]

    def expand(group_keys):
        indices = sorted(i for key in group_keys for i in groups[key])
        return indices

    return {
        "train": expand(train_keys),
        "val": expand(val_keys),
        "test": expand(test_keys),
        "keys": {"train": train_keys, "val": val_keys, "test": test_keys},
    }


SPLIT = text_level_split(
    real_texts, manual_flags,
    CONFIG["train_frac"], CONFIG["val_frac"], CONFIG["seed"],
)

# --- pembagian data dikunci di satu berkas ------------------------------------
# Split didefinisikan pada HIMPUNAN transkrip unik yang diurutkan + seed tetap,
# bukan pada nomor baris. Urutan baris bisa berbeda antar mesin (Colab mengunduh
# NusaAksara sendiri), sedangkan himpunan transkripnya sama, jadi pembagiannya
# identik. Berkas di bawah ini yang menjadi acuan dan dipakai lagi oleh v6.5+.
SPLIT_FILE = DATA_DIR / "splits" / "split_v6_4.json"
SPLIT_RECORD = {
    "seed": CONFIG["seed"],
    "unit": "unique_transcription",
    "ratios": [CONFIG["train_frac"], CONFIG["val_frac"], CONFIG["test_frac"]],
    "counts": {name: len(SPLIT[name]) for name in ("train", "val", "test")},
    "indices": {name: SPLIT[name] for name in ("train", "val", "test")},
    "texts": {name: SPLIT["keys"][name] for name in ("train", "val", "test")},
}

if SPLIT_FILE.exists():
    SPLIT_BEKU = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    assert SPLIT_BEKU["seed"] == CONFIG["seed"], "seed split tidak sama dengan CONFIG"
    assert SPLIT_BEKU["counts"] == SPLIT_RECORD["counts"], (
        f"jumlah baris per split berbeda dari {SPLIT_FILE.name}: "
        f"{SPLIT_BEKU['counts']} vs {SPLIT_RECORD['counts']}")
    for name in ("train", "val", "test"):
        assert SPLIT_BEKU["texts"][name] == SPLIT["keys"][name], (
            f"split {name} berbeda dari {SPLIT_FILE.name}")
    print(f"split dimuat dan cocok dengan {SPLIT_FILE.relative_to(NB_ROOT)}")
else:
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(SPLIT_RECORD, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(f"split dibuat dan disimpan ke {SPLIT_FILE.relative_to(NB_ROOT)}")

# --- the split must be leak-free and reproducible ----------------------------
assert not (set(SPLIT["keys"]["train"]) & set(SPLIT["keys"]["val"]))
assert not (set(SPLIT["keys"]["train"]) & set(SPLIT["keys"]["test"]))
assert not (set(SPLIT["keys"]["val"]) & set(SPLIT["keys"]["test"]))
assert sorted(SPLIT["train"] + SPLIT["val"] + SPLIT["test"]) == list(range(len(real_texts)))

split_record = {
    "seed": CONFIG["seed"],
    "unit": "unique_transcription",
    "ratios": [CONFIG["train_frac"], CONFIG["val_frac"], CONFIG["test_frac"]],
    "counts": {name: len(SPLIT[name]) for name in ("train", "val", "test")},
    "indices": {name: SPLIT[name] for name in ("train", "val", "test")},
    "texts": {name: SPLIT["keys"][name] for name in ("train", "val", "test")},
}
with open(OUT_DIR / "split_v6_4.json", "w", encoding="utf-8") as file:
    json.dump(split_record, file, ensure_ascii=False, indent=2)

# The test indices are frozen here and must not be touched again until CELL 11.
with open(OUT_DIR / "test_indices_v6_4.json", "w", encoding="utf-8") as file:
    json.dump(SPLIT["test"], file)

for name in ("train", "val", "test"):
    subset = SPLIT[name]
    manual = sum(1 for i in subset if manual_flags[i])
    print(f"{name:<5} {len(subset):>4} lines | {len(SPLIT['keys'][name]):>4} unique texts "
          f"| manual {manual}, NusaAksara {len(subset) - manual}")
print("split ->", OUT_DIR / "split_v6_4.json")