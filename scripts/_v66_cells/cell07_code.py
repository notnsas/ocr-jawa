# =============================================================================
# CELL 6 - loaders (real oversampled to CONFIG['real_ratio_target'])
# =============================================================================
# v3.3.1 tiled the real training set so that a fraction `real_ratio` of every
# mixed epoch is real; with ~1k real against 150k synthetic the other choice is
# that real data is <1% of the epoch and effectively ignored.
# =============================================================================
real_train_images = [real_images[i] for i in SPLIT["train"]]
real_train_texts = [real_texts[i] for i in SPLIT["train"]]
val_images = [real_images[i] for i in SPLIT["val"]]
val_texts = [real_texts[i] for i in SPLIT["val"]]
test_images = [real_images[i] for i in SPLIT["test"]]
test_texts = [real_texts[i] for i in SPLIT["test"]]

synth_n = len(synth_images)
if CONFIG["synth_in_train"] < 1.0:
    keep = int(CONFIG["synth_in_train"] * synth_n)
    synth_images, synth_texts = synth_images[:keep], synth_texts[:keep]

if CONFIG["QUICK_TEST"]:
    synth_images = synth_images[:CONFIG["quick_synth"]]
    synth_texts = synth_texts[:CONFIG["quick_synth"]]
    real_train_images = real_train_images[:CONFIG["quick_real"]]
    real_train_texts = real_train_texts[:CONFIG["quick_real"]]

real_repeat = v33.compute_real_repeat(
    len(synth_images), len(real_train_images), CONFIG["real_ratio_target"]
)
real_rep_images = real_train_images * real_repeat
real_rep_texts = real_train_texts * real_repeat
epoch_total = len(synth_images) + len(real_rep_images)
print(f"mixed epoch: synth={len(synth_images)} + real={len(real_rep_images)} "
      f"(base {len(real_train_images)} x{real_repeat}) = {epoch_total} | "
      f"effective real ratio={len(real_rep_images) / epoch_total:.3f} "
      f"(target {CONFIG['real_ratio_target']:.3f})")

mixed_loader = v33.make_mixed_loader(
    synth_images, synth_texts, real_rep_images, real_rep_texts,
    char_to_idx, CONFIG["batch_size"],
)
val_loader = v33.make_loader(
    val_images, val_texts, char_to_idx, CONFIG["batch_size"], apply_aug=False,
)
test_loader = v33.make_loader(
    test_images, test_texts, char_to_idx, CONFIG["batch_size"], apply_aug=False,
)
def parallelise(loader, workers):
    """Re-wrap a loader so loading overlaps the GPU; the sampler is preserved."""
    if workers <= 0:
        return loader
    return torch.utils.data.DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        shuffle=isinstance(loader.sampler, torch.utils.data.RandomSampler),
        collate_fn=base.collate_fn,
        num_workers=workers,
        # pin_memory stalls the loader on this Windows box (measured 1.6 s/step
        # with it on vs 0.013 s of fetch with it off); the pageable copy is cheap.
        pin_memory=False,
        persistent_workers=True,
        prefetch_factor=CONFIG["prefetch_factor"],
    )


WORKERS = CONFIG["num_workers"]
if WORKERS:
    mixed_loader = parallelise(mixed_loader, WORKERS)
    val_loader = parallelise(val_loader, WORKERS)
    test_loader = parallelise(test_loader, WORKERS)

print(f"steps/epoch: {len(mixed_loader)} | val batches: {len(val_loader)} | "
      f"test batches: {len(test_loader)} | loader workers: {WORKERS}")