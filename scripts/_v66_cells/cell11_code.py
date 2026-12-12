# =============================================================================
# CELL 10 - loop pelatihan (cetak CER dan WER tiap epok)
# =============================================================================
# Model terbaik dipilih berdasarkan CER pada data VALIDASI. Data test tidak
# pernah dilihat di sel ini.
# =============================================================================
import time

from matplotlib import pyplot as plt


class ProgressLoader:
    """Satu baris kemajuan tiap `every` batch (pengganti tqdm agar log rapi)."""

    def __init__(self, loader, tag="", every=200):
        self.loader, self.tag, self.every = loader, tag, every

    def __iter__(self):
        total = len(self.loader)
        mulai = time.time()
        for index, batch in enumerate(self.loader, 1):
            yield batch
            if index % self.every == 0 or index == total:
                lewat = time.time() - mulai
                rate = index / lewat if lewat else 0
                sisa = (total - index) / rate / 60 if rate else 0
                print(f"  {self.tag} {index}/{total} | {rate:.2f} langkah/detik | "
                      f"{lewat / 60:.1f} menit | sisa ~{sisa:.0f} menit", flush=True)

    def __len__(self):
        return len(self.loader)


def latih(model, optimizer, tag, epochs, patience, arsip=None):
    """ReduceLROnPlateau + berhenti awal pada CER validasi. Test tidak disentuh."""
    arsip = arsip if arsip is not None else {}
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=CONFIG["scheduler_factor"],
        patience=CONFIG["scheduler_patience"], threshold=0.001,
        min_lr=CONFIG["min_lr"],
    )
    best_path = CKPT_DIR / f"best_{tag}_v6_4.pth"
    last_path = CKPT_DIR / f"latest_{tag}_v6_4.pth"
    history = {"train_loss": [], "val_loss": [], "val_cer": [], "val_wer": [],
               "val_seq_acc": []}
    best_cer, sabar = float("inf"), 0
    mulai = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        berjalan, batches = 0.0, 0
        for images, flat_targets, target_lengths in ProgressLoader(
                mixed_loader, tag=f"{tag} e{epoch}"):
            images = images.to(base.device)
            flat = flat_targets.to(base.device)
            lengths = target_lengths.to(base.device)

            optimizer.zero_grad()
            with base.autocast_context():
                logits = model(images)
                permuted = logits.permute(1, 0, 2)
                input_lengths = torch.full((images.shape[0],), permuted.shape[0],
                                           dtype=torch.long, device=base.device)
                loss = base.loss_fn(permuted.float(), flat, input_lengths, lengths)

            # loss tak hingga terjadi bila panjang acuan melebihi panjang frame
            # keluaran; baris itu dilewati, bukan menghentikan pelatihan.
            if not torch.isfinite(loss):
                print("  melewati batch dengan loss tak hingga", flush=True)
                continue

            base.grad_scaler.scale(loss).backward()
            base.grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            base.grad_scaler.step(optimizer)
            base.grad_scaler.update()

            berjalan += loss.item()
            batches += 1

        train_loss = berjalan / max(batches, 1)
        val = evaluasi(model, val_loader)
        scheduler.step(val["cer"])

        for key, value in (("train_loss", train_loss), ("val_loss", val["loss"]),
                           ("val_cer", val["cer"]), ("val_wer", val["wer"]),
                           ("val_seq_acc", val["seq_acc"])):
            history[key].append(value)

        print(f"EPOK {epoch}/{epochs} | train_loss {train_loss:.4f} | "
              f"val_loss {val['loss']:.4f} | val_CER {val['cer']:.4f} | "
              f"val_WER {val['wer']:.4f} | seq_acc {val['seq_acc']:6.1%} | "
              f"lr {optimizer.param_groups[0]['lr']:.2e} | "
              f"{(time.time() - mulai) / 60:.1f} menit", flush=True)

        if val["cer"] < best_cer - 1e-4:
            best_cer, sabar = val["cer"], 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "val_cer": val["cer"], "val_wer": val["wer"],
                        "config": CONFIG}, best_path)
            print(f"  -> CER validasi terbaik {best_cer:.4f} (disimpan)")
        else:
            sabar += 1
            if sabar >= patience:
                print(f"berhenti awal: {sabar} epok tanpa perbaikan")
                break

        torch.save({"model_state": model.state_dict(), "epoch": epoch,
                    "val_cer": val["cer"], "config": CONFIG}, last_path)

    arsip[tag] = history
    with open(OUT_DIR / "history_v6_4.json", "w", encoding="utf-8") as file:
        json.dump(arsip, file, indent=2)
    return history


def gambar_kurva(history, path, judul):
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    epok = list(range(1, len(history["train_loss"]) + 1))
    axes[0].plot(epok, history["train_loss"], label="latih (campuran)")
    axes[0].plot(epok, history["val_loss"], "--", label="validasi")
    axes[0].set_title(f"{judul} - loss CTC")
    axes[1].plot(epok, history["val_cer"], label="CER validasi")
    axes[1].plot(epok, history["val_wer"], "--", label="WER validasi")
    axes[1].set_title(f"{judul} - CER dan WER validasi")
    for axis in axes:
        axis.set_xlabel("epok")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print("kurva ->", path)