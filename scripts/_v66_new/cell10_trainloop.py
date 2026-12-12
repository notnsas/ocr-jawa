# =============================================================================
# CELL 10 - loop pelatihan dua tahap
# =============================================================================
# Satu fungsi untuk kedua tahap. Bedanya bukan di loop, tapi di dua hal yang
# dikirim dari sel tahap: loader mana yang dipakai (`buat_loader`) dan parameter
# mana yang `requires_grad`. Model terbaik dipilih dari CER VALIDASI; data uji
# tidak pernah dibaca di sel ini.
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


def bekukan_blok_awal(model, bagian=None):
    """Bekukan bagian awal tumpukan CNN; sisanya (dan RNN + kepala) dilatih.

    `bagian` = fraksi blok CNN awal yang dibekukan. Tumpukan CNN dicari tanpa
    mengasumsikan nama: model utama menyimpan `crnn.model.cnn`, pembanding `cnn`.
    Kalau tumpukannya cuma satu wadah, isinya yang dihitung supaya pembekuan tetap
    terjadi pada blok, bukan pada seluruh backbone.
    """
    bagian = CONFIG["freeze_bagian"] if bagian is None else bagian
    tumpukan = list((model.crnn.model.cnn if hasattr(model, "crnn") else model.cnn)
                    .children())
    if len(tumpukan) < 3 and len(tumpukan) == 1:
        tumpukan = list(tumpukan[0].children())

    jumlah_beku = int(round(len(tumpukan) * bagian))
    for posisi, blok in enumerate(tumpukan):
        dilatih = posisi >= jumlah_beku
        for parameter in blok.parameters():
            parameter.requires_grad = dilatih

    beku = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    aktif = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"pembekuan: {len(tumpukan)} blok CNN, {jumlah_beku} blok awal dibekukan "
          f"({bagian:.0%}) -> beku {beku:,} parameter, dilatih {aktif:,} parameter")
    print("  blok: " + " ".join(
        f"{i}:{'beku' if i < jumlah_beku else 'latih'}"
        for i in range(len(tumpukan))))
    return beku, aktif


def kelompok_parameter(model, cnn_lr, head_lr):
    """LR diferensial: CNN sisa dan kepala (RNN + linear) dipisah."""
    cnn_params, head_params = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("cnn.") or ".cnn." in name:
            cnn_params.append(parameter)
        else:
            head_params.append(parameter)
    groups = []
    if cnn_params:
        groups.append({"params": cnn_params, "lr": cnn_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    print(f"optimizer: {len(cnn_params)} tensor CNN (lr {cnn_lr:g}) + "
          f"{len(head_params)} tensor kepala (lr {head_lr:g})")
    return torch.optim.AdamW(groups, weight_decay=CONFIG["weight_decay"])


def latih(model, optimizer, tag, epochs, patience, buat_loader, arsip=None):
    """Latih satu tahap. `buat_loader(epok)` dipanggil ulang tiap epok.

    Mengembalikan history; checkpoint `best_{tag}_v6_6.pth` dan
    `latest_{tag}_v6_6.pth` ditulis ke CKPT_DIR sehingga run bisa dilanjutkan.
    """
    arsip = arsip if arsip is not None else {}
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=CONFIG["scheduler_factor"],
        patience=CONFIG["scheduler_patience"], threshold=0.001,
        min_lr=CONFIG["min_lr"],
    )
    best_path = CKPT_DIR / f"best_{tag}_v6_6.pth"
    last_path = CKPT_DIR / f"latest_{tag}_v6_6.pth"
    history = {"train_loss": [], "val_loss": [], "val_cer": [], "val_wer": [],
               "val_seq_acc": [], "baris_per_epok": []}
    best_cer, sabar, mulai_epok = float("inf"), 0, 1

    if last_path.exists():
        lanjut = torch.load(last_path, map_location=base.device, weights_only=False)
        model.load_state_dict(lanjut["model_state"])
        if "optimizer_state" in lanjut:
            try:
                optimizer.load_state_dict(lanjut["optimizer_state"])
            except ValueError:
                print("  state optimizer tidak cocok, mulai dengan optimizer baru")
        best_cer = lanjut.get("val_cer", best_cer)
        sabar = lanjut.get("sabar", 0)
        mulai_epok = lanjut.get("epoch", 0) + 1
        print(f"melanjutkan {tag} dari epok {mulai_epok} "
              f"(CER validasi terbaik {best_cer:.4f})")

    mulai = time.time()
    for epoch in range(mulai_epok, epochs + 1):
        loader = buat_loader(epoch)
        model.train()
        berjalan, batches = 0.0, 0
        for images, flat_targets, target_lengths in ProgressLoader(
                loader, tag=f"{tag} e{epoch}"):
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

            # Loss tak hingga muncul bila target lebih panjang dari jumlah frame;
            # batch itu dilewati, bukan menghentikan pelatihan.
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
        history["baris_per_epok"].append(len(loader.dataset))

        print(f"EPOK {epoch}/{epochs} | train_loss {train_loss:.4f} | "
              f"val_loss {val['loss']:.4f} | val_CER {val['cer']:.4f} | "
              f"val_WER {val['wer']:.4f} | seq_acc {val['seq_acc']:6.1%} | "
              f"lr {optimizer.param_groups[-1]['lr']:.2e} | "
              f"{(time.time() - mulai) / 60:.1f} menit", flush=True)

        if val["cer"] < best_cer - 1e-4:
            best_cer, sabar = val["cer"], 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "val_cer": val["cer"], "val_wer": val["wer"],
                        "config": {k: v for k, v in CONFIG.items()
                                   if not k.startswith("quick_")}},
                       best_path)
            print(f"  -> CER validasi terbaik {best_cer:.4f} (disimpan)")
        else:
            sabar += 1

        torch.save({"model_state": model.state_dict(), "epoch": epoch,
                    "val_cer": val["cer"], "sabar": sabar,
                    "optimizer_state": optimizer.state_dict()}, last_path)
        arsip[tag] = history
        (OUT_DIR / "history_v6_6.json").write_text(
            json.dumps(arsip, indent=2), encoding="utf-8")

        if sabar >= patience:
            print(f"berhenti awal: {sabar} epok tanpa perbaikan")
            break

    return history


def gambar_kurva(history, path, judul):
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    epok = list(range(1, len(history["train_loss"]) + 1))
    axes[0].plot(epok, history["train_loss"], label="latih")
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
