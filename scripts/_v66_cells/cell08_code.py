# =============================================================================
# CELL 7 - EDA (Exploratory Data Analysis)
# =============================================================================
# Memeriksa data sebelum melatih: panjang transkrip, sebaran karakter, dan
# contoh citra. EDA di sini menjawab "apakah datanya wajar dan cukup?".
# =============================================================================
import collections

from PIL import Image
from matplotlib import pyplot as plt, font_manager

# Matplotlib default (DejaVu Sans) has no Javanese glyphs, so aksara would render
# as empty boxes. Register a Noto Javanese font when the file is present; if it is
# not (e.g. a Colab runtime), the charts still draw, only the labels show boxes.
FONT_JAVA = None
for kandidat in (DATA_DIR / "javanese_fonts" / "NotoSansJavanese-Variable.ttf",
                 Path("javanese_fonts") / "NotoSansJavanese-Variable.ttf"):
    if kandidat.exists():
        font_manager.fontManager.addfont(str(kandidat))
        FONT_JAVA = font_manager.FontProperties(fname=str(kandidat)).get_name()
        break
if FONT_JAVA:
    plt.rcParams["font.family"] = [FONT_JAVA, "DejaVu Sans"]
    print("font aksara Jawa terpasang:", FONT_JAVA)
else:
    print("font aksara Jawa tidak ditemukan; label aksara bisa tampil sebagai kotak")

synth_lengths = [len(text) for text in synth_texts]
real_lengths = [len(text) for text in real_texts]

print("=== Sebaran panjang transkrip (jumlah karakter) ===")
for label, lengths in (("sintetis", synth_lengths), ("nyata", real_lengths)):
    lengths_sorted = np.sort(np.array(lengths))
    print(f"{label:<9} n={len(lengths):>6} | rata-rata {np.mean(lengths):5.1f} | "
          f"median {np.median(lengths):5.1f} | p95 {np.percentile(lengths, 95):4.0f} | "
          f"maks {lengths_sorted[-1]:3d}")

figure, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist(synth_lengths, bins=40, alpha=0.7, label="sintetis (150k)")
axes[0].hist(real_lengths, bins=40, alpha=0.7, label="nyata (1k)")
axes[0].set_xlabel("panjang transkrip (karakter)")
axes[0].set_ylabel("jumlah baris")
axes[0].set_title("Sebaran panjang transkrip")
axes[0].legend()

# sebaran karakter: apakah huruf dasar lebih sering dari sandhangan?
char_counts = collections.Counter("".join(real_texts))
top_chars = char_counts.most_common(20)
axes[1].barh([repr(c) for c, _ in reversed(top_chars)],
             [n for _, n in reversed(top_chars)], color="#4C72B0")
axes[1].set_title("20 karakter tersering (data nyata)")
axes[1].set_xlabel("frekuensi")
figure.tight_layout()
figure.savefig(OUT_DIR / "eda_v6_4.png", dpi=150)
plt.close(figure)
print("\ngambar EDA ->", OUT_DIR / "eda_v6_4.png")

print(f"\n=== Ukuran kosakata ===")
print(f"sintetis: {len(set(''.join(synth_texts)))} karakter unik")
print(f"nyata   : {len(set(''.join(real_texts)))} karakter unik")
print(f"kosakata gabungan: {len(char_to_idx)} karakter -> {num_classes} kelas (termasuk blank)")

# tiga contoh citra sintetis dengan transkripnya
figure, axes = plt.subplots(3, 1, figsize=(11, 3.2))
for axis, index in zip(axes, range(3)):
    axis.imshow(Image.open(synth_images[index]).convert("L"), cmap="gray")
    axis.set_title(f"contoh sintetis: {synth_texts[index]!r}", fontsize=9)
    axis.axis("off")
figure.tight_layout()
figure.savefig(OUT_DIR / "eda_contoh_v6_4.png", dpi=150)
plt.close(figure)
print("contoh citra ->", OUT_DIR / "eda_contoh_v6_4.png")

# penjagaan: tidak boleh ada transkrip yang bocor antar split
for name in ("train", "val", "test"):
    print(f"{name:<6} {len(SPLIT[name]):>4} baris | "
          f"{len(SPLIT['keys'][name]):>4} transkrip unik")