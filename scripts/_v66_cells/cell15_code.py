# =============================================================================
# CELL 14 - contoh visual: citra asli + acuan + prediksi kedua model
# =============================================================================
# RUBRIK: "analisis kesalahan pada contoh nyata". Sel ini menampilkan citra
# baris yang benar-benar dipakai model, bukan sekadar angka.
# =============================================================================
from PIL import Image

jumlah = len(baris_main)
urutan = (sorted(range(jumlah), key=lambda i: -baris_main[i]["cer"])[:3]
          + sorted(range(jumlah), key=lambda i: baris_main[i]["cer"])[:3])

gambar_contoh, sumbu = plt.subplots(len(urutan), 1, figsize=(13, 1.5 * len(urutan)))
for sumbu_satu, posisi in zip(np.atleast_1d(sumbu), urutan):
    index_asli = SPLIT["val"][posisi]
    gambar = Image.open(real_images[index_asli]).convert("L")
    sumbu_satu.imshow(np.asarray(gambar), cmap="gray")
    teks = (f"CER {baris_main[posisi]['cer']:.3f}  |  "
            f"acuan: {baris_main[posisi]['truth'][:44]}\n"
            f"utama: {baris_main[posisi]['pred'][:44]}\n"
            f"pemb:  {baris_baseline[posisi]['pred'][:44]}")
    sumbu_satu.set_title(teks, fontsize=7.5, loc="left")
    sumbu_satu.axis("off")
gambar_contoh.tight_layout()
gambar_contoh.savefig(OUT_DIR / "error_analysis_v6_4.png", dpi=150)
plt.close(gambar_contoh)
print("analisis kesalahan ->", OUT_DIR / "error_analysis_v6_4.png")