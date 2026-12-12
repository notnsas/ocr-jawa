# Pengenalan Aksara Jawa Tingkat Baris dengan CNN — `notebook_v6_4`

**Tugas Kelompok Convolutional Neural Network (CPMK 3)**
S1 Sains Data, Universitas Teknologi Yogyakarta

---

## 1. Masalah yang diselesaikan

Aksara Jawa adalah sistem tulisan Brahmi yang dipakai untuk naskah, prasasti, dan
teks budaya Jawa. Berbeda dari aksara Latin, satu baris aksara Jawa bukan urutan
karakter yang berdiri sendiri: setiap glyph dasar dapat membawa **sandhangan**
(diakritik) yang ditulis **di atas**, **di bawah**, atau **mengapit** glyph, dan
sandhangan itu mengubah bunyi secara mendasar. Contohnya `ꦏ` (ka) menjadi `ꦏꦶ`
(ki) hanya karena satu tanda kecil di atas.

Karena itu tugas ini dirumuskan sebagai **pengenalan teks tingkat baris**
(*line-level text recognition*): diberi satu citra baris aksara Jawa, model
menghasilkan transkrip Unicode-nya. Ini tugas **CNN + sequence decoding**, bukan
klasifikasi biasa, karena keluarannya berupa urutan karakter dengan panjang tak
tetap dan tanpa batas karakter per karakter.

**Mengapa CNN?** Lapisan konvolusi mengekstrak bentuk goresan lokal (lengkung,
sudut, posisi relatif sandhangan) dan tetap efisien karena bobotnya dipakai
bersama di seluruh posisi. Bagian perulangan (BiLSTM) merangkai fitur itu menjadi
urutan, dan CTC menyelaraskan urutan keluaran dengan transkrip acuan tanpa perlu
anotasi posisi tiap karakter.

## 2. Rumusan masalah

1. Seberapa baik CNN yang dilatih **dari nol** mengenali baris aksara Jawa?
2. Apakah **transfer learning** dari model yang sudah terlatih pada teks Latin
   (PARSeq) memberi perbaikan yang terukur dibanding model dari nol?
3. Kesalahan seperti apa yang masih dilakukan model, dan apa penyebabnya?

## 3. Metode dan pembanding

| | Model utama | Pembanding (baseline) |
|---|---|---|
| Arsitektur | CRNN PARSeq pra-latih (`baudm/parseq`) | CNN 4 lapis + BiLSTM, **dari nol** |
| Bobot awal | pra-latih pada teks Latin | acak |
| Learning rate | diferensial (CNN 2e-5, head 3e-4) | seragam 3e-4 |
| Parameter | 8,4 juta | **disamakan** dengan model utama (~8,4 juta, dipilih otomatis) |
| Sisanya | **identik**: data, augmentasi, split, loss, jumlah epok | idem |

Pembanding bukan model yang lebih kecil: jumlah parameternya disamakan dengan
model pra-latih (CELL 8 memilih lebar BiLSTM secara otomatis supaya jumlah
parameternya paling dekat dengan PARSeq, lalu mencetak kedua angka itu). Dengan
begitu selisih CER tidak bisa dijelaskan oleh kapasitas model yang berbeda —
yang diukur memang manfaat bobot awal dari teks Latin.

## 4. Data

| Sumber | Jumlah | Lisensi / keterangan |
|---|---|---|
| Sintetis v2 (dibuat sendiri) | 150.000 baris | font aksara Jawa open-source + augmentasi |
| NusaAksara (`NusaAksara/NusaAksara`, split `jav`) | 816 baris | dataset publik, CC-BY |
| Anotasi manual kelompok v1 | 216 baris | citra dokumen, dianonimkan |
| Anotasi manual kelompok v2 (`manual_label_dataset_v2_dup_50`) | 265 baris | citra dokumen, dianonimkan |

Total data nyata: **1.297 baris**. Ketiga sumber diperlakukan sama: satu kolam
baris nyata, lalu dibagi **75/10/15** (latih/validasi/uji). Pembagian dilakukan
pada tingkat **transkrip unik**, bukan per citra: satu transkrip hanya boleh
muncul di satu split, karena kalau dibagi per citra teks yang sama bisa muncul di
latih dan uji dan skor menjadi terlalu bagus.

Splitnya **dikunci**: definisinya adalah himpunan transkrip unik yang diurutkan
ditambah seed tetap (2026), sehingga tidak bergantung pada urutan baris di mesin
mana pun, dan hasilnya disimpan di `data/splits/split_v6_4.json`. Notebook
menghitung ulang dari seed lalu memeriksa hasilnya identik dengan berkas itu
(`assert` di CELL 5), jadi split yang sama otomatis dipakai lagi di v6.5 dan
seterusnya: data uji tidak bisa masuk ke latih atau validasi tanpa membuat
notebook berhenti.

## 5. Metrik

Tiga metrik ini yang lazim dipakai bersama pada pengenalan teks tulis tangan
dan pengenalan teks adegan (HTR/STR): CER, WER, dan akurasi baris (*exact match*,
disebut juga *word/line accuracy* di banyak makalah).

- **CER** (*Character Error Rate*) = `jarak edit karakter / panjang acuan`.
  Metrik utama, karena kesalahan satu sandhangan sudah merusak satu suku kata.
- **WER** (*Word Error Rate*) = `jarak edit kata / jumlah kata`.
- **Akurasi baris (exact match)** = persentase baris yang benar **seluruhnya**.
  Ini metrik yang paling keras: satu karakter salah membuat seluruh baris dihitung
  salah, jadi angkanya selalu lebih rendah daripada 1 - CER.

Setiap CER dilaporkan bersama selang kepercayaan bootstrap 95%, karena data uji
hanya berisi ratusan baris sehingga satu-dua baris bisa menggeser rata-rata.

## 6. Etika dan keterbatasan

Citra berasal dari dataset publik dan pengambilan sendiri; tidak ada data pribadi
yang dapat diidentifikasi. Kode backbone PARSeq adalah karya pihak lain
(`baudm/parseq`) dan dinyatakan sebagai penggunaan pustaka, bukan karya kelompok.
Keterbatasan utama: data uji hanya 156 baris, sehingga selang kepercayaan CER
sekitar ±0,02; dan pembagian data tunggal (satu seed) sehingga variasi antar-run
belum diukur. Angka uji **tidak ditampilkan** selama pengembangan
(`TAMPILKAN_HASIL_TEST = False`), supaya keputusan pemodelan tidak dipengaruhi
data uji.

## 7. Cara menjalankan

`Runtime → Run all` di Colab (T4 cukup). Notebook mengunduh data yang diperlukan
dan memakai seed tetap, sehingga hasilnya dapat diulang.

> **Catatan penting:** sel terakhir berisi evaluasi pada data uji yang **terkunci**.
> Supaya tidak "mengintip", variabel `TAMPILKAN_HASIL_TEST` disetel `False`
> selama pengembangan (angka disamarkan), dan diubah `True` hanya saat menyusun
> laporan.