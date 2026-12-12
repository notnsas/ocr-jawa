# =============================================================================
# CELL 3b - penguatan data NYATA yang jauh lebih keras
# =============================================================================
# v6.4 hanya memberi data nyata empat operasi ringan (masing-masing p=0.03-0.05),
# jadi ~84% citra nyata masuk pelatihan apa adanya. Akibatnya model hanya pernah
# melihat citra digital yang bersih, padahal pemakaian sebenarnya adalah foto
# ponsel: ada goresan pena, tipe-x, kertas basah, bayangan tangan, dan garis
# acak. Sel ini menggantinya dengan kerusakan yang meniru kondisi itu.
#
# Semua operasi bekerja pada citra grayscale 64x512 (bentuk yang diterima
# dataset). Yang perlu dijaga: label tidak berubah, hanya tampilan yang rusak.
# =============================================================================

import random as _random

import albumentations as _A
import cv2 as _cv2
import numpy as _np

_np_random = _np.random.default_rng(CONFIG["seed"])


# --- kerusakan yang harus dibuat sendiri (tidak ada di albumentations) -------

def _kanvas(image):
    return image if image.ndim == 2 else _cv2.cvtColor(image, _cv2.COLOR_RGB2GRAY)


def _blob_mask(h, w, jumlah, ukuran, blur=7):
    """Mask lunak berisi beberapa gumpalan, untuk noda dan tipe-x."""
    mask = _np.zeros((h, w), dtype=_np.uint8)
    for _ in range(jumlah):
        cy, cx = _np_random.integers(0, h), _np_random.integers(0, w)
        ry = max(2, int(_np_random.integers(*ukuran)))
        rx = max(2, int(ry * _np_random.uniform(0.7, 2.4)))
        _cv2.ellipse(mask, (cx, cy), (rx, ry),
                     float(_np_random.uniform(0, 180)), 0, 360, 255, -1)
    return _cv2.GaussianBlur(mask, (blur, blur), 0).astype(_np.float32) / 255.0


def tipe_x(image, **kwargs):
    """Tipe-x / correction fluid: bercak putih pekat menutup sebagian aksara."""
    image = _kanvas(image).copy()
    h, w = image.shape[:2]
    mask = _blob_mask(h, w, _np_random.integers(1, 4), (3, 10), blur=5)
    cat = _np_random.uniform(238, 255)
    lapisan = _np.full_like(image, cat, dtype=_np.float32)
    # tepi bercak tidak rata: sedikit butiran supaya tidak terlihat seperti kotak
    lapisan += _np_random.normal(0, 6, image.shape).astype(_np.float32)
    hasil = image.astype(_np.float32) * (1 - mask) + lapisan * mask
    return _np.clip(hasil, 0, 255).astype(_np.uint8)


def coretan(image, **kwargs):
    """Coretan pena di atas teks: garis patah tipis berwarna gelap."""
    image = _kanvas(image).copy()
    h, w = image.shape[:2]
    for _ in range(_np_random.integers(2, 6)):
        titik = [(_np_random.integers(0, w), _np_random.integers(0, h))]
        for _ in range(_np_random.integers(2, 5)):
            titik.append((titik[-1][0] + _np_random.integers(-90, 90),
                          titik[-1][1] + _np_random.integers(-25, 25)))
        tebal = int(_np_random.integers(1, 3))
        warna = int(_np_random.integers(50, 130))
        for a, b in zip(titik, titik[1:]):
            _cv2.line(image, a, b, warna, tebal, _cv2.LINE_AA)
    return image


def garis_acak(image, **kwargs):
    """Garis lurus acak (pena/garis tabel) yang menimpa teks."""
    image = _kanvas(image).copy()
    h, w = image.shape[:2]
    for _ in range(_np_random.integers(1, 3)):
        y0 = int(_np_random.integers(0, h))
        y1 = int(_np_random.integers(0, h))
        warna = int(_np_random.integers(80, 170))
        _cv2.line(image, (0, y0), (w, y1), warna,
                  int(_np_random.integers(1, 3)), _cv2.LINE_AA)
    return image


def basah(image, **kwargs):
    """Kertas basah/noda: gelap lembut, tepi tidak rata, dan sedikit muntir."""
    image = _kanvas(image).copy()
    h, w = image.shape[:2]
    mask = _blob_mask(h, w, _np_random.integers(1, 3), (6, 18), blur=15)
    gelap = 1.0 - mask * _np_random.uniform(0.35, 0.65)
    hasil = image.astype(_np.float32) * gelap
    # muntir lokal: kertas basah tidak rata
    dx = _cv2.GaussianBlur(_np_random.normal(0, 1.2, (h, w)).astype(_np.float32),
                           (21, 21), 0)
    grid_x, grid_y = _np.meshgrid(_np.arange(w, dtype=_np.float32),
                                  _np.arange(h, dtype=_np.float32))
    hasil = _cv2.remap(hasil, grid_x + dx * 6, grid_y,
                       _cv2.INTER_LINEAR, borderMode=_cv2.BORDER_REPLICATE)
    return _np.clip(hasil, 0, 255).astype(_np.uint8)


def bayangan_keras(image, **kwargs):
    """Bayangan keras (tangan/ponsel) yang memotong sebagian citra."""
    image = _kanvas(image).copy()
    h, w = image.shape[:2]
    arah = _np_random.integers(0, 4)
    posisi = _np_random.uniform(0.25, 0.75)
    kekuatan = _np_random.uniform(0.18, 0.40)
    gradien = _np.linspace(0, 1, w if arah % 2 == 0 else h)
    tepi = 1 / (1 + _np.exp(-(gradien - posisi) * 6))        # tepi lebih lunak
    if arah >= 2:
        tepi = tepi[::-1]
    if arah % 2 == 0:
        faktor = 1 - kekuatan * tepi[None, :]
    else:
        faktor = 1 - kekuatan * tepi[:, None]
    return _np.clip(image.astype(_np.float32) * faktor, 0, 255).astype(_np.uint8)


def cahaya_tidak_rata(image, **kwargs):
    """Penerangan tidak merata: satu sisi lebih terang dari sisi lain."""
    image = _kanvas(image).copy()
    h, w = image.shape[:2]
    rendah = _np_random.normal(0.5, 0.18, (4, 4)).astype(_np.float32)
    peta = _cv2.resize(rendah, (w, h), interpolation=_cv2.INTER_CUBIC)
    faktor = 0.78 + 0.45 * (peta - peta.min()) / (_np.ptp(peta) + 1e-6)
    return _np.clip(image.astype(_np.float32) * faktor, 0, 255).astype(_np.uint8)


def tinta_tebal(image, **kwargs):
    """Tinta menyebar (bleed): guratan jadi lebih tebal dan menyatu."""
    image = _kanvas(image).copy()
    ukuran = int(_np_random.integers(2, 4))
    kernel = _np.ones((ukuran, ukuran), _np.uint8)
    tinta = 255 - image
    tinta = _cv2.dilate(tinta, kernel, iterations=int(_np_random.integers(1, 3)))
    return 255 - tinta


def resolusi_hilang(image, **kwargs):
    """Kehilangan resolusi (kamera jauh/blur): turunkan lalu naikkan lagi."""
    image = _kanvas(image).copy()
    h, w = image.shape[:2]
    skala = _np_random.uniform(0.35, 0.7)
    kecil = _cv2.resize(image, (max(8, int(w * skala)), max(4, int(h * skala))),
                        interpolation=_cv2.INTER_AREA)
    return _cv2.resize(kecil, (w, h), interpolation=_cv2.INTER_LINEAR)


# --- rangkaian penguatan ----------------------------------------------------
# p tiap operasi dipilih supaya satu citra nyata biasanya kena 1-3 kerusakan,
# bukan semuanya sekaligus. Dengan p=0.35 dan empat kerusakan utama, peluang
# sebuah citra sama sekali bersih turun di bawah 20%.
AUG_SEDANG = _A.Compose([
    _A.Lambda(image=v33.random_canvas_padding, p=1.0),
    _A.Rotate(limit=3, border_mode=_cv2.BORDER_CONSTANT, fill=255, p=0.3),
    _A.Lambda(image=cahaya_tidak_rata, p=0.25),
    _A.Lambda(image=resolusi_hilang, p=0.15),
    _A.GaussianBlur(blur_limit=3, p=0.15),
    v33.base.gauss_noise(2.0, 4.0, p=0.2),
])

AUG_KUAT = _A.Compose([
    # geometri: kemiringan kecil, jangan sampai label berubah bentuk
    _A.Lambda(image=v33.random_canvas_padding, p=1.0),
    _A.Affine(rotate=(-4, 4), shear={"x": (-6, 6), "y": (-3, 3)},
              border_mode=_cv2.BORDER_CONSTANT, fill=255, p=0.35),
    _A.Perspective(scale=(0.02, 0.07), fit_output=False,
                   border_mode=_cv2.BORDER_CONSTANT, fill=255, p=0.2),

    # kerusakan fisik yang disebut di keluhan: tipe-x, coretan, garis, basah,
    # bayangan keras
    _A.Lambda(image=tipe_x, p=0.3),
    _A.Lambda(image=coretan, p=0.3),
    _A.Lambda(image=garis_acak, p=0.2),
    _A.Lambda(image=basah, p=0.25),
    _A.Lambda(image=bayangan_keras, p=0.3),

    # kualitas kamera
    _A.Lambda(image=cahaya_tidak_rata, p=0.3),
    _A.Lambda(image=tinta_tebal, p=0.2),
    _A.Lambda(image=resolusi_hilang, p=0.25),
    _A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.3, p=0.4),
    _A.RandomGamma(gamma_limit=(70, 140), p=0.25),
    _A.MotionBlur(blur_limit=(3, 5), p=0.15),
    _A.GaussianBlur(blur_limit=3, p=0.15),
    v33.base.gauss_noise(3.0, 6.0, p=0.25),
    _A.ImageCompression(quality_range=(10, 45), p=0.3),
])

PILIHAN = {"mati": None, "sedang": AUG_SEDANG, "kuat": AUG_KUAT}
NAMA_AUG = CONFIG["aug_nyata"]
if NAMA_AUG not in PILIHAN:
    raise ValueError(f"CONFIG['aug_nyata'] harus salah satu dari {list(PILIHAN)}")

if PILIHAN[NAMA_AUG] is None:
    v33.PADDED_REAL_TRANSFORM = _A.Compose(
        [_A.Lambda(image=v33.random_canvas_padding, p=1.0)])
    v33.real_finetune_transform = _A.Compose([])
    print("penguatan data nyata: MATI (hanya padding)")
else:
    # Dipasang di modul engine supaya make_mixed_loader (dipakai CELL 6) dan
    # loader lain memakai rangkaian ini tanpa perlu diubah.
    v33.PADDED_REAL_TRANSFORM = PILIHAN[NAMA_AUG]
    v33.real_finetune_transform = PILIHAN[NAMA_AUG]
    print(f"penguatan data nyata: {NAMA_AUG.upper()} "
          f"({len(PILIHAN[NAMA_AUG].transforms)} operasi)")

print("daftar operasi pada data nyata:")
for urutan, operasi in enumerate(v33.PADDED_REAL_TRANSFORM.transforms, 1):
    nama = getattr(operasi, "__class__", type(operasi)).__name__
    fungsi = getattr(getattr(operasi, "processors", None), "__len__", lambda: 0)() \
        if hasattr(operasi, "processors") else 0
    if fungsi and getattr(operasi, "processors", None):
        detail = getattr(operasi.processors[0], "name", "") or "lambda"
        print(f"  {urutan:2}. {nama:26} p={operasi.p:.2f} -> {detail}")
    else:
        print(f"  {urutan:2}. {nama:26} p={getattr(operasi, 'p', 1.0):.2f}")
