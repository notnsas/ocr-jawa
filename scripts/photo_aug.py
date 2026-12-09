"""Photo-realism augmentation for single-line aksara crops (option C).

Everything works on a 64x512 grayscale line and keeps the label exact, because
the text itself is only ever warped, never re-rendered or cropped differently.

Pipeline pieces, each optional per sample:
  * page curl / perspective warp      (cv2.remap, smooth displacement field)
  * lighting gradient + vignette      (low-frequency gain field)
  * cast shadow                       (soft dark band from one side)
  * paper / photo background          (multiply blend with a real photo)
  * defocus + motion blur             (small kernels)
  * rescale round-trip                (simulates camera distance)
  * gaussian noise
  * JPEG compression                  (real photo artefacts)
  * small rotation

Amplitudes are expressed relative to the 64 px line height, so the result stays
readable at line scale instead of turning into a page-sized squiggle.

    from photo_aug import augment_photo_line
    out = augment_photo_line(line_img, rng, background_bank=photos)
"""

from pathlib import Path

import cv2
import numpy as np

IMAGE_HEIGHT = 64
IMAGE_WIDTH = 512


# ---------------------------------------------------------------- warp
def warp_line(image, rng, strength=1.0):
    """Page curl + mild perspective, sampled with cv2.remap."""
    height, width = image.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    x_norm = xx / max(1, width - 1)
    y_norm = yy / max(1, height - 1)

    # Curl: vertical sag that grows towards one side (paper bending away).
    curl_amp = rng.uniform(0.10, 0.30) * height * strength * rng.choice([-1, 1])
    curl = curl_amp * (x_norm - 0.5) ** 2 * 2.0

    # Gentle ripple along the line, like a crease or uneven surface.
    ripple_amp = rng.uniform(0.0, 0.09) * height * strength
    ripple = ripple_amp * np.sin(2 * np.pi * (x_norm * rng.uniform(0.6, 1.8) + rng.random()))

    # Slight horizontal shear / stretch (camera not square to the page).
    shear_amp = rng.uniform(0.0, 0.10) * height * strength
    shear = shear_amp * np.sin(2 * np.pi * (y_norm * 0.5 + rng.random()))

    map_x = xx + shear
    map_y = yy + curl + ripple

    # Occasional mild perspective on top of the curl.
    if rng.random() < 0.85:
        src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        jitter = rng.uniform(0.0, 0.09, size=(4, 2)) * strength
        jitter[:, 0] *= width
        jitter[:, 1] *= height
        dst = src + jitter
        matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        inv = np.linalg.inv(matrix)
        flat_x, flat_y = map_x.ravel(), map_y.ravel()
        points = np.stack([flat_x, flat_y], axis=1)
        ones = np.ones((points.shape[0], 1), np.float32)
        mapped = np.hstack([points, ones]) @ inv.T
        map_x = (mapped[:, 0] / mapped[:, 2]).reshape(height, width).astype(np.float32)
        map_y = (mapped[:, 1] / mapped[:, 2]).reshape(height, width).astype(np.float32)

    map_x = np.ascontiguousarray(map_x, dtype=np.float32)
    map_y = np.ascontiguousarray(map_y, dtype=np.float32)
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=255)


# ------------------------------------------------------------ lighting
def lighting_gradient(image, rng, strength=1.0):
    height, width = image.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    x_norm = xx / max(1, width - 1)
    y_norm = yy / max(1, height - 1)

    gain = np.ones_like(x_norm)
    gain += rng.uniform(-0.30, 0.30) * strength * (x_norm - 0.5) * 2
    gain += rng.uniform(-0.18, 0.18) * strength * (y_norm - 0.5) * 2

    # Soft light pool somewhere on the line.
    cx, cy = rng.uniform(0.1, 0.9), rng.uniform(0.2, 0.8)
    sigma = rng.uniform(0.25, 0.6)
    pool = np.exp(-(((x_norm - cx) ** 2 + (y_norm - cy) ** 2) / (2 * sigma ** 2)))
    gain += rng.uniform(-0.22, 0.22) * strength * pool

    gain = np.clip(gain, 0.55, 1.25)
    return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def cast_shadow(image, rng, strength=1.0):
    height, width = image.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    position = rng.uniform(-0.1, 1.1)
    sigma = rng.uniform(0.10, 0.30)
    depth = rng.uniform(0.08, 0.28) * strength
    band = np.exp(-((xx / max(1, width - 1) - position) ** 2) / (2 * sigma ** 2))
    gain = 1.0 - depth * band
    return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)


# ---------------------------------------------------------- background
def multiply_background(image, background, rng):
    """Put the line on a real photo surface by multiply blending.

    The photo is normalised by its *local* mean, so paper texture and grain are
    kept but large dark objects (a table edge, a shadowed wall) can no longer
    burn holes into the glyphs.
    """
    bg = cv2.resize(background, (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.GaussianBlur(bg, (0, 0), sigmaX=image.shape[1] / 12.0)
    low = np.maximum(low, 1.0)
    texture = np.clip(bg / low, 0.88, 1.10)
    blended = image.astype(np.float32) * texture
    return np.clip(blended, 0, 255).astype(np.uint8)


# --------------------------------------------------------------- blur
def motion_kernel(rng, length):
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    matrix = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5),
                                     rng.uniform(0, 180), 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (length, length))
    total = kernel.sum() or 1.0
    return kernel / total


def blur_line(image, rng):
    if rng.random() < 0.65:
        sigma = rng.uniform(0.3, 1.1)
        return cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.filter2D(image, -1, motion_kernel(rng, rng.integers(3, 7)))


def rescale_roundtrip(image, rng):
    factor = rng.uniform(0.55, 0.95)
    small = cv2.resize(image, (max(1, int(image.shape[1] * factor)),
                               max(1, int(image.shape[0] * factor))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (image.shape[1], image.shape[0]),
                      interpolation=cv2.INTER_CUBIC)


# -------------------------------------------------------------- noise
def add_noise(image, rng):
    sigma = rng.uniform(1.5, 7.0)
    noise = rng.normal(0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def jpeg_line(image, rng, minimum=30):
    quality = int(rng.integers(minimum, 88))
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return image
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def rotate_line(image, rng):
    angle = rng.uniform(-2.5, 2.5)
    matrix = cv2.getRotationMatrix2D((image.shape[1] / 2, image.shape[0] / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=255)


# --------------------------------------------------------------- main
def keep_readable(original, augmented, rng):
    """Blend back towards the original if the text lost too much contrast.

    Photo realism is only useful while the glyphs are still decodable; without
    this guard the shadow + multiply + noise stack occasionally buries a line.
    """
    ink = original < 200
    if ink.sum() < 50:
        return augmented
    paper = original >= 200
    original_ink = float(original[ink].mean())
    lost_ink = float(augmented[ink].mean()) - original_ink
    lost_contrast = float(original.std()) > 0 and \
        float(augmented.std()) < 0.55 * float(original.std())

    # Ink must stay darker than the paper around it, otherwise a stain or a
    # dark photo patch has swallowed the glyphs.
    separation = float(augmented[paper].mean()) - float(augmented[ink].mean()) \
        if paper.sum() > 20 else 255.0
    if lost_ink > 40 or lost_contrast or separation < 55:
        blend = rng.uniform(0.35, 0.60)
        return cv2.addWeighted(augmented, blend, original, 1.0 - blend, 0)
    return augmented


def augment_photo_line(image, rng, strength=1.0, background_bank=None):
    """Apply a random subset of photo degradations; label stays correct."""
    out = image.copy()
    if out.ndim == 3:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    if out.shape[:2] != (IMAGE_HEIGHT, IMAGE_WIDTH):
        out = cv2.resize(out, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)

    if rng.random() < 0.60:
        out = warp_line(out, rng, strength)
    if rng.random() < 0.45:
        out = rotate_line(out, rng)
    if background_bank and len(background_bank) and rng.random() < 0.55:
        out = multiply_background(out, background_bank[int(rng.integers(0, len(background_bank)))], rng)
    if rng.random() < 0.75:
        out = lighting_gradient(out, rng, strength)
    if rng.random() < 0.40:
        out = cast_shadow(out, rng, strength)
    if rng.random() < 0.35:
        out = rescale_roundtrip(out, rng)
    if rng.random() < 0.35:
        out = blur_line(out, rng)
    if rng.random() < 0.40:
        out = add_noise(out, rng)
    if rng.random() < 0.55:
        out = jpeg_line(out, rng)
    return keep_readable(image, out, rng)


def load_background_bank(directory, limit=40):
    """Grayscale photos used as surfaces for the multiply blend."""
    bank = []
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        for path in sorted(Path(directory).glob(pattern))[:limit]:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                bank.append(image)
        if len(bank) >= limit:
            break
    return bank[:limit]
