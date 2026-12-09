"""Generate a NEW synthetic dataset (v3) with full aksara coverage.

Why: the v1/v2 corpora are built from a 28-character alphabet
(ꦏꦒꦔ... + a few sandhangan), so 20+ classes that appear in most real text
(ꦴ 41% of lines, ꧈ 28%, ꧉ 20%, ꦿ 16%, ꧋ 12%, murda, swara, digits) are
never rendered. This generator builds labels from REAL Javanese text instead:

  * verbatim  - cleaned real label strings, rendered with every font
  * recombined - novel strings sampled from a cluster trigram built on the
                 same real text, so orthography stays plausible

Output goes to data/javanese_synthetic_dataset_v3/ and never touches v1/v2.
Images are clean 64x512 renders (same convention as v2); the training-time
augmentation pipeline still applies on the fly, so v2/v3 stay comparable.

    D:\\anaconda3\\envs\\deeplearning\\python.exe scripts\\generate_synthetic_v3.py --count 120
"""

import argparse
import collections
import hashlib
import json
import pickle
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train as base  # noqa: E402  (split_javanese_clusters and canvas constants)

IMAGE_HEIGHT = base.IMAGE_HEIGHT
IMAGE_WIDTH = base.IMAGE_WIDTH
FONTS_DIR = ROOT / "data" / "javanese_fonts"
DEFAULT_OUT = ROOT / "data" / "javanese_synthetic_dataset_v3"

# Characters the v1/v2 alphabet cannot render, ordered by real-data frequency.
RARE_CHARS = [
    "\ua9b4", "\ua9c8", "\ua9c9", "\ua9bf", "\ua9cb", "\ua9af", "\ua9c7", "\ua9be",
    "\ua989", "\ua98a", "\ua984", "\ua986", "\ua991", "\ua9a1", "\ua9a3", "\ua99f",
    "\ua9a6", "\ua9a8", "\ua9d1", "\ua9d2", "\ua9d3", "\ua9d4", "\ua9d5", "\ua9d6",
    "\ua9d8", "\ua9d9",
]


def clean_real_texts():
    """Real labels: drop invisible separators and Latin-transliterated rows."""
    with open(base.REAL_CACHE_PATH, "rb") as file:
        cached = pickle.load(file)

    texts, kept_out_latin = [], 0
    for raw in cached["texts"]:
        text = (raw or "").replace("\u200b", "").replace("\u200c", "")
        text = " ".join(text.split())
        if not text:
            continue
        visible = [c for c in text if not c.isspace()]
        latin = sum(1 for c in visible if c.isascii() and c.isalpha())
        if latin / max(1, len(visible)) > 0.5:
            kept_out_latin += 1
            continue
        texts.append(text)

    # Deterministic order, then dedupe (many NusaAksara lines repeat).
    unique = sorted(set(texts))
    digest = hashlib.sha256("".join(unique).encode("utf-8")).hexdigest()[:16]
    return unique, kept_out_latin, digest


def build_cluster_model(texts):
    """Trigram over glyph clusters, so sampled strings stay plausible."""
    trigram = collections.defaultdict(collections.Counter)
    starts = collections.Counter()
    for text in texts:
        tokens = ["<s>", "<s>"] + base.split_javanese_clusters(text) + ["</s>"]
        starts[tuple(tokens[2:4])] += 1
        for i in range(2, len(tokens)):
            trigram[(tokens[i - 2], tokens[i - 1])][tokens[i]] += 1
    return trigram


def sample_clusters(trigram, rng, max_tokens=90):
    """Sample a cluster sequence, backing off when a trigram is unseen."""
    context = ("<s>", "<s>")
    tokens = []
    for _ in range(max_tokens):
        options = trigram.get(context)
        if not options:
            break
        next_token = rng.choices(
            list(options.keys()), weights=list(options.values())
        )[0]
        if next_token == "</s>":
            break
        tokens.append(next_token)
        context = (context[1], next_token)
    return "".join(tokens).strip()


def font_usable(path):
    """Reject fonts that render tofu: identical blank bitmap for every glyph."""
    try:
        font = ImageFont.truetype(str(path), 48)
    except Exception:
        return False
    bitmaps = []
    for char in ("\ua98f", "\ua992", "\ua9c8"):
        image = Image.new("L", (80, 80), 255)
        ImageDraw.Draw(image).text((4, 4), char, font=font, fill=0)
        array = np.asarray(image)
        if (array >= 250).all():
            return False
        bitmaps.append(array)
    return not all((bitmaps[0] == other).all() for other in bitmaps[1:])


def font_variants(fonts_dir):
    """Every usable (file, named instance) pair; variable fonts expand first
    so their named instances replace the static cuts of the same family."""
    all_paths = sorted(Path(fonts_dir).glob("*.ttf"))
    paths, rejected = [], []
    for path in all_paths:
        (paths if font_usable(path) else rejected).append(path)
    if rejected:
        print("skipped (tofu for Unicode aksara): "
              + ", ".join(p.stem for p in rejected))

    variants, covered = [], collections.defaultdict(set)

    def probe(path):
        try:
            font = ImageFont.truetype(str(path), 48)
            return [n.decode() if isinstance(n, bytes) else n
                    for n in font.get_variation_names()]
        except Exception:
            return []

    for path in [p for p in paths if probe(p)]:
        for name in probe(path):
            variants.append((path, name))
            covered[path.stem.split("-")[0]].add(name)

    for path in [p for p in paths if not probe(p)]:
        if path.stem.split("-")[-1] in covered[path.stem.split("-")[0]]:
            continue
        variants.append((path, None))

    if not variants:
        raise SystemExit(f"No usable .ttf fonts found in {fonts_dir}")
    return variants


def make_font(path, variation, size):
    font = ImageFont.truetype(str(path), size)
    if variation:
        try:
            font.set_variation_by_name(variation)
        except Exception:
            pass
    return font


# Ink colours seen in real aksara writing: black, iron-gall brown, sepia,
# blue-black, faded grey-brown. Grayscale luminance is what the model sees,
# so this teaches "faded ink" as well as hue.
INK_COLORS = [
    (12, 12, 12),
    (44, 30, 20),
    (70, 50, 36),
    (30, 34, 52),
    (96, 80, 60),
    (25, 35, 30),
]


def render_ink(text, font, ink_color=(12, 12, 12)):
    """Draw text in the given ink colour, then crop to its ink box."""
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    bbox = measure.textbbox((0, 0), text, font=font)
    pad = 4
    image = Image.new(
        "RGB", (max(1, bbox[2] - bbox[0] + pad * 2), max(1, bbox[3] - bbox[1] + pad * 2)),
        (255, 255, 255),
    )
    ImageDraw.Draw(image).text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=ink_color)
    ink = np.asarray(image.convert("L"))
    rows = np.where(np.any(ink < 245, axis=1))[0]
    cols = np.where(np.any(ink < 245, axis=0))[0]
    if not len(rows) or not len(cols):
        return ink
    return ink[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]


def ink_size(text, font):
    ink = render_ink(text, font)
    return ink.shape[1], ink.shape[0]


def trim_to_width(text, font, fill_height, max_width, must_include=None):
    """Keep glyphs at a readable height: shorten the text, never the scale.

    A long real line rendered at a legible height is wider than the 512px
    canvas, so we keep a contiguous cluster span that fits instead of
    shrinking every glyph into an unreadable speck. When must_include is set
    (rare-character seeding), spans are anchored on that character.
    """
    width, height = ink_size(text, font)
    if width * (fill_height / max(1, height)) <= max_width:
        return text

    clusters = base.split_javanese_clusters(text)
    starts = list(range(len(clusters)))
    if must_include:
        anchored = [i for i, cluster in enumerate(clusters) if must_include in cluster]
        starts = anchored + [i for i in starts if i not in anchored]

    for start in starts:
        span = ""
        for cluster in clusters[start:]:
            candidate = span + cluster
            width, height = ink_size(candidate, font)
            if width * (fill_height / max(1, height)) > max_width:
                break
            span = candidate
        if span.strip():
            return span.strip()
    return (text[:1] if text else "")


def compose(ink, fill_height, max_width, rng, centered):
    """Scale the ink box to fill_height, then paste it into the canvas."""
    source_height, source_width = ink.shape[:2]
    scale = fill_height / max(1, source_height)
    width = max(1, min(max_width, round(source_width * scale)))
    height = max(1, min(IMAGE_HEIGHT - 2, round(source_height * scale)))
    resized = cv2.resize(ink, (width, height), interpolation=cv2.INTER_AREA)

    canvas = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 255, dtype=np.uint8)
    if centered:
        left = (IMAGE_WIDTH - width) // 2
    else:
        left = int(rng.integers(2, max(3, IMAGE_WIDTH - width)))
    top = max(1, (IMAGE_HEIGHT - height) // 2)
    canvas[top: top + height, left: left + width] = resized
    return canvas


def pick_slot(rng):
    """(max_width, ink_height, font_px): short / medium / full line."""
    group = rng.choice(["short", "medium", "full_line"], p=[0.30, 0.45, 0.25])
    if group == "short":
        return group, int(rng.integers(90, 260)), int(rng.integers(40, 58)), int(rng.integers(44, 58))
    if group == "medium":
        return group, int(rng.integers(260, 430)), int(rng.integers(40, 58)), int(rng.integers(44, 58))
    return group, IMAGE_WIDTH - 4, int(rng.integers(48, 61)), int(rng.integers(40, 56))


def preview_grid(image_dir, filenames, out_path, columns=4):
    picks = filenames[:24]
    if not picks:
        return
    rows = (len(picks) + columns - 1) // columns
    sheet = Image.new("L", (columns * IMAGE_WIDTH, rows * IMAGE_HEIGHT), 255)
    for index, name in enumerate(picks):
        tile = Image.open(image_dir / name).convert("L")
        sheet.paste(tile, ((index % columns) * IMAGE_WIDTH,
                           (index // columns) * IMAGE_HEIGHT))
    sheet.save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Generate the v3 synthetic dataset.")
    parser.add_argument("--count", type=int, default=120, help="How many images to render.")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--real-share", type=float, default=0.5,
                        help="Fraction rendered from verbatim real strings (rest recombined).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fonts-dir", type=Path, default=FONTS_DIR)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing v3 folder.")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    if out_dir in {DEFAULT_OUT.resolve(), (ROOT / "data" / "javanese_synthetic_dataset").resolve(),
                   (ROOT / "data" / "javanese_synthetic_dataset_v2").resolve()} and out_dir != DEFAULT_OUT.resolve():
        raise SystemExit("Refusing to write into v1/v2; use a new folder.")
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        raise SystemExit(f"{out_dir} already has files; pass --force to overwrite.")
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    texts, dropped_latin, source_digest = clean_real_texts()
    trigram = build_cluster_model(texts)
    variants = font_variants(args.fonts_dir)
    rng = np.random.default_rng(args.seed)
    py_rng = random.Random(args.seed)

    print(f"real strings: {len(texts)} (dropped {dropped_latin} Latin-labelled rows)")
    print(f"fonts: {len(variants)} instances -> "
          f"{sorted({p.stem + (':' + v if v else '') for p, v in variants})}")

    # Seed early samples with the rarest characters so the small sample shows them.
    queue = []
    for char in RARE_CHARS:
        matches = [t for t in texts if char in t]
        if matches:
            queue.append((py_rng.choice(matches), char))
    py_rng.shuffle(texts)

    rows, coverage = [], collections.Counter()
    recombined_count = 0
    for index in range(args.count):
        group, max_width, fill_height, font_size = pick_slot(rng)
        font_path, variation = variants[index % len(variants)]

        must_include = None
        if queue:
            text, must_include = queue.pop(0)
            source = "verbatim_rare"
        elif rng.random() < args.real_share and texts:
            text = texts[index % len(texts)]
            source = "verbatim"
        else:
            text = sample_clusters(trigram, py_rng)
            source = "recombined"
            recombined_count += 1
            if len(text) < 4:
                text = texts[index % len(texts)]
                source = "verbatim"

        text = text.strip()
        font = make_font(font_path, variation, font_size)
        text = trim_to_width(text, font, fill_height, max_width, must_include)
        ink_color = INK_COLORS[int(rng.integers(0, len(INK_COLORS)))]
        ink = render_ink(text, font, ink_color)
        canvas = compose(ink, fill_height, max_width, rng,
                         centered=group == "full_line")

        filename = f"synth_v3_{index:06d}.png"
        cv2.imwrite(str(image_dir / filename), canvas)
        rows.append({"filename": filename, "text": text, "source": source,
                     "font": f"{font_path.stem}:{variation or 'static'}",
                     "ink_rgb": "#{:02x}{:02x}{:02x}".format(*ink_color)})
        coverage.update(set(text) - {" "})
        if (index + 1) % 2000 == 0:
            print(f"  {index + 1}/{args.count} images | distinct chars so far "
                  f"{len(coverage)}", flush=True)

    frame = pd.DataFrame(rows)
    frame[["filename", "text"]].to_csv(out_dir / "labels.csv", index=False,
                                       encoding="utf-8-sig")
    frame.to_csv(out_dir / "manifest_full.csv", index=False, encoding="utf-8-sig")
    preview_grid(image_dir, list(frame["filename"]), out_dir / "preview_grid.png")

    unseen = sorted(set(RARE_CHARS) - set(coverage))
    meta = {
        "version": "3.0.0-sample",
        "seed": args.seed,
        "count": args.count,
        "real_share": args.real_share,
        "sources": dict(collections.Counter(frame["source"])),
        "fonts": sorted({f"{p.stem}:{v or 'static'}" for p, v in variants}),
        "canvas": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "source_real_strings": len(texts),
        "source_digest_sha256_16": source_digest,
        "dropped_latin_rows": dropped_latin,
        "coverage_distinct_chars": len(coverage),
        "rare_chars_missing": unseen,
        "ink_colors": ["#{:02x}{:02x}{:02x}".format(*c) for c in INK_COLORS],
        "note": "clean renders; augmentation is applied at train time, as for v2",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                      encoding="utf-8")

    print(f"\nwrote {len(rows)} images -> {image_dir}")
    print(f"labels     -> {out_dir / 'labels.csv'}")
    print(f"manifest   -> {out_dir / 'manifest_full.csv'}")
    print(f"meta       -> {out_dir / 'meta.json'}")
    print(f"preview    -> {out_dir / 'preview_grid.png'}")
    print(f"distinct chars covered: {len(coverage)} (v1/v2 alphabet was 28)")
    print(f"rare chars still missing from this sample: {''.join(unseen) or 'none'}")


if __name__ == "__main__":
    main()
