"""Download open Internet Archive scans and crop likely Javanese text regions."""

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import requests


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "data" / "javanese_unlabeled"
DEFAULT_ITEMS = [
    "20JavaneseManuscriptt",
]
DEFAULT_COMMONS_CATEGORIES = [
    "Manuscripts_in_Javanese_script",
    "Panji_Tales_Manuscripts,_Leiden_University_Library",
    "British_Library_Javanese_Manuscripts",
    "Wikisource_Loves_Manuscripts_collections_from_Yogyakarta",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".jp2"}
COMMONS_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download Internet Archive Javanese scans and crop text regions."
    )
    parser.add_argument(
        "--item",
        action="append",
        dest="items",
        help="Internet Archive identifier; repeat this option for multiple items.",
    )
    parser.add_argument(
        "--commons-category",
        action="append",
        dest="commons_categories",
        help="Wikimedia Commons category; repeat for multiple categories.",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Skip Internet Archive items and process only Commons categories.",
    )
    parser.add_argument(
        "--no-commons",
        action="store_true",
        help="Skip Wikimedia Commons categories.",
    )
    parser.add_argument(
        "--commons-depth",
        type=int,
        default=1,
        help="How many subcategory levels to crawl; 0 means direct files only.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Maximum pages per item; 0 downloads every supported page.",
    )
    parser.add_argument(
        "--min-crop-height",
        type=int,
        default=24,
        help="Minimum detected crop height in pixels.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Download/process at most two pages per item and write a smoke report.",
    )
    parser.add_argument(
        "--redownload",
        action="store_true",
        help="Download files again instead of reusing files already in raw/.",
    )
    return parser.parse_args()


def archive_metadata(identifier):
    url = f"https://archive.org/metadata/{quote(identifier)}"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    metadata = response.json()
    if metadata.get("is_dark"):
        raise RuntimeError(f"Internet Archive item is unavailable: {identifier}")
    return metadata


def supported_files(metadata):
    candidates = []
    for entry in metadata.get("files", []):
        name = entry.get("name", "")
        suffix = Path(name).suffix.lower()
        if suffix not in IMAGE_EXTENSIONS and suffix != ".pdf":
            continue
        if any(token in name.lower() for token in ("_thumb", "thumb/", "scandata")):
            continue
        try:
            size = int(entry.get("size", 0))
        except (TypeError, ValueError):
            size = 0
        candidates.append((name, size))
    return sorted(candidates, key=lambda item: item[0])


def download_file(identifier, filename, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return
    url = f"https://archive.org/download/{quote(identifier)}/{quote(filename)}"
    response = requests.get(
        url, headers=COMMONS_HEADERS, stream=True, timeout=120
    )
    if response.status_code >= 400:
        result = subprocess.run(
            [
                "curl.exe",
                "-L",
                "--fail",
                "-A",
                COMMONS_HEADERS["User-Agent"],
                "--output",
                str(destination),
                url,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Could not download Wikimedia file {url}: {result.stderr.strip()}"
            )
        return
    response.raise_for_status()
    with destination.open("wb") as output:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                output.write(chunk)


def commons_category_members(category, max_depth=1):
    """Return file titles from a Wikimedia Commons category."""
    api_url = "https://commons.wikimedia.org/w/api.php"
    files = []
    categories = [(category, 0)]
    seen_categories = set()
    while categories:
        current, depth = categories.pop()
        if current in seen_categories:
            continue
        seen_categories.add(current)
        continuation = {}
        while True:
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": f"Category:{current}",
                "cmlimit": "500",
                "cmtype": "file|subcat",
                "format": "json",
                **continuation,
            }
            for attempt in range(5):
                response = requests.get(
                    api_url, params=params, headers=COMMONS_HEADERS, timeout=60
                )
                if response.status_code != 429:
                    break
                retry_after = int(response.headers.get("Retry-After", "10"))
                import time

                time.sleep(min(60, retry_after * (attempt + 1)))
            response.raise_for_status()
            data = response.json()
            for member in data.get("query", {}).get("categorymembers", []):
                if member["ns"] == 6:
                    files.append(member["title"])
                elif depth < max_depth and member["ns"] == 14:
                    categories.append(
                        (member["title"].removeprefix("Category:"), depth + 1)
                    )
            if "continue" not in data:
                break
            continuation = data["continue"]
    return sorted(set(files))


def commons_file_info(title):
    params = {
        "action": "query",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|mime|extmetadata",
        "iiurlwidth": "4000",
        "format": "json",
    }
    for attempt in range(5):
        response = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params=params,
            headers=COMMONS_HEADERS,
            timeout=60,
        )
        if response.status_code != 429:
            break
        import time

        time.sleep(min(60, 10 * (attempt + 1)))
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    page = next(iter(pages.values()))
    info = page.get("imageinfo", [{}])[0]
    return info


def download_url(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return
    response = requests.get(
        url, headers=COMMONS_HEADERS, stream=True, timeout=120
    )
    if response.status_code >= 400:
        result = subprocess.run(
            [
                "curl.exe",
                "-L",
                "--fail",
                "-A",
                COMMONS_HEADERS["User-Agent"],
                "--output",
                str(destination),
                url,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Could not download Wikimedia file {url}: {result.stderr.strip()}"
            )
        return
    response.raise_for_status()
    with destination.open("wb") as output:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                output.write(chunk)


def read_pages(path):
    if path.suffix.lower() != ".pdf":
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        return [] if image is None else [(1, image)]
    try:
        import fitz
    except ImportError as error:
        raise RuntimeError(
            "PDF support requires PyMuPDF. Install it with "
            "D:\\anaconda3\\envs\\deeplearning\\python.exe -m pip install PyMuPDF"
        ) from error
    document = fitz.open(path)
    pages = []
    for index, page in enumerate(document):
        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        image = np.frombuffer(pixmap.samples, dtype=np.uint8)
        image = image.reshape(pixmap.height, pixmap.width, pixmap.n)
        pages.append((index + 1, cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)))
    return pages


def crop_text_regions(image, min_crop_height):
    if image is None or image.size == 0:
        return []
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    binary = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    kernel_width = max(25, image.shape[1] // 35)
    line_mask = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 3)),
    )
    contours, _ = cv2.findContours(line_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        ink = int(binary[y : y + height, x : x + width].sum() // 255)
        if height < min_crop_height or width < max(40, image.shape[1] // 20):
            continue
        if ink < max(20, width * height // 500):
            continue
        regions.append((x, y, width, height))
    regions.sort(key=lambda box: (box[1], box[0]))
    crops = []
    padding_x = max(8, image.shape[1] // 100)
    padding_y = max(8, min_crop_height // 2)
    for x, y, width, height in regions:
        x0 = max(0, x - padding_x)
        y0 = max(0, y - padding_y)
        x1 = min(image.shape[1], x + width + padding_x)
        y1 = min(image.shape[0], y + height + padding_y)
        crops.append(image[y0:y1, x0:x1])
    return crops


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


def process_item(identifier, args, writer):
    metadata = archive_metadata(identifier)
    item_dir = args.output / "raw" / safe_name(identifier)
    files = supported_files(metadata)
    if args.max_pages or args.smoke:
        limit = 2 if args.smoke else args.max_pages
        files = files[:limit]
    if not files:
        print(f"[skip] No supported image/PDF files found for {identifier}")
        return 0

    crop_dir = args.output / "crops" / safe_name(identifier)
    crop_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for file_index, (filename, _size) in enumerate(files, start=1):
        destination = item_dir / Path(filename).name
        print(f"[{identifier}] {file_index}/{len(files)} {filename}")
        download_file(identifier, filename, destination)
        for page_number, image in read_pages(destination):
            crops = crop_text_regions(image, args.min_crop_height)
            for crop_index, crop in enumerate(crops):
                crop_name = (
                    f"{safe_name(identifier)}_file{file_index:04d}_"
                    f"page{page_number:04d}_crop{crop_index:03d}.png"
                )
                crop_path = crop_dir / crop_name
                cv2.imwrite(str(crop_path), crop)
                writer.writerow(
                    {
                        "crop_path": str(crop_path.relative_to(args.output)),
                        "source_url": f"https://archive.org/details/{identifier}",
                        "source_item": identifier,
                        "source_file": filename,
                        "page_number": page_number,
                        "license": metadata.get("metadata", {}).get("licenseurl", "")
                        or metadata.get("metadata", {}).get("rights", ""),
                    }
                )
                total += 1
    return total


def process_commons_category(category, args, writer):
    titles = commons_category_members(
        category, max_depth=0 if args.smoke else args.commons_depth
    )
    if args.max_pages or args.smoke:
        limit = 3 if args.smoke else args.max_pages
        titles = titles[:limit]
    category_slug = safe_name(category)
    raw_dir = args.output / "raw" / "commons" / category_slug
    crop_dir = args.output / "crops" / "commons" / category_slug
    crop_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for file_index, title in enumerate(titles, start=1):
        try:
            info = commons_file_info(title)
        except requests.HTTPError as error:
            print(f"[skip] Commons metadata failed for {title}: {error}")
            continue
        url = info.get("url", "").split("?", 1)[0]
        if not url:
            print(f"[skip] No downloadable URL for {title}")
            continue
        suffix = Path(url.split("?", 1)[0]).suffix.lower()
        if suffix not in IMAGE_EXTENSIONS and suffix != ".pdf":
            print(f"[skip] Unsupported Commons file: {title}")
            continue
        destination = raw_dir / f"{file_index:05d}_{safe_name(Path(title).stem)}{suffix}"
        print(f"[Commons:{category}] {file_index}/{len(titles)} {title}")
        try:
            download_url(url, destination)
        except RuntimeError as error:
            print(f"[skip] {error}")
            continue
        for page_number, image in read_pages(destination):
            crops = crop_text_regions(image, args.min_crop_height)
            for crop_index, crop in enumerate(crops):
                crop_name = (
                    f"commons_{category_slug}_file{file_index:05d}_"
                    f"page{page_number:04d}_crop{crop_index:03d}.png"
                )
                crop_path = crop_dir / crop_name
                if crop_path.exists():
                    continue
                cv2.imwrite(str(crop_path), crop)
                metadata = info.get("extmetadata", {})
                writer.writerow(
                    {
                        "crop_path": str(crop_path.relative_to(args.output)),
                        "source_url": f"https://commons.wikimedia.org/wiki/{quote(title)}",
                        "source_item": category,
                        "source_file": title,
                        "page_number": page_number,
                        "license": metadata.get("LicenseShortName", {}).get("value", ""),
                    }
                )
                total += 1
    return total


def main():
    args = parse_args()
    if (
        args.max_pages < 0
        or args.min_crop_height < 1
        or args.commons_depth < 0
    ):
        raise ValueError(
            "--max-pages and --commons-depth must be >= 0; "
            "--min-crop-height must be >= 1."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    items = args.items or DEFAULT_ITEMS
    commons_categories = args.commons_categories or DEFAULT_COMMONS_CATEGORIES
    metadata_path = args.output / "metadata.csv"
    mode = "w" if args.redownload or not metadata_path.exists() else "a"
    with metadata_path.open(mode, newline="", encoding="utf-8") as metadata_file:
        fieldnames = [
            "crop_path",
            "source_url",
            "source_item",
            "source_file",
            "page_number",
            "license",
        ]
        writer = csv.DictWriter(metadata_file, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
        total = 0
        if not args.no_archive:
            total += sum(process_item(item, args, writer) for item in items)
        if not args.no_commons:
            total += sum(
                process_commons_category(category, args, writer)
                for category in commons_categories
            )
    report = {
        "items": items,
        "crop_count": total,
        "smoke": args.smoke,
        "output": str(args.output),
    }
    (args.output / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Created {total} crops under {args.output / 'crops'}")


if __name__ == "__main__":
    main()
