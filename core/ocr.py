"""
core/ocr.py
-----------
Tesseract OCR pipeline. Zero GUI imports — fully unit-testable.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pytesseract
from pdf2image import convert_from_path
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class OCRConfig:
    language: str = "eng"
    enhance: bool = True
    dpi: int = 300
    tesseract_config: str = "--psm 3"
    tesseract_path: str = ""
    poppler_path: str = ""


# ---------------------------------------------------------------------------
# Path auto-detection
# ---------------------------------------------------------------------------

def find_tesseract(override: str = "") -> str:
    """Locate Tesseract executable; raises FileNotFoundError if not found."""
    if override and Path(override).exists():
        return override
    found = shutil.which("tesseract")
    if found:
        return found
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    raise FileNotFoundError(
        "Tesseract not found. Install it or set the path in Settings."
    )


def find_poppler(override: str = "") -> str | None:
    """Return Poppler bin path if available; None lets pdf2image use PATH."""
    if override and Path(override).exists():
        return override
    common = [
        r"C:\Program Files\poppler\Library\bin",
        r"C:\Program Files (x86)\poppler\Library\bin",
        "/usr/bin",
        "/usr/local/bin",
        "/opt/homebrew/bin",
    ]
    for c in common:
        if shutil.which("pdftoppm", path=c):
            return c
    return None  # let pdf2image try PATH


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def _otsu_threshold(gray_arr: np.ndarray) -> int:
    """Compute Otsu's binarisation threshold from a uint8 grayscale array."""
    hist, _ = np.histogram(gray_arr.flatten(), 256, [0, 256])
    total = gray_arr.size
    sum_total = float(np.dot(np.arange(256), hist))
    sum_bg = w_bg = 0.0
    max_var = threshold = 0
    for i, h in enumerate(hist):
        w_bg += h
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += i * h
        m_bg = sum_bg / w_bg
        m_fg = (sum_total - sum_bg) / w_fg
        var = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var > max_var:
            max_var, threshold = var, i
    return threshold


def preprocess(img: Image.Image, enhance: bool = True) -> Image.Image:
    """
    Prepare a PIL image for Tesseract OCR.

    Steps (always):
      1. Convert to RGB then grayscale
      2. Contrast boost ×1.3
      3. Median filter (speckle removal)

    Steps (enhance=True only):
      4. Auto-contrast (stretch histogram)
      5. Upscale if width < 1200px (1.8× LANCZOS)
      6. Otsu binarisation (adaptive threshold)
    """
    try:
        if img.mode not in ("L", "RGB"):
            img = img.convert("RGB")
        gray = img.convert("L")
        gray = ImageEnhance.Contrast(gray).enhance(1.3)
        gray = gray.filter(ImageFilter.MedianFilter(size=3))

        if enhance:
            gray = ImageOps.autocontrast(gray)
            w, h = gray.size
            if w < 1200:
                gray = gray.resize(
                    (int(w * 1.8), int(h * 1.8)), Image.LANCZOS
                )
            arr = np.array(gray)
            t = _otsu_threshold(arr)
            gray = gray.point(lambda x: 0 if x < t else 255, "L")

        return gray
    except Exception:
        return img


# ---------------------------------------------------------------------------
# Page result
# ---------------------------------------------------------------------------

@dataclass
class PageResult:
    page_number: int
    text: str
    confidence: float          # mean Tesseract word confidence 0–100
    low_confidence: bool       # True if mean conf < 60


def _ocr_page(img: Image.Image, cfg: OCRConfig) -> tuple[str, float]:
    """Run Tesseract on one image; return (text, mean_confidence)."""
    data = pytesseract.image_to_data(
        img, lang=cfg.language, config=cfg.tesseract_config,
        output_type=pytesseract.Output.DICT,
    )
    confs = [c for c in data["conf"] if isinstance(c, (int, float)) and c >= 0]
    mean_conf = round(float(np.mean(confs)), 1) if confs else 0.0
    words = [
        w for w, c in zip(data["text"], data["conf"])
        if w.strip() and isinstance(c, (int, float)) and c > 20
    ]
    text = " ".join(words)
    return text, mean_conf


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_from_pdf(
    path: str | Path,
    cfg: OCRConfig,
    progress: Callable[[int, int], None] | None = None,
) -> list[PageResult]:
    """
    Convert each PDF page to an image, preprocess, OCR.
    progress(current, total) called after each page.
    """
    pytesseract.pytesseract.tesseract_cmd = find_tesseract(cfg.tesseract_path)
    poppler = find_poppler(cfg.poppler_path)
    kwargs = {"dpi": cfg.dpi}
    if poppler:
        kwargs["poppler_path"] = poppler

    images = convert_from_path(str(path), **kwargs)
    results: list[PageResult] = []
    for i, img in enumerate(images, start=1):
        proc = preprocess(img, cfg.enhance)
        text, conf = _ocr_page(proc, cfg)
        results.append(PageResult(i, text, conf, conf < 60))
        if progress:
            progress(i, len(images))
    return results


def extract_from_image(
    path: str | Path,
    cfg: OCRConfig,
    progress: Callable[[int, int], None] | None = None,
) -> list[PageResult]:
    """OCR a single image file."""
    pytesseract.pytesseract.tesseract_cmd = find_tesseract(cfg.tesseract_path)
    img = Image.open(str(path))
    proc = preprocess(img, cfg.enhance)
    text, conf = _ocr_page(proc, cfg)
    if progress:
        progress(1, 1)
    return [PageResult(1, text, conf, conf < 60)]


def extract(
    path: str | Path,
    cfg: OCRConfig,
    progress: Callable[[int, int], None] | None = None,
) -> list[PageResult]:
    """Dispatch to PDF or image extractor based on file extension."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return extract_from_pdf(path, cfg, progress)
    elif path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        return extract_from_image(path, cfg, progress)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
