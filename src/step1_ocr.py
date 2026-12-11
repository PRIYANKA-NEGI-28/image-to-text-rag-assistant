"""Step 1: Load & Extract — OCR for scanned PDFs and page images.

Preserves 1-indexed page numbers and source filenames.
Supports:
  - Native macOS Vision OCR (VNRecognizeTextRequest + PDFKit) on macOS
  - Tesseract OCR (pytesseract + pdf2image) when available / on non-macOS
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.config import NATIVE_DIR

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}


@dataclass
class PageDocument:
    """Represents a single OCR-extracted page."""

    source_file: str
    page_number: int
    raw_text: str
    ocr_backend: str = "macos_vision"


def _ensure_macos_vision_binary() -> Path:
    """Compile the Objective-C macOS Vision OCR helper if not already built."""
    src_path = NATIVE_DIR / "macos_vision_ocr.m"
    bin_path = NATIVE_DIR / "macos_vision_ocr"

    if bin_path.exists() and bin_path.stat().st_mtime >= src_path.stat().st_mtime:
        return bin_path

    if not src_path.exists():
        raise FileNotFoundError(f"Missing native OCR source: {src_path}")

    cmd = [
        "clang",
        "-fobjc-arc",
        "-O2",
        "-framework", "Foundation",
        "-framework", "Vision",
        "-framework", "PDFKit",
        "-framework", "ImageIO",
        "-framework", "CoreGraphics",
        str(src_path),
        "-o", str(bin_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to compile macOS Vision OCR helper:\n{result.stderr}"
        )
    return bin_path


def _ocr_with_macos_vision(file_path: Path) -> list[PageDocument]:
    bin_path = _ensure_macos_vision_binary()
    result = subprocess.run(
        [str(bin_path), str(file_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"macOS Vision OCR failed for {file_path.name}: {result.stderr}"
        )

    raw_pages = json.loads(result.stdout)
    docs: list[PageDocument] = []
    for item in raw_pages:
        docs.append(
            PageDocument(
                source_file=file_path.name,
                page_number=int(item["page_number"]),
                raw_text=item.get("text", ""),
                ocr_backend="macos_vision",
            )
        )
    return docs


def _ocr_with_tesseract(file_path: Path) -> list[PageDocument]:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "pytesseract and Pillow are required for the Tesseract backend."
        ) from exc

    ext = file_path.suffix.lower()
    docs: list[PageDocument] = []

    if ext == ".pdf":
        try:
            from pdf2image import convert_from_path
        except ImportError as exc:
            raise RuntimeError(
                "pdf2image (and poppler) are required to OCR PDFs with Tesseract."
            ) from exc

        images = convert_from_path(str(file_path), dpi=200)
        for idx, img in enumerate(images, start=1):
            text = pytesseract.image_to_string(img)
            docs.append(
                PageDocument(
                    source_file=file_path.name,
                    page_number=idx,
                    raw_text=text,
                    ocr_backend="tesseract",
                )
            )
    else:
        img = Image.open(file_path)
        text = pytesseract.image_to_string(img)
        docs.append(
            PageDocument(
                source_file=file_path.name,
                page_number=1,
                raw_text=text,
                ocr_backend="tesseract",
            )
        )

    return docs


def discover_input_files(input_path: Path) -> list[Path]:
    """Return sorted list of supported PDF/image files from a file or folder."""
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {input_path.suffix}")
        return [input_path]

    if input_path.is_dir():
        files = sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            raise FileNotFoundError(
                f"No supported PDF or image files found in {input_path}"
            )
        return files

    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def load_and_extract(
    input_path: Path,
    backend: str = "auto",
) -> list[PageDocument]:
    """Run Step 1 (OCR) on a scanned PDF, page image, or directory of files."""
    files = discover_input_files(input_path)

    chosen_backend = backend
    if chosen_backend == "auto":
        if platform.system() == "Darwin" and shutil.which("clang"):
            chosen_backend = "macos_vision"
        else:
            chosen_backend = "tesseract"

    all_pages: list[PageDocument] = []
    image_page_counter = 0

    for file_path in files:
        if chosen_backend == "macos_vision":
            pages = _ocr_with_macos_vision(file_path)
        elif chosen_backend == "tesseract":
            pages = _ocr_with_tesseract(file_path)
        else:
            raise ValueError(f"Unknown OCR backend: {chosen_backend}")

        # If a directory contains multiple standalone page images, preserve sequential page numbering
        if file_path.suffix.lower() != ".pdf" and len(files) > 1:
            image_page_counter += 1
            for p in pages:
                p.page_number = image_page_counter

        all_pages.extend(pages)

    return all_pages
