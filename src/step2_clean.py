"""Step 2: Clean — Normalize OCR text and remove noise.

Removes:
  - Extra whitespace and hyphenated line-break artifacts
  - Repeated headers and footers across pages
  - Standalone page numbers (e.g., 'Page 1 of 6', '- 2 -', bare page digits)
  - Duplicate lines and duplicate sentences/paragraphs
  - Unicode inconsistencies (NFKC + smart punctuation normalization)
Preserves page_number and source_file metadata on every page.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

from src.step1_ocr import PageDocument


@dataclass
class CleanedPage:
    """Represents a cleaned page with preserved page number."""

    source_file: str
    page_number: int
    raw_text: str
    clean_text: str


@dataclass
class CleaningStats:
    """Summary metrics reported for Step 2."""

    pages_processed: int
    raw_chars: int
    clean_chars: int
    headers_footers_removed: int
    page_numbers_removed: int
    duplicates_removed: int


PAGE_NUMBER_PATTERNS = [
    re.compile(r"^\s*page\s+\d+(\s*(of|/)\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-–—|•]?\s*\d{1,4}\s*[-–—|•]?\s*$"),
    re.compile(r"^\s*\d{1,4}\s*/\s*\d{1,4}\s*$"),
]

FOOTER_INLINE_PATTERN = re.compile(
    r"copyright\s*[©(c)]?\s*\d{4}.*|internal use only|confidential",
    re.IGNORECASE,
)


def _normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\r\n": "\n",
        "\r": "\n",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Fix common sans-serif OCR confusion of "AI" as "Al" in clear AI contexts
    text = text.replace("(Al)", "(AI)")
    text = re.sub(
        r"\bAl\b(?=\s+(?:is|as|learns|can|was|will|approaches|systems|models|tools))",
        "AI",
        text,
    )
    return text


def _template_key(line: str) -> str:
    """Mask numbers and normalize spacing to detect repeated headers/footers."""
    key = re.sub(r"\d+", "#", line.strip().lower())
    key = re.sub(r"\s+", " ", key)
    return key


def _is_page_number_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return any(pat.match(stripped) for pat in PAGE_NUMBER_PATTERNS)


def _detect_repeated_headers_footers(pages: list[PageDocument]) -> dict[str, set[str]]:
    """Detect lines that repeat in top-2 or bottom-2 lines across >=50% of pages."""
    by_source: dict[str, list[PageDocument]] = defaultdict(list)
    for page in pages:
        by_source[page.source_file].append(page)

    repeated: dict[str, set[str]] = {}
    for source, doc_pages in by_source.items():
        if len(doc_pages) < 2:
            repeated[source] = set()
            continue

        counts: Counter[str] = Counter()
        for page in doc_pages:
            lines = [ln.strip() for ln in _normalize_unicode(page.raw_text).splitlines() if ln.strip()]
            edge_lines = lines[:2] + lines[-2:]
            seen_on_page = {_template_key(ln) for ln in edge_lines if len(ln) >= 6}
            for key in seen_on_page:
                counts[key] += 1

        min_occurrences = max(2, int(len(doc_pages) * 0.5))
        repeated[source] = {k for k, c in counts.items() if c >= min_occurrences}

    return repeated


def clean_pages(pages: list[PageDocument]) -> tuple[list[CleanedPage], CleaningStats]:
    """Run Step 2 cleaning over all OCR-extracted pages."""
    repeated_edges = _detect_repeated_headers_footers(pages)

    cleaned_pages: list[CleanedPage] = []
    raw_chars = 0
    clean_chars = 0
    headers_footers_removed = 0
    page_numbers_removed = 0
    duplicates_removed = 0

    for page in pages:
        raw_chars += len(page.raw_text)
        text = _normalize_unicode(page.raw_text)

        # Repair hyphenated line breaks (e.g. "cross-\nregion" -> "cross-region" or "encryp-\nted")
        text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

        raw_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
        non_empty_lines = [ln for ln in raw_lines if ln]
        repeated_keys = repeated_edges.get(page.source_file, set())

        filtered_lines: list[str] = []
        seen_lines_lower: set[str] = set()

        for idx, line in enumerate(non_empty_lines):
            is_edge = idx < 2 or idx >= len(non_empty_lines) - 2
            tkey = _template_key(line)

            # 1. Remove standalone page numbers
            if _is_page_number_line(line):
                page_numbers_removed += 1
                continue

            # 2. Remove repeated headers / footers detected across pages
            if is_edge and tkey in repeated_keys:
                headers_footers_removed += 1
                continue

            # 3. Remove explicit copyright / confidentiality edge lines
            if is_edge and FOOTER_INLINE_PATTERN.search(line):
                headers_footers_removed += 1
                continue

            # 4. Remove exact duplicate lines within the page
            norm_line = line.lower()
            if norm_line in seen_lines_lower and len(norm_line) > 15:
                duplicates_removed += 1
                continue
            seen_lines_lower.add(norm_line)

            filtered_lines.append(line)

        # Rejoin wrapped OCR lines into coherent prose while preserving section headings
        rebuilt_paragraphs: list[str] = []
        buffer: list[str] = []

        for line in filtered_lines:
            is_heading = bool(re.match(r"^(section\s+\d+|chapter\s+\d+|\d+\.\s+[A-Z])", line, re.IGNORECASE))
            if is_heading and buffer:
                rebuilt_paragraphs.append(" ".join(buffer))
                buffer = [line]
                rebuilt_paragraphs.append(" ".join(buffer))
                buffer = []
            elif is_heading:
                rebuilt_paragraphs.append(line)
            else:
                buffer.append(line)
                if line.endswith((".", "!", "?")) and len(" ".join(buffer)) > 140:
                    rebuilt_paragraphs.append(" ".join(buffer))
                    buffer = []
        if buffer:
            rebuilt_paragraphs.append(" ".join(buffer))

        # Deduplicate repeated sentences across the page
        deduped_paragraphs: list[str] = []
        seen_sentences: set[str] = set()
        for para in rebuilt_paragraphs:
            sentences = re.split(r"(?<=[.!?])\s+", para.strip())
            kept_sentences: list[str] = []
            for sent in sentences:
                s_clean = re.sub(r"\s+", " ", sent).strip()
                if not s_clean:
                    continue
                s_key = s_clean.lower()
                if s_key in seen_sentences and len(s_key) > 20:
                    duplicates_removed += 1
                    continue
                seen_sentences.add(s_key)
                kept_sentences.append(s_clean)
            if kept_sentences:
                deduped_paragraphs.append(" ".join(kept_sentences))

        final_text = "\n\n".join(deduped_paragraphs)
        final_text = re.sub(r"[ \t]+", " ", final_text)
        final_text = re.sub(r"\n{3,}", "\n\n", final_text).strip()

        clean_chars += len(final_text)
        cleaned_pages.append(
            CleanedPage(
                source_file=page.source_file,
                page_number=page.page_number,
                raw_text=page.raw_text,
                clean_text=final_text,
            )
        )

    stats = CleaningStats(
        pages_processed=len(pages),
        raw_chars=raw_chars,
        clean_chars=clean_chars,
        headers_footers_removed=headers_footers_removed,
        page_numbers_removed=page_numbers_removed,
        duplicates_removed=duplicates_removed,
    )
    return cleaned_pages, stats
