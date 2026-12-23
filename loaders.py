"""
Multi-format document loaders.

Each loader returns a list of (text, page_or_section_label) pairs so chunking
can preserve provenance information.
"""

from __future__ import annotations

import io
import os
from collections.abc import Iterable

from exceptions import UnsupportedFormat

PageBlock = tuple[str, str]  # (text, page_or_section_label)


# ---------------------------------------------------------------------------
# Individual loaders
# ---------------------------------------------------------------------------

def load_pdf(data: bytes) -> list[PageBlock]:
    """Load a PDF, returning one block per page."""
    import fitz  # PyMuPDF

    blocks: list[PageBlock] = []
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        for i, page in enumerate(doc, start=1):
            text = page.get_text() or ""
            if text.strip():
                blocks.append((text, f"page-{i}"))
    finally:
        doc.close()
    return blocks


def load_docx(data: bytes) -> list[PageBlock]:
    """Load a .docx using python-docx. One block per heading-bounded section."""
    from docx import Document

    doc = Document(io.BytesIO(data))
    blocks: list[PageBlock] = []
    current_label = "section-1"
    current_buf: list[str] = []
    section_idx = 1

    def flush():
        if current_buf:
            blocks.append(("\n".join(current_buf).strip(), current_label))

    for para in doc.paragraphs:
        text = (para.text or "").strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style else ""
        if style.startswith("heading"):
            flush()
            current_buf = [text]
            section_idx += 1
            current_label = f"section-{section_idx}: {text[:60]}"
        else:
            current_buf.append(text)
    flush()
    if not blocks and doc.paragraphs:
        # Fallback: single block.
        text = "\n".join(p.text for p in doc.paragraphs if p.text)
        if text.strip():
            blocks.append((text, "section-1"))
    return blocks


def load_txt(data: bytes) -> list[PageBlock]:
    text = data.decode("utf-8", errors="replace")
    return [(text, "text-1")] if text.strip() else []


def load_md(data: bytes) -> list[PageBlock]:
    text = data.decode("utf-8", errors="replace")
    if not text.strip():
        return []
    # Split on top-level markdown headings to preserve structure.
    blocks: list[PageBlock] = []
    current_label = "intro"
    current_buf: list[str] = []
    section_idx = 0

    def flush():
        if current_buf:
            joined = "\n".join(current_buf).strip()
            if joined:
                blocks.append((joined, current_label))

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            flush()
            section_idx += 1
            heading = stripped.lstrip("#").strip()
            current_label = f"section-{section_idx}: {heading[:60]}"
            current_buf = [stripped]
        else:
            current_buf.append(line)
    flush()
    if not blocks:
        blocks.append((text, "section-1"))
    return blocks


def load_html(data: bytes) -> list[PageBlock]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "lxml")
    # Drop noisy elements
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    blocks: list[PageBlock] = []
    section_idx = 0
    current_label = "section-1"
    current_buf: list[str] = []

    def flush():
        if current_buf:
            joined = "\n".join(current_buf).strip()
            if joined:
                blocks.append((joined, current_label))

    for el in soup.descendants:
        if getattr(el, "name", None) in ("h1", "h2", "h3"):
            flush()
            section_idx += 1
            heading = el.get_text(strip=True)
            current_label = f"section-{section_idx}: {heading[:60]}"
            current_buf = [heading]
        elif getattr(el, "name", None) in ("p", "li"):
            text = el.get_text(" ", strip=True)
            if text:
                current_buf.append(text)
    flush()
    if not blocks:
        text = soup.get_text("\n", strip=True)
        if text:
            blocks.append((text, "section-1"))
    return blocks


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_EXT_MAP = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
    ".md": load_md,
    ".markdown": load_md,
    ".html": load_html,
    ".htm": load_html,
}


def supported_extensions() -> Iterable[str]:
    return _EXT_MAP.keys()


def load_document(filename: str, data: bytes) -> list[PageBlock]:
    """Dispatch to the right loader based on filename extension."""
    _, ext = os.path.splitext((filename or "").lower())
    fn = _EXT_MAP.get(ext)
    if not fn:
        raise UnsupportedFormat(f"Unsupported file extension: {ext or '(none)'}")
    return fn(data)
