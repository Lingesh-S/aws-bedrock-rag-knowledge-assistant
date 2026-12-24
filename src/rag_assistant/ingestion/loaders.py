"""Reads PDF, Markdown and text files into documents with page or section metadata."""

import re
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
from pypdf import PdfReader

SUPPORTED = {".pdf", ".md", ".txt"}
EDGE_LINES = 2  # running headers and footers sit in the first or last lines of a page
MIN_REPEATS = 3


class LoadError(ValueError):
    """A file that cannot be ingested, with a reason to show the user."""


def find_files(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    )


def load_file(path: Path, root: Path) -> list[Document]:
    """One document per PDF page or Markdown section, or one for a whole text file."""
    base = {"source": path.relative_to(root).as_posix(), "title": path.stem}
    try:
        if path.suffix.lower() == ".pdf":
            documents = _load_pdf(path, base)
        else:
            documents = _load_text(path, base)
    except LoadError:
        raise
    except Exception as error:  # parsers raise many different types on damaged files
        raise LoadError(f"cannot be read: {error}") from error

    documents = [d for d in documents if d.page_content.strip()]
    if not documents:
        raise LoadError("no text found (a scanned PDF needs OCR first)")
    return documents


def _load_pdf(path: Path, base: dict) -> list[Document]:
    with PdfReader(path) as reader:
        if reader.is_encrypted and not reader.decrypt(""):
            raise LoadError("password protected")
        title = (reader.metadata.title if reader.metadata else None) or ""
        pages = clean_pages([page.extract_text() for page in reader.pages])
    if title.strip():
        base = {**base, "title": title.strip()}
    return [Document(text, metadata={**base, "page": n}) for n, text in enumerate(pages, start=1)]


def _load_text(path: Path, base: dict) -> list[Document]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() != ".md":
        return [Document(text, metadata=base)]

    splitter = MarkdownHeaderTextSplitter(
        [("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
    )
    documents = []
    for part in splitter.split_text(text):
        section = " > ".join(part.metadata.values())
        metadata = {**base, "section": section} if section else base
        documents.append(Document(part.page_content, metadata=metadata))
    return documents


def clean_pages(pages: list[str]) -> list[str]:
    """Remove page numbers and running headers, which would otherwise repeat in every chunk."""
    page_lines = []
    for text in pages:
        lines = (re.sub(r"[^\S\n]+", " ", line).strip() for line in text.splitlines())
        page_lines.append([line for line in lines if line])

    seen = Counter(
        line for lines in page_lines for line in {*lines[:EDGE_LINES], *lines[-EDGE_LINES:]}
    )
    needed = max(MIN_REPEATS, len(pages) / 2)
    repeated = {line for line, count in seen.items() if count >= needed}

    cleaned = []
    for number, lines in enumerate(page_lines, start=1):
        last = len(lines) - EDGE_LINES
        cleaned.append(
            "\n".join(
                line
                for i, line in enumerate(lines)
                if not ((i < EDGE_LINES or i >= last) and (line == str(number) or line in repeated))
            )
        )
    return cleaned
