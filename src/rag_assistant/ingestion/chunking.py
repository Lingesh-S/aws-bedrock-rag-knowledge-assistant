"""Splits documents into chunks that each say where they came from."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Whitespace after a full stop, unless a capital comes before it, as in "U.S. banks".
SENTENCE_END = r"(?<=[^A-Z]\.)\s+"


def split_documents(
    documents: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """Each input is split on its own, so a chunk never covers two pages."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[r"\n\n", SENTENCE_END, r"\n", " ", ""],
        is_separator_regex=True,
        keep_separator="end",
    )
    return [
        Document(f"{_header(doc.metadata)}\n\n{text}", metadata=dict(doc.metadata))
        for doc in documents
        for text in splitter.split_text(doc.page_content)
    ]


def _header(metadata: dict) -> str:
    parts = [f"Document: {metadata['title']}"]
    if "section" in metadata:
        parts.append(f"Section: {metadata['section']}")
    if "page" in metadata:
        parts.append(f"Page: {metadata['page']}")
    return " | ".join(parts)
