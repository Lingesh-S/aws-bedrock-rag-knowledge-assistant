"""Keeps the Chroma collection in step with a folder of documents."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from rag_assistant.config import Settings
from rag_assistant.ingestion.chunking import split_documents
from rag_assistant.ingestion.loaders import LoadError, find_files, load_file

# Raise this when loading or chunking code changes, so existing files are indexed again.
FORMAT_VERSION = 2
BATCH_SIZE = 500


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    chunks_embedded: int = 0


def open_store(settings: Settings, embeddings: Embeddings) -> Chroma:
    client = chromadb.PersistentClient(
        # Chroma reuses connections by path text, so ".chroma" could open another folder's index.
        path=str(settings.chroma_dir.resolve()),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )
    return Chroma(
        client=client,
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def sync(root: Path, store: Chroma, chunk_size: int, chunk_overlap: int) -> SyncReport:
    """Embed new and changed files, skip the rest, and drop files that are gone."""
    files = find_files(root) if root.is_dir() else []
    if not files:
        # Going on would treat every indexed file as deleted.
        raise ValueError(f"no PDF, Markdown or text files in {root}")

    indexed = _indexed_chunks(store)
    report = SyncReport()
    for path in files:
        source = path.relative_to(root).as_posix()
        existing = indexed.pop(source, {})
        try:
            fingerprint = _fingerprint(path, chunk_size, chunk_overlap)
            if _is_complete(existing, fingerprint):
                report.unchanged.append(source)
                continue
            chunks = split_documents(load_file(path, root), chunk_size, chunk_overlap)
        except (LoadError, OSError) as error:
            report.failed[source] = str(error)
            continue

        ids = [_chunk_id(source, fingerprint, i) for i in range(len(chunks))]
        for chunk in chunks:
            chunk.metadata |= {"fingerprint": fingerprint, "chunk_count": len(chunks)}
        # Add before deleting: if embedding fails, the old version is still searchable.
        for start in range(0, len(chunks), BATCH_SIZE):
            end = start + BATCH_SIZE
            store.add_documents(chunks[start:end], ids=ids[start:end])
        _delete(store, existing.keys() - set(ids))

        report.chunks_embedded += len(chunks)
        (report.updated if existing else report.added).append(source)

    for source, chunks in indexed.items():
        _delete(store, chunks.keys())
        report.deleted.append(source)
    return report


def _indexed_chunks(store: Chroma) -> dict[str, dict[str, dict]]:
    """Stored chunk metadata as {source: {chunk id: metadata}}."""
    data = store.get(include=["metadatas"])
    by_source = defaultdict(dict)
    for chunk_id, metadata in zip(data["ids"], data["metadatas"], strict=True):
        by_source[metadata["source"]][chunk_id] = metadata
    return by_source


def _is_complete(existing: dict[str, dict], fingerprint: str) -> bool:
    """False for changed files and for files whose last ingest was cut short."""
    return bool(existing) and all(
        m["fingerprint"] == fingerprint and m["chunk_count"] == len(existing)
        for m in existing.values()
    )


def _fingerprint(path: Path, chunk_size: int, chunk_overlap: int) -> str:
    digest = hashlib.sha256(f"{FORMAT_VERSION}:{chunk_size}:{chunk_overlap}:".encode())
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _chunk_id(source: str, fingerprint: str, index: int) -> str:
    return hashlib.sha256(f"{source}:{fingerprint}:{index}".encode()).hexdigest()[:32]


def _delete(store: Chroma, ids) -> None:
    ids = list(ids)
    for start in range(0, len(ids), BATCH_SIZE):
        store.delete(ids=ids[start : start + BATCH_SIZE])
