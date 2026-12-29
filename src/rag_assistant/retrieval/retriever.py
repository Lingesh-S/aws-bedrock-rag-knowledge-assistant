"""Finds the chunks that best match a question."""

from dataclasses import dataclass
from threading import Lock
from typing import Literal, Protocol, get_args

from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag_assistant.config import Settings
from rag_assistant.ingestion.index import open_store
from rag_assistant.providers import LocalReranker, get_embeddings
from rag_assistant.retrieval.fusion import reciprocal_rank_fusion
from rag_assistant.retrieval.keyword import KeywordIndex

Mode = Literal["vector", "keyword", "hybrid", "reranked"]
MODES: tuple[Mode, ...] = get_args(Mode)


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


@dataclass(frozen=True)
class SearchResult:
    id: str
    text: str
    source: str
    title: str
    page: int | None
    section: str | None
    score: float | None  # set by the reranker only; higher is better


class Retriever:
    """Reads the index once when created. Create a new one after ingesting documents."""

    def __init__(self, store: Chroma, reranker: Reranker | None, candidates: int = 20):
        data = store.get(include=["documents", "metadatas"])
        if not data["ids"]:
            raise ValueError("the index is empty, run rag-ingest first")
        self._documents = {
            chunk_id: Document(text, id=chunk_id, metadata=metadata)
            for chunk_id, text, metadata in zip(
                data["ids"], data["documents"], data["metadatas"], strict=True
            )
        }
        self._store = store
        self._lock = Lock()
        self._keywords = KeywordIndex(list(self._documents.values()))
        self._reranker = reranker
        self._candidates = candidates

    @property
    def documents(self) -> list[dict]:
        """Indexed files with their number of chunks."""
        files: dict[str, dict] = {}
        for document in self._documents.values():
            source, title = document.metadata["source"], document.metadata["title"]
            files.setdefault(source, {"source": source, "title": title, "chunks": 0})
            files[source]["chunks"] += 1
        return [files[source] for source in sorted(files)]

    def search(self, query: str, mode: Mode = "reranked", top_k: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("the question is empty")
        with self._lock:  # the API searches from several threads, and the models are shared
            return self._search(query, mode, top_k)

    def _search(self, query: str, mode: Mode, top_k: int) -> list[SearchResult]:
        depth = max(self._candidates, top_k)
        if mode == "vector":
            ids = self._vector_search(query, depth)
        elif mode == "keyword":
            ids = self._keywords.search(query, depth)
        else:
            ids = reciprocal_rank_fusion(
                [self._vector_search(query, depth), self._keywords.search(query, depth)]
            )[:depth]

        if mode != "reranked":
            return [self._result(chunk_id) for chunk_id in ids[:top_k]]

        scores = self._reranker.score(query, [self._documents[i].page_content for i in ids])
        ranked = sorted(zip(ids, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        return [self._result(chunk_id, score) for chunk_id, score in ranked[:top_k]]

    def _vector_search(self, query: str, k: int) -> list[str]:
        found = self._store.similarity_search(query, k=k)
        # Skip chunks added after this retriever read the index.
        return [d.id for d in found if d.id in self._documents]

    def _result(self, chunk_id: str, score: float | None = None) -> SearchResult:
        document = self._documents[chunk_id]
        metadata = document.metadata
        return SearchResult(
            id=chunk_id,
            text=document.page_content.split("\n\n", 1)[1],  # without the contextual header
            source=metadata["source"],
            title=metadata["title"],
            page=metadata.get("page"),
            section=metadata.get("section"),
            score=score,
        )


def open_retriever(settings: Settings) -> Retriever:
    return Retriever(
        open_store(settings, get_embeddings(settings)),
        LocalReranker(settings.reranker_model, settings.models_dir),
        candidates=settings.candidates,
    )
