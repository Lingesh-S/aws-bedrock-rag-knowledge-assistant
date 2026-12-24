"""Measures what each retrieval step adds, on the sample documents.

Run: uv run rag-ingest data/sample
     uv run python -m evaluation.compare_retrieval
"""

import json
import statistics
import time
from pathlib import Path

from rag_assistant.config import Settings
from rag_assistant.retrieval.retriever import MODES, Retriever, open_retriever

QUESTIONS = Path(__file__).with_name("retrieval_questions.json")


def first_relevant_rank(found: list[tuple[str, int | None]], item: dict) -> int | None:
    """Position of the first result from a page that answers the question."""
    for rank, (source, page) in enumerate(found, start=1):
        if source == item["source"] and page in item["pages"]:
            return rank
    return None


def summarise(ranks: list[int | None]) -> dict[str, float]:
    total = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks if r) / total,
        "hit@5": sum(r <= 5 for r in ranks if r) / total,
        "mrr@10": sum(1 / r for r in ranks if r and r <= 10) / total,
    }


def compare(retriever: Retriever, questions: list[dict]) -> None:
    print("| Mode | Hit@1 | Hit@5 | MRR@10 | Median time |")
    print("|---|---|---|---|---|")
    missed = []
    for mode in MODES:
        ranks, times = [], []
        for item in questions:
            start = time.perf_counter()
            results = retriever.search(item["question"], mode=mode, top_k=10)
            times.append(time.perf_counter() - start)
            rank = first_relevant_rank([(r.source, r.page) for r in results], item)
            ranks.append(rank)
            if not rank or rank > 5:
                missed.append(f"- {mode}: {item['question']} (rank {rank or 'over 10'})")
        s = summarise(ranks)
        print(
            f"| {mode} | {s['hit@1']:.0%} | {s['hit@5']:.0%} | {s['mrr@10']:.2f} "
            f"| {statistics.median(times) * 1000:.0f} ms |"
        )
    if missed:
        print("\nNot in the top 5:", *missed, sep="\n")


def main() -> None:
    questions = json.loads(QUESTIONS.read_text("utf-8"))
    settings = Settings()
    retriever = open_retriever(settings)
    retriever.search("warm up the models")

    print(f"Embeddings: {settings.embedding_model}, reranker: {settings.reranker_model}")
    for kind, title in [("question", "Questions"), ("reference", "Reference lookups")]:
        chosen = [q for q in questions if q["kind"] == kind]
        print(f"\n## {title} ({len(chosen)})\n")
        compare(retriever, chosen)


if __name__ == "__main__":
    main()
