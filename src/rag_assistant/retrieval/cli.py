"""rag-search: show the chunks found for a question."""

import argparse
import sys

from rag_assistant.config import Settings
from rag_assistant.console import prepare_console
from rag_assistant.errors import EXPECTED_ERRORS, explain
from rag_assistant.retrieval.retriever import MODES, open_retriever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-search", description="Search the indexed documents.")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=MODES, default="reranked")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    prepare_console()

    settings = Settings()
    try:
        results = open_retriever(settings).search(args.question, args.mode, args.top_k)
    except EXPECTED_ERRORS as error:
        print(f"Error: {explain(error, settings)}", file=sys.stderr)
        return 2

    for number, result in enumerate(results, start=1):
        place = f"page {result.page}" if result.page else result.section or ""
        score = "" if result.score is None else f"  score {result.score:.2f}"
        preview = " ".join(result.text.split())[:200]
        print(f"{number}. {result.source} {place}{score}\n   {preview}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
