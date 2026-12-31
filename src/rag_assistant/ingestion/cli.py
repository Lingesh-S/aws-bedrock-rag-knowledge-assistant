"""rag-ingest: load a folder of documents into the vector store."""

import argparse
import sys
from pathlib import Path

from rag_assistant.config import Settings
from rag_assistant.console import prepare_console
from rag_assistant.errors import EXPECTED_ERRORS, explain
from rag_assistant.ingestion.index import open_store, sync
from rag_assistant.providers import get_embeddings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-ingest",
        description="Load PDF, Markdown and text files. The index is made to match the folder: "
        "files no longer in it are removed.",
    )
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args(argv).folder

    prepare_console()
    settings = Settings()
    print(f"Provider: {settings.provider}, embeddings: {settings.embedding_model}")
    try:
        store = open_store(settings, get_embeddings(settings))
        report = sync(folder, store, settings.chunk_size, settings.chunk_overlap)
    except EXPECTED_ERRORS as error:
        print(f"Error: {explain(error, settings)}", file=sys.stderr)
        return 2

    print(
        f"{len(report.added)} added, {len(report.updated)} updated, "
        f"{len(report.unchanged)} unchanged, {len(report.deleted)} deleted, "
        f"{report.chunks_embedded} chunks embedded"
    )
    for source, reason in report.failed.items():
        print(f"Failed: {source}: {reason}", file=sys.stderr)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
