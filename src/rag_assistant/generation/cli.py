"""rag-ask: answer a question from the indexed documents."""

import argparse
import sys

from rag_assistant.config import Settings
from rag_assistant.console import prepare_console
from rag_assistant.errors import EXPECTED_ERRORS, explain
from rag_assistant.generation.answerer import open_answerer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-ask", description="Answer a question from the indexed documents."
    )
    parser.add_argument("question")
    question = parser.parse_args(argv).question
    prepare_console()

    settings = Settings()
    try:
        answer = open_answerer(settings).ask(question)
    except EXPECTED_ERRORS as error:
        print(f"Error: {explain(error, settings)}", file=sys.stderr)
        return 2

    print(f"\n{answer.text}\n")
    for c in answer.citations:
        place = f"page {c.page}" if c.page else c.section or "whole file"
        print(f'[{c.number}] {c.source}, {place}\n    "{" ".join(c.quote.split())}"')
    print(f"\n{settings.chat_model}: {answer.input_tokens} tokens in, {answer.output_tokens} out")
    if answer.dropped_claims:
        print(f"{answer.dropped_claims} claim(s) removed: the quote was not in the documents")
    return 0


if __name__ == "__main__":
    sys.exit(main())
