import json
import re
from functools import cache
from pathlib import Path

import pytest
from evaluation.compare_retrieval import first_relevant_rank, summarise

from rag_assistant.ingestion.loaders import load_file

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "data" / "sample"
QUESTIONS = [
    item
    for item in json.loads((ROOT / "evaluation" / "questions.json").read_text("utf-8"))
    if item["kind"] != "unanswerable"
]


@cache
def pages(source):
    return {
        d.metadata["page"]: re.sub(r"\s+", " ", d.page_content)
        for d in load_file(SAMPLE / source, SAMPLE)
    }


@pytest.mark.parametrize("item", QUESTIONS, ids=lambda item: item["question"])
def test_labelled_pages_contain_the_answer(item):
    for page in item["pages"]:
        assert item["evidence"] in pages(item["source"])[page]


def test_rank_of_the_first_relevant_page():
    item = {"source": "a.pdf", "pages": [2, 3]}
    assert first_relevant_rank([("b.pdf", 2), ("a.pdf", 9), ("a.pdf", 3)], item) == 3
    assert first_relevant_rank([("b.pdf", 2)], item) is None


def test_summary_metrics():
    summary = summarise([1, 2, None, 6])
    assert summary["hit@1"] == 0.25
    assert summary["hit@5"] == 0.5
    assert summary["mrr@10"] == pytest.approx((1 + 1 / 2 + 1 / 6) / 4)
