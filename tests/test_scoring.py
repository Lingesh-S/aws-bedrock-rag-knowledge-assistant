import pytest
from evaluation.scoring import cites_right_page, has_facts, interval, judge_quality, summarise


@pytest.mark.parametrize(
    ("text", "facts", "expected"),
    [
        ("Losses were $7.2 billion.", [["$7.2 billion"]], True),
        ("It is NOT  required.", [["optional", "not required"]], True),
        ("Records are kept for 5 years.", [["five years", "5 years"]], True),
        ("They look malnourished.", [["malnourish"]], True),
        ("Students only.", [["student"], ["housewife"]], False),
        ("Over $10,000 in cash.", [["10"]], False),
        ("The limit is $50,000.50.", [["$50,000"]], False),
        ("It lists 10 red flags.", [["10", "ten"]], True),
        ("They don’t have to.", [["don't have to"]], True),
        ("It is often used.", [["ten"]], False),
    ],
)
def test_facts_are_found_in_the_answer(text, facts, expected):
    assert has_facts(text, facts) is expected


def test_one_right_page_is_enough():
    item = {"source": "a.pdf", "pages": [2, 3]}
    assert cites_right_page([("a.pdf", 9), ("a.pdf", 3)], item)
    assert not cites_right_page([("b.pdf", 3)], item)
    assert not cites_right_page([], item)


def test_interval_is_wide_for_a_small_perfect_score():
    low, high = interval(10, 10)
    assert low == pytest.approx(0.722, abs=0.001)
    assert high == 1


def test_interval_of_nothing_is_everything():
    assert interval(0, 0) == (0, 1)


def record(kind, answered, text="", pages=(), supported=(), error=None):
    return {
        "question": "q",
        "kind": kind,
        "answered": answered,
        "text": text,
        "sentences": [
            {"text": "s", "quote": "q", "source": "a.pdf", "page": p, "supported": s}
            for p, s in zip(pages, supported, strict=True)
        ],
        "dropped": 0,
        "seconds": 2.0,
        "error": error,
    }


ITEM = {"kind": "question", "question": "q", "source": "a.pdf", "pages": [1], "facts": [["yes"]]}


def test_summary_counts_each_measure_over_the_right_questions():
    pairs = [
        (ITEM, record("question", True, "yes", [1, 2], [True, False])),
        (ITEM, record("question", True, "no", [1], [True])),
        (ITEM, record("question", False)),
        ({"kind": "unanswerable"}, record("unanswerable", False)),
        ({"kind": "unanswerable"}, record("unanswerable", True, "x", [1], [True])),
    ]
    s = summarise(pairs)
    assert s["answered"] == (2, 3)
    assert s["correct"] == (1, 3)
    assert s["right_page"] == (2, 2)
    assert s["refused"] == (1, 2)
    assert s["faithful"] == (3, 4)


def test_an_error_is_not_counted_as_a_correct_refusal():
    pairs = [({"kind": "unanswerable"}, record("unanswerable", False, error="timeout"))]
    assert summarise(pairs)["refused"] == (0, 1)
    assert summarise(pairs)["errors"] == 1


def test_sentences_that_were_not_judged_are_left_out():
    pairs = [(ITEM, record("question", True, "yes", [1, 1], [None, True]))]
    assert summarise(pairs)["faithful"] == (1, 1)


def test_judge_quality_separates_the_two_kinds_of_mistake():
    q = judge_quality(expected=[True, True, False, False], given=[True, False, True, True])
    assert q == {"agreed": (1, 4), "wrongly_accepted": (2, 2), "wrongly_rejected": (1, 2)}
