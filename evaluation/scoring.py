"""Scores saved answers. Nothing here calls a model, so the same input gives the same score."""

import math
import re

Rate = tuple[int, int]  # hits, total


def has_facts(text: str, facts: list[list[str]]) -> bool:
    """True if every fact is in the text. A fact is a list of accepted wordings."""
    text = _simplify(text)
    return all(any(_contains(text, wording) for wording in fact) for fact in facts)


def _contains(text: str, wording: str) -> bool:
    wording = _simplify(wording)
    # Start at a word, so "ten" is not found in "often". A number must be the whole number,
    # so "10" is not found in "10,000". Word endings may differ: "malnourish", "malnourished".
    ending = r"(?!\d|[.,]\d)" if wording[-1].isdigit() else ""
    return re.search(rf"(?<![\w.,]){re.escape(wording)}{ending}", text) is not None


def _simplify(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split())


def cites_right_page(cited: list[tuple[str, int | None]], item: dict) -> bool:
    return any(source == item["source"] and page in item["pages"] for source, page in cited)


def interval(hits: int, total: int) -> tuple[float, float]:
    """95% Wilson interval: the range the true rate is likely in, given a small sample."""
    if total == 0:
        return (0, 1)
    z = 1.96
    rate = hits / total
    center = rate + z * z / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (max(0, (center - spread) / scale), min(1, (center + spread) / scale))


def summarise(pairs: list[tuple[dict, dict]]) -> dict:
    """Score (question, saved record) pairs."""
    answerable = [(q, r) for q, r in pairs if q["kind"] == "question"]
    unanswerable = [r for q, r in pairs if q["kind"] == "unanswerable"]
    answered = [(q, r) for q, r in answerable if r["answered"]]
    verdicts = [
        s["supported"] for _, r in pairs for s in r["sentences"] if s.get("supported") is not None
    ]
    return {
        "answered": (len(answered), len(answerable)),
        "correct": (sum(has_facts(r["text"], q["facts"]) for q, r in answered), len(answerable)),
        "right_page": (
            sum(
                cites_right_page([(s["source"], s["page"]) for s in r["sentences"]], q)
                for q, r in answered
            ),
            len(answered),
        ),
        "refused": (
            sum(not r["answered"] and not r["error"] for r in unanswerable),
            len(unanswerable),
        ),
        "faithful": (sum(verdicts), len(verdicts)),
        "errors": sum(bool(r["error"]) for _, r in pairs),
    }


def judge_quality(expected: list[bool], given: list[bool]) -> dict[str, Rate]:
    """Compare a judge with the labels. Wrongly accepting is the mistake that flatters a score."""
    pairs = list(zip(expected, given, strict=True))
    return {
        "agreed": (sum(e == g for e, g in pairs), len(pairs)),
        "wrongly_accepted": (sum(g for e, g in pairs if not e), sum(not e for e, _ in pairs)),
        "wrongly_rejected": (sum(not g for e, g in pairs if e), sum(e for e, _ in pairs)),
    }
