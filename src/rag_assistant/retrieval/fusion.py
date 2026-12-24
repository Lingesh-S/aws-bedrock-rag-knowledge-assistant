"""Combines several ranked lists into one."""

from collections import defaultdict


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Order ids by the sum of 1 / (k + rank) over the lists they appear in.

    Only ranks are used, because vector distances and BM25 scores are on different scales.
    A larger k makes the top ranks count less; 60 is the value from the original paper.
    """
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)
