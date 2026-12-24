"""Turns a question into an answer whose every sentence has a checked citation."""

from dataclasses import dataclass, field

from rag_assistant.config import Settings
from rag_assistant.generation.citations import find_quote
from rag_assistant.generation.model import StructuredModel
from rag_assistant.generation.prompt import SYSTEM, build_prompt
from rag_assistant.providers import get_chat_model
from rag_assistant.retrieval.retriever import Retriever, SearchResult, open_retriever

DONT_KNOW = "I don't know. The documents do not answer this question."


@dataclass(frozen=True)
class Citation:
    number: int
    source: str
    title: str
    page: int | None
    section: str | None
    quote: str


@dataclass(frozen=True)
class Answer:
    question: str
    answered: bool
    text: str
    citations: list[Citation] = field(default_factory=list)
    dropped_claims: int = 0  # claims whose quote was not in the sources
    input_tokens: int = 0
    output_tokens: int = 0


class Answerer:
    def __init__(self, retriever: Retriever, model: StructuredModel, top_k: int, min_score: float):
        self._retriever = retriever
        self._model = model
        self._top_k = top_k
        self._min_score = min_score

    def ask(self, question: str) -> Answer:
        results = self._retriever.search(question, top_k=self._top_k)
        if not results or results[0].score < self._min_score:
            return Answer(question, answered=False, text=DONT_KNOW)

        generation = self._model.generate(SYSTEM, build_prompt(question, results))
        claims = generation.answer.claims if generation.answer.answerable else []
        sentences, citations = _cite(claims, results)
        return Answer(
            question,
            answered=bool(sentences),
            text=" ".join(sentences) or DONT_KNOW,
            citations=citations,
            dropped_claims=len(claims) - len(sentences),
            input_tokens=generation.input_tokens,
            output_tokens=generation.output_tokens,
        )


def _cite(claims, results: list[SearchResult]) -> tuple[list[str], list[Citation]]:
    """Keep the claims whose quote is real, and number the pages in the order they are used."""
    texts = [result.text for result in results]
    sentences: list[str] = []
    citations: dict[tuple, Citation] = {}
    for claim in claims:
        index = find_quote(claim.quote, texts, preferred=claim.source - 1)
        if index is None:
            continue
        found = results[index]
        place = (found.source, found.page, found.section)
        if place not in citations:
            citations[place] = Citation(
                len(citations) + 1,
                found.source,
                found.title,
                found.page,
                found.section,
                claim.quote,
            )
        sentences.append(f"{claim.statement.strip()} [{citations[place].number}]")
    return sentences, list(citations.values())


def open_answerer(settings: Settings) -> Answerer:
    return Answerer(
        open_retriever(settings),
        StructuredModel(get_chat_model(settings)),
        top_k=settings.top_k,
        min_score=settings.min_score,
    )
