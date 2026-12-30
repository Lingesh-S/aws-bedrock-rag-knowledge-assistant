"""Turns a question into an answer whose every sentence has a checked citation."""

from collections.abc import Iterator
from dataclasses import dataclass, field

from rag_assistant.config import Settings
from rag_assistant.generation.citations import find_quote
from rag_assistant.generation.model import Generation, StructuredModel
from rag_assistant.generation.prompt import SYSTEM, build_prompt
from rag_assistant.generation.schema import Claim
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
class Searched:
    """The search is done and the model is about to read this many passages."""

    passages: int


@dataclass(frozen=True)
class Sentence:
    """One sentence of the answer. Its quote has been found in the documents."""

    text: str
    citation: Citation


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

    @property
    def documents(self) -> list[dict]:
        return self._retriever.documents

    def ask(self, question: str) -> Answer:
        *_, answer = self.stream(question)
        return answer

    def stream(self, question: str) -> Iterator[Searched | Sentence | Answer]:
        """Yield Searched, then each checked sentence, then the complete Answer."""
        results = self._retriever.search(question, top_k=self._top_k)
        if not results or results[0].score < self._min_score:
            yield Answer(question, answered=False, text=DONT_KNOW)
            return
        yield Searched(len(results))

        checker = _CitationChecker(results)
        sentences: list[str] = []
        claims = 0
        generation: Generation | None = None
        for event in self._model.stream(SYSTEM, build_prompt(question, results)):
            if isinstance(event, Generation):
                generation = event
                continue
            claims += 1
            if sentence := checker.check(event):
                sentences.append(sentence.text)
                yield sentence

        yield Answer(
            question,
            answered=bool(sentences),
            text=" ".join(sentences) or DONT_KNOW,
            citations=checker.citations,
            dropped_claims=claims - len(sentences),
            input_tokens=generation.input_tokens,
            output_tokens=generation.output_tokens,
        )


class _CitationChecker:
    """Accepts claims whose quote is real, and numbers the quotes in the order they are used."""

    def __init__(self, results: list[SearchResult]):
        self._results = results
        self._texts = [result.text for result in results]
        self._by_quote: dict[tuple, Citation] = {}

    @property
    def citations(self) -> list[Citation]:
        return list(self._by_quote.values())

    def check(self, claim: Claim) -> Sentence | None:
        index = find_quote(claim.quote, self._texts, preferred=claim.source - 1)
        if index is None:
            return None
        found = self._results[index]
        key = (found.source, found.page, found.section, claim.quote)
        if key not in self._by_quote:
            self._by_quote[key] = Citation(
                number=len(self._by_quote) + 1,
                source=found.source,
                title=found.title,
                page=found.page,
                section=found.section,
                quote=claim.quote,
            )
        citation = self._by_quote[key]
        return Sentence(f"{claim.statement.strip()} [{citation.number}]", citation)


def open_answerer(settings: Settings) -> Answerer:
    return Answerer(
        open_retriever(settings),
        StructuredModel(get_chat_model(settings)),
        top_k=settings.top_k,
        min_score=settings.min_score,
    )
