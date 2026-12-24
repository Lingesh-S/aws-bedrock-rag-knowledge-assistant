"""BM25 keyword search, which finds exact terms that embeddings tend to blur."""

import re

import bm25s
import Stemmer
from bm25s.tokenization import STOPWORDS_EN
from langchain_core.documents import Document

# Form fields and legal sections such as "38(h)" stay whole. Everything else is a plain word.
TOKEN = re.compile(r"\d+\([a-z]\)|[a-z0-9]+")
STOPWORDS = {*STOPWORDS_EN, "what", "which", "who", "how", "when", "where", "why", "do", "does"}


class KeywordIndex:
    """Lives in memory. Building it takes well under a second for thousands of chunks."""

    def __init__(self, documents: list[Document]):
        self._stemmer = Stemmer.Stemmer("english")
        self._ids = [d.id for d in documents]
        tokens = [self._tokenize(d.page_content) for d in documents]
        self._vocabulary = {token for chunk in tokens for token in chunk}
        self._bm25 = bm25s.BM25()
        self._bm25.index(tokens, show_progress=False)

    def search(self, query: str, k: int) -> list[str]:
        """Ids of the best matches, leaving out chunks that share no word with the query."""
        tokens = [t for t in self._tokenize(query) if t in self._vocabulary]
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        best = scores.argsort(kind="stable")[::-1][:k]
        return [self._ids[i] for i in best if scores[i] > 0]

    def _tokenize(self, text: str) -> list[str]:
        words = [w for w in TOKEN.findall(text.lower()) if w not in STOPWORDS]
        return self._stemmer.stemWords(words)
