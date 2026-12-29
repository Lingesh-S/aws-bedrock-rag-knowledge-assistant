import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_assistant.ingestion.index import open_store
from rag_assistant.retrieval.fusion import reciprocal_rank_fusion
from rag_assistant.retrieval.keyword import KeywordIndex
from rag_assistant.retrieval.retriever import Retriever

TEXTS = {
    "sar": "Mark the check box in SAR Field 38(h) on the form.",
    "other": "Select SAR Field 38(n) for value transfer.",
    "id": "Include the key term FIN-2020-A008 in the narrative.",
    "owner": "The trustee is the beneficial owner of the shares.",
    "scam": "Victims lost money in digital asset scams.",
}


def documents():
    return [
        Document(
            f"Document: Guide | Page: {n}\n\n{text}",
            id=key,
            metadata={"source": "guide.pdf", "title": "Guide", "page": n},
        )
        for n, (key, text) in enumerate(TEXTS.items(), start=1)
    ]


class OwnerEmbeddings(Embeddings):
    """Places every question next to the "owner" chunk, whatever words it uses."""

    def embed_documents(self, texts):
        return [[1.0, 0.1] if "trustee" in t else [0.1, 1.0] for t in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class PrefersScams:
    def score(self, query, texts):
        return [1.0 if "scams" in t else 0.0 for t in texts]


@pytest.fixture
def retriever(settings):
    store = open_store(settings, OwnerEmbeddings())
    store.add_documents(documents(), ids=list(TEXTS))
    return Retriever(store, PrefersScams(), candidates=5)


def ids(results):
    return [r.id for r in results]


# Keyword search


def test_keyword_search_tells_apart_similar_form_fields():
    assert KeywordIndex(documents()).search("what is 38(h)", k=1) == ["sar"]


def test_keyword_search_finds_document_numbers():
    assert KeywordIndex(documents()).search("fin-2020-a008", k=1) == ["id"]


def test_keyword_search_matches_other_forms_of_a_word():
    assert KeywordIndex(documents()).search("scam", k=1) == ["scam"]


def test_keyword_search_leaves_out_chunks_with_no_match():
    assert KeywordIndex(documents()).search("trustee", k=5) == ["owner"]


@pytest.mark.parametrize("query", ["zebra", "what is the", "?!"])
def test_keyword_search_can_find_nothing(query):
    assert KeywordIndex(documents()).search(query, k=5) == []


# Rank fusion


def test_fusion_prefers_results_found_by_both_searches():
    assert reciprocal_rank_fusion([["a", "both"], ["b", "both"]])[0] == "both"


def test_fusion_keeps_results_found_by_only_one_search():
    assert set(reciprocal_rank_fusion([["a"], ["b"]])) == {"a", "b"}


def test_fusion_uses_the_rank_and_not_only_the_count():
    assert reciprocal_rank_fusion([["a", "b"], ["a", "b"]]) == ["a", "b"]


# Retriever


def test_vector_mode_uses_the_embeddings(retriever):
    assert ids(retriever.search("zebra", mode="vector", top_k=1)) == ["owner"]


def test_keyword_mode_uses_the_words(retriever):
    assert ids(retriever.search("38(h)", mode="keyword", top_k=1)) == ["sar"]


def test_hybrid_mode_returns_results_from_both(retriever):
    assert {"owner", "sar"} <= set(ids(retriever.search("38(h)", mode="hybrid", top_k=3)))


def test_reranked_mode_is_the_default_and_uses_the_reranker(retriever):
    results = retriever.search("38(h)", top_k=2)
    assert results[0].id == "scam"
    assert results[0].score == 1.0


def test_question_without_known_words_still_finds_something(retriever):
    assert ids(retriever.search("zebra", mode="hybrid", top_k=1)) == ["owner"]


def test_result_has_what_a_citation_needs(retriever):
    [result] = retriever.search("38(h)", mode="keyword", top_k=1)
    assert (result.source, result.page, result.title) == ("guide.pdf", 1, "Guide")
    assert result.text == TEXTS["sar"]


def test_top_k_limits_the_results(retriever):
    assert len(retriever.search("SAR field", top_k=2)) == 2


def test_empty_question_is_an_error(retriever):
    with pytest.raises(ValueError, match="question"):
        retriever.search("   ")


def test_empty_index_is_an_error(store):
    with pytest.raises(ValueError, match="rag-ingest"):
        Retriever(store, PrefersScams())


def test_documents_are_listed_with_their_number_of_chunks(retriever):
    assert retriever.documents == [{"source": "guide.pdf", "title": "Guide", "chunks": 5}]
