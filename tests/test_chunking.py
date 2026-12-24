from langchain_core.documents import Document

from rag_assistant.ingestion.chunking import split_documents


def page(text, **metadata):
    return Document(page_content=text, metadata={"source": "a.pdf", "title": "a", **metadata})


def test_chunks_respect_the_size_limit_and_keep_their_page():
    chunks = split_documents([page("word " * 200, page=3)], chunk_size=300, chunk_overlap=30)
    assert len(chunks) > 1
    assert all(c.metadata["page"] == 3 for c in chunks)
    assert all(len(c.page_content.split("\n\n", 1)[1]) <= 300 for c in chunks)


def test_chunk_starts_with_a_header_saying_where_it_is_from():
    [chunk] = split_documents([page("body", page=3)], chunk_size=300, chunk_overlap=30)
    assert chunk.page_content == "Document: a | Page: 3\n\nbody"


def test_header_includes_the_section():
    [chunk] = split_documents([page("body", section="Guide > Limits")], 300, 30)
    assert chunk.page_content == "Document: a | Section: Guide > Limits\n\nbody"


def test_chunks_never_mix_two_pages():
    chunks = split_documents([page("one", page=1), page("two", page=2)], 300, 30)
    assert [c.metadata["page"] for c in chunks] == [1, 2]


def test_does_not_split_after_an_abbreviation():
    text = "Tools for U.S. banks are listed below. " + "The next sentence is here. " * 3
    chunks = split_documents([page(text)], chunk_size=60, chunk_overlap=0)
    assert chunks[0].page_content.endswith("Tools for U.S. banks are listed below.")


def test_splits_between_sentences_when_it_can():
    text = "First sentence here. Second sentence here. Third sentence here."
    chunks = split_documents([page(text)], chunk_size=45, chunk_overlap=0)
    assert [c.page_content.split("\n\n", 1)[1] for c in chunks] == [
        "First sentence here. Second sentence here.",
        "Third sentence here.",
    ]


def test_a_sentence_too_long_for_the_first_chunk_is_not_cut_at_an_abbreviation():
    text = "Short opening line. Reminder of the tools for U.S. financial institutions today."
    chunks = split_documents([page(text)], chunk_size=65, chunk_overlap=0)
    assert not any(c.page_content.endswith("U.S.") for c in chunks)
