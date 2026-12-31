import pytest

from rag_assistant.ingestion.index import sync

LONG = "Structuring means splitting a transaction to avoid a report. " * 20


def run(docs_dir, store, chunk_size=300):
    return sync(docs_dir, store, chunk_size=chunk_size, chunk_overlap=30)


def stored(store):
    data = store.get()
    return dict(zip(data["ids"], data["metadatas"], strict=True))


def sources(store):
    return {m["source"] for m in stored(store).values()}


def test_new_files_are_added(docs_dir, store):
    (docs_dir / "a.txt").write_text(LONG)
    report = run(docs_dir, store)
    assert report.added == ["a.txt"]
    assert report.chunks_embedded == len(stored(store)) > 1


def test_second_run_embeds_nothing(docs_dir, store, embeddings):
    (docs_dir / "a.txt").write_text(LONG)
    run(docs_dir, store)
    before, embedded = stored(store), embeddings.texts_embedded
    report = run(docs_dir, store)
    assert report.unchanged == ["a.txt"]
    assert embeddings.texts_embedded == embedded
    assert stored(store) == before


def test_changed_file_replaces_its_old_chunks(docs_dir, store):
    (docs_dir / "a.txt").write_text(LONG)
    run(docs_dir, store)
    (docs_dir / "a.txt").write_text("short now")
    report = run(docs_dir, store)
    assert report.updated == ["a.txt"]
    assert [d.split("\n\n", 1)[1] for d in store.get()["documents"]] == ["short now"]


def test_deleted_file_is_removed(docs_dir, store):
    (docs_dir / "a.txt").write_text("a")
    (docs_dir / "b.txt").write_text("b")
    run(docs_dir, store)
    (docs_dir / "a.txt").unlink()
    assert run(docs_dir, store).deleted == ["a.txt"]
    assert sources(store) == {"b.txt"}


def test_same_name_in_two_folders_stays_separate(docs_dir, store):
    for folder in ["x", "y"]:
        (docs_dir / folder).mkdir()
        (docs_dir / folder / "a.txt").write_text("identical")
    run(docs_dir, store)
    assert sources(store) == {"x/a.txt", "y/a.txt"}


def test_changing_the_chunk_size_reindexes(docs_dir, store):
    (docs_dir / "a.txt").write_text(LONG)
    run(docs_dir, store)
    assert run(docs_dir, store, chunk_size=600).updated == ["a.txt"]


def test_interrupted_ingest_is_finished_next_time(docs_dir, store):
    (docs_dir / "a.txt").write_text(LONG)
    run(docs_dir, store)
    complete = stored(store)
    store.delete(ids=[list(complete)[0]])
    run(docs_dir, store)
    assert stored(store) == complete


@pytest.mark.parametrize("create", [True, False])
def test_empty_or_missing_folder_does_not_wipe_the_index(tmp_path, docs_dir, store, create):
    (docs_dir / "a.txt").write_text("a")
    run(docs_dir, store)
    wrong = tmp_path / "wrong"
    if create:
        wrong.mkdir()
    with pytest.raises(ValueError, match="wrong"):
        run(wrong, store)
    assert sources(store) == {"a.txt"}


def test_broken_file_keeps_its_old_chunks_and_others_still_load(docs_dir, store):
    (docs_dir / "a.txt").write_text("good text")
    run(docs_dir, store)
    (docs_dir / "a.txt").write_bytes(b"\xff\xfe\x00\x81")
    (docs_dir / "b.txt").write_text("b")
    report = run(docs_dir, store)
    assert list(report.failed) == ["a.txt"]
    assert report.added == ["b.txt"]
    assert sources(store) == {"a.txt", "b.txt"}


def test_failed_embedding_keeps_the_old_chunks(docs_dir, store, embeddings, monkeypatch):
    (docs_dir / "a.txt").write_text("old")
    run(docs_dir, store)
    before = stored(store)
    (docs_dir / "a.txt").write_text("new")

    def fail(self, texts):
        raise ConnectionError("no network")

    monkeypatch.setattr(type(embeddings), "embed_documents", fail)
    with pytest.raises(ConnectionError):
        run(docs_dir, store)
    assert stored(store) == before
