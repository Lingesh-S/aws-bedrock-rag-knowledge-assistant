from pathlib import Path

import pytest
from pypdf import PdfWriter

from rag_assistant.ingestion.loaders import LoadError, clean_pages, find_files, load_file

SAMPLE = Path(__file__).parent.parent / "data" / "sample"


def test_finds_supported_files_in_subfolders(docs_dir):
    (docs_dir / "sub").mkdir()
    for name in ["a.txt", "sub/b.md", "C.PDF", "image.png", ".hidden.txt"]:
        (docs_dir / name).write_text("x", encoding="utf-8")
    found = {p.relative_to(docs_dir).as_posix() for p in find_files(docs_dir)}
    assert found == {"a.txt", "sub/b.md", "C.PDF"}


def test_pdf_pages_are_numbered_from_one():
    pages = load_file(SAMPLE / "fin-2018-g001-cdd-faq.pdf", SAMPLE)
    assert [p.metadata["page"] for p in pages] == list(range(1, 25))
    assert pages[0].metadata["source"] == "fin-2018-g001-cdd-faq.pdf"
    assert "Customer Due Diligence" in pages[0].page_content


def test_running_header_and_page_number_are_removed():
    page = load_file(SAMPLE / "fin-2018-g001-cdd-faq.pdf", SAMPLE)[1]
    assert page.page_content.startswith("Transparency in beneficial ownership")


def test_clean_pages_keeps_a_number_that_is_not_the_page_number():
    assert clean_pages(["threshold\n25", "body\n2"]) == ["threshold\n25", "body"]


def test_clean_pages_keeps_repeated_lines_in_a_short_document():
    assert clean_pages(["Note\none", "Note\ntwo"]) == ["Note\none", "Note\ntwo"]


def test_tabs_and_repeated_spaces_become_one_space():
    assert clean_pages(["This\tAlert   builds"]) == ["This Alert builds"]


def test_markdown_is_split_by_heading(docs_dir):
    path = docs_dir / "guide.md"
    path.write_text("# Guide\nIntro\n\n## Limits\nTen thousand", encoding="utf-8")
    sections = load_file(path, docs_dir)
    assert [s.metadata["section"] for s in sections] == ["Guide", "Guide > Limits"]
    assert "Ten thousand" in sections[1].page_content
    assert "page" not in sections[0].metadata


def test_text_file_with_a_byte_order_mark(docs_dir):
    path = docs_dir / "n.txt"
    path.write_text("hello", encoding="utf-8-sig")
    assert load_file(path, docs_dir)[0].page_content == "hello"


def test_scanned_pdf_is_reported(docs_dir):
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.write(docs_dir / "scan.pdf")
    with pytest.raises(LoadError, match="no text"):
        load_file(docs_dir / "scan.pdf", docs_dir)


def test_password_protected_pdf_is_reported(docs_dir):
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.encrypt("secret", algorithm="RC4-128")
    writer.write(docs_dir / "locked.pdf")
    with pytest.raises(LoadError, match="password"):
        load_file(docs_dir / "locked.pdf", docs_dir)


@pytest.mark.parametrize(
    ("name", "data"),
    [("bad.pdf", b"not a pdf"), ("bad.txt", b"\xff\xfe\x00\x81"), ("empty.txt", b"  \n")],
)
def test_unreadable_file_is_reported(docs_dir, name, data):
    (docs_dir / name).write_bytes(data)
    with pytest.raises(LoadError):
        load_file(docs_dir / name, docs_dir)
