"""Upload checks: file names, types, sizes, magic bytes and the chunk budget."""

import pytest

from backend import guardrails
from backend.guardrails import uploads
from backend.guardrails.uploads import UploadRejected, check_chunk_budget, sanitize_filename, validate

PDF = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj\n"


@pytest.mark.parametrize("name, expected", [
    ("paper.pdf", ("paper", ".pdf")),
    ("Attention Is All You Need.PDF", ("Attention Is All You Need", ".pdf")),
    ("../../etc/passwd.pdf", ("passwd", ".pdf")),
    ("C:\\Users\\ada\\notes.md", ("notes", ".md")),
    ("evil\x00name\n.txt", ("evilname", ".txt")),
    ("noext", ("noext", "")),
    ("...", ("untitled", "")),
    ("/", ("untitled", "")),
    (None, ("untitled", "")),
    ("a" * 300 + ".txt", ("a" * 200, ".txt")),
])
def test_filenames_are_reduced_to_a_safe_stem(name, expected):
    assert sanitize_filename(name) == expected


def test_valid_files_pass():
    assert validate("p.pdf", PDF) == ("p", ".pdf")
    assert validate("n.md", "# Résumé\n".encode()) == ("n", ".md")
    assert validate("t.txt", b"plain") == ("t", ".txt")


@pytest.mark.parametrize("name", ["x.docx", "x.exe", "x.markdown", "x"])
def test_other_extensions_are_415(name):
    with pytest.raises(UploadRejected) as e:
        validate(name, b"data")
    assert e.value.code == 415


def test_pdf_without_magic_bytes_is_415():
    with pytest.raises(UploadRejected) as e:
        validate("fake.pdf", b"<html>not a pdf</html>")
    assert e.value.code == 415 and "%PDF-" in str(e.value)


def test_pdf_header_after_some_leading_junk_is_accepted():
    assert validate("p.pdf", b"\n" * 100 + PDF)[1] == ".pdf"
    with pytest.raises(UploadRejected):
        validate("p.pdf", b"\n" * 1100 + PDF)


@pytest.mark.parametrize("content", [b"abc\x00def", "caf\xe9".encode("latin-1")])
def test_binary_or_non_utf8_text_is_415(content):
    with pytest.raises(UploadRejected) as e:
        validate("t.txt", content)
    assert e.value.code == 415


def test_empty_file_is_422():
    with pytest.raises(UploadRejected) as e:
        validate("t.txt", b"")
    assert e.value.code == 422


def test_oversized_file_is_413(monkeypatch):
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_MB", 0.001)  # ~1 KB
    assert validate("t.txt", b"x" * 1000)
    with pytest.raises(UploadRejected) as e:
        validate("t.txt", b"x" * 1100)
    assert e.value.code == 413


def test_defaults():
    assert guardrails.UPLOAD_MAX_MB == 25 and guardrails.UPLOAD_MAX_FILES == 5
    assert guardrails.UPLOAD_MAX_CHUNKS_PER_SESSION == 5000
    assert uploads.max_file_bytes() == 25 * 1024 * 1024


def test_chunk_budget(monkeypatch):
    monkeypatch.setattr(guardrails, "UPLOAD_MAX_CHUNKS_PER_SESSION", 100)
    check_chunk_budget(60, 40)
    with pytest.raises(UploadRejected) as e:
        check_chunk_budget(60, 41)
    assert e.value.code == 413 and "60 already" in str(e.value)


def test_count_chunks(monkeypatch, qdrant):
    from qdrant_client.models import Distance, PointStruct, VectorParams

    from backend import vector_store

    monkeypatch.setattr(vector_store, "qdrant_client", qdrant)
    assert vector_store.count_chunks("s-1", []) == 0
    name = vector_store.get_collection_name("s-1")
    qdrant.create_collection(name, vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    qdrant.upsert(name, points=[PointStruct(id=i, vector=[1.0, 0.0], payload={}) for i in range(3)])
    assert vector_store.count_chunks("s-1", []) == 3
