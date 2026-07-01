"""Basic tests for ingestion and chunking."""

from indexer_agent.ingestion.chunker import Chunker
from indexer_agent.ingestion.parser import DocumentParser


def test_chunker_splits_text() -> None:
    chunker = Chunker(chunk_size=50, chunk_overlap=10)
    text = "This is sentence one. " * 10 + "This is sentence two. " * 10
    chunks = chunker.chunk(text)
    assert len(chunks) > 1
    assert all("text" in c for c in chunks)


def test_parser_reads_text(tmp_path) -> None:
    path = tmp_path / "sample.md"
    path.write_text("# Hello\n\nThis is a test document.")
    parser = DocumentParser()
    text = parser.parse(path)
    assert "Hello" in text
    assert "test document" in text
