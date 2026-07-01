"""Text chunking utilities."""

from langchain_text_splitters import RecursiveCharacterTextSplitter


class Chunker:
    """Split documents into overlapping chunks."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, text: str, metadata: dict | None = None) -> list[dict]:
        """Return a list of chunk dicts with text, metadata, and index."""
        docs = self.splitter.create_documents(
            texts=[text], metadatas=[metadata or {}]
        )
        return [
            {
                "text": doc.page_content,
                "metadata": doc.metadata,
                "index": i,
            }
            for i, doc in enumerate(docs)
        ]
