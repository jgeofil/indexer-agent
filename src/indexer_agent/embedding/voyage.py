"""Voyage AI embedding provider."""

import voyageai

from indexer_agent.embedding.base import Embedder


class VoyageEmbedder(Embedder):
    """Embedder using the Voyage AI API."""

    def __init__(self, api_key: str, model: str = "voyage-3"):
        self.client = voyageai.Client(api_key=api_key)
        self.model = model

    @property
    def dimension(self) -> int:
        # voyage-3 outputs 1024 dimensions
        return 1024

    def embed(self, texts: list[str]) -> list[list[float]]:
        result = self.client.embed(texts, model=self.model, input_type="document")
        return result.embeddings
