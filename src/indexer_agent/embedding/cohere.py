"""Cohere embedding provider."""

import cohere

from indexer_agent.embedding.base import Embedder


class CohereEmbedder(Embedder):
    """Embedder using the Cohere API."""

    def __init__(self, api_key: str, model: str = "embed-english-v3.0"):
        self.client = cohere.Client(api_key)
        self.model = model

    @property
    def dimension(self) -> int:
        # embed-english-v3.0 outputs 1024 dimensions
        return 1024

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embed(
            texts=texts,
            model=self.model,
            input_type="search_document",
        )
        return response.embeddings
