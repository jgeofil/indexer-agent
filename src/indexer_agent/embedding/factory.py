"""Factory for creating configured embedder instances."""

from indexer_agent.config import Settings
from indexer_agent.embedding.base import Embedder
from indexer_agent.embedding.local import LocalEmbedder


def create_embedder(settings: Settings) -> Embedder:
    """Create an embedder based on application settings."""
    provider = settings.embedding_provider.lower()

    if provider == "voyage":
        from indexer_agent.embedding.voyage import VoyageEmbedder

        if not settings.voyage_api_key:
            raise ValueError("VOYAGE_API_KEY is required for voyage provider")
        return VoyageEmbedder(settings.voyage_api_key, settings.embedding_model)

    if provider == "cohere":
        from indexer_agent.embedding.cohere import CohereEmbedder

        if not settings.cohere_api_key:
            raise ValueError("COHERE_API_KEY is required for cohere provider")
        return CohereEmbedder(settings.cohere_api_key, settings.embedding_model)

    if provider == "local":
        return LocalEmbedder(settings.embedding_model, settings.embedding_device)

    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")
