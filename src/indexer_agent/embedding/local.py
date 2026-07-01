"""Local Hugging Face sentence-transformers embedder with CPU/CUDA support."""

import structlog
import torch
from sentence_transformers import SentenceTransformer

from indexer_agent.embedding.base import Embedder

logger = structlog.get_logger()


def resolve_device(preferred: str) -> str:
    """Resolve the requested device, falling back when unavailable."""
    preferred = preferred.lower()
    if preferred == "cuda" and not torch.cuda.is_available():
        logger.warning("cuda_requested_but_unavailable", fallback="cpu")
        return "cpu"
    return preferred


class LocalEmbedder(Embedder):
    """Embedder using a local Hugging Face sentence-transformers model."""

    def __init__(self, model_name: str, device: str = "cpu"):
        self.device = resolve_device(device)
        logger.info(
            "loading_embedding_model",
            model=model_name,
            device=self.device,
            cuda_available=torch.cuda.is_available(),
        )
        self.model = SentenceTransformer(model_name, device=self.device)

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
            device=self.device,
        )
        return [emb.tolist() for emb in embeddings]
