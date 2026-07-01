"""Initialize databases for local development."""

import asyncio

from indexer_agent.config import get_settings
from indexer_agent.db.graph import GraphStore
from indexer_agent.db.metadata import MetadataStore
from indexer_agent.db.vectors import VectorStore
from indexer_agent.embedding.factory import create_embedder


async def main() -> None:
    settings = get_settings()
    embedder = create_embedder(settings)

    print("Initializing PostgreSQL metadata tables...")
    metadata_store = MetadataStore(settings.database_url)
    await metadata_store.create_tables()

    print("Initializing Qdrant vector collection...")
    VectorStore(
        settings.qdrant_url,
        settings.qdrant_collection,
        embedder.dimension,
    )

    print("Initializing Kùzu graph schema...")
    GraphStore(settings.kuzu_path)

    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
