"""Entry points for the indexer-agent MCP server and curator worker."""

import asyncio

import structlog
import uvicorn

from indexer_agent.api.mcp_server import create_app
from indexer_agent.config import get_settings
from indexer_agent.curator.worker import CuratorWorker
from indexer_agent.db.graph import GraphStore
from indexer_agent.db.metadata import MetadataStore

logger = structlog.get_logger()


def run_server() -> None:
    """Run the MCP server over HTTP/SSE."""
    settings = get_settings()
    app = create_app(settings)
    uvicorn.run(
        app,
        host=settings.mcp_host,
        port=settings.mcp_port,
        log_level=settings.log_level,
    )


async def run_curator() -> None:
    """Run the background curator agent."""
    settings = get_settings()
    metadata_store = MetadataStore(settings.database_url)
    await metadata_store.create_tables()
    graph_store = GraphStore(settings.kuzu_path)
    worker = CuratorWorker(settings, metadata_store, graph_store)

    try:
        await worker.run_forever()
    except asyncio.CancelledError:
        worker.stop()
        logger.info("curator_shutdown")


def main_curator() -> None:
    """Synchronous entry point for the curator worker."""
    asyncio.run(run_curator())


if __name__ == "__main__":
    run_server()
