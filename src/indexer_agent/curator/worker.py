"""Background curator agent that enriches ingested documents."""

import asyncio
from datetime import UTC, datetime

import structlog

from indexer_agent.config import Settings
from indexer_agent.curator.extractor import EntityExtractor
from indexer_agent.db.graph import GraphStore
from indexer_agent.db.metadata import MetadataStore

logger = structlog.get_logger()


class CuratorWorker:
    """Scheduled worker that curates pending documents into the knowledge graph."""

    def __init__(
        self,
        settings: Settings,
        metadata_store: MetadataStore,
        graph_store: GraphStore,
    ):
        self.settings = settings
        self.metadata_store = metadata_store
        self.graph_store = graph_store
        self.extractor = EntityExtractor(settings)
        self.running = False

    async def run_once(self) -> int:
        """Process a batch of pending documents and return count processed."""
        docs = await self.metadata_store.get_pending_documents(limit=10)
        if not docs:
            return 0

        for doc in docs:
            doc_id = doc["id"]
            try:
                await self._curate_document(doc)
                await self.metadata_store.update_status(doc_id, "processed")
                logger.info("curated_document", document_id=doc_id)
            except Exception as exc:
                logger.error("curation_failed", document_id=doc_id, error=str(exc))
                await self.metadata_store.update_status(doc_id, "failed")

        return len(docs)

    async def _curate_document(self, doc: dict) -> None:
        # Ensure document node exists in graph
        self.graph_store.upsert_document(
            doc_id=doc["id"],
            title=doc["title"],
            source_uri=doc["source_uri"],
            ingested_at=datetime.now(UTC),
        )

        # In a real implementation, chunk records would be loaded here.
        # For now, we run extraction on the full text as a single pseudo-chunk.
        chunk_id = f"{doc['id']}#0"
        self.graph_store.upsert_chunk(
            chunk_id=chunk_id,
            doc_id=doc["id"],
            text=doc["text"][:4000],
            index=0,
        )

        extraction = await self.extractor.extract(doc["text"])

        for entity in extraction.get("entities", []):
            self.graph_store.upsert_entity(
                name=entity["name"],
                entity_type=entity.get("type", "CONCEPT"),
                chunk_id=chunk_id,
                confidence=entity.get("confidence", 1.0),
            )

        for relation in extraction.get("relations", []):
            self.graph_store.upsert_relation(
                source=relation["source"],
                target=relation["target"],
                relation=relation["relation"],
                evidence_chunk_id=chunk_id,
                confidence=relation.get("confidence", 1.0),
            )

        for topic in extraction.get("topics", []):
            self.graph_store.upsert_topic(doc["id"], topic)

    async def run_forever(self) -> None:
        """Run the curator loop until stopped."""
        self.running = True
        logger.info(
            "curator_started",
            interval_seconds=self.settings.curator_interval_seconds,
        )
        while self.running:
            try:
                processed = await self.run_once()
                if processed:
                    logger.info("curator_batch_complete", processed=processed)
            except Exception as exc:
                logger.error("curator_loop_error", error=str(exc))
            await asyncio.sleep(self.settings.curator_interval_seconds)

    def stop(self) -> None:
        self.running = False
