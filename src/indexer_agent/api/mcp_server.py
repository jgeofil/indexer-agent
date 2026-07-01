"""MCP server exposing knowledge bank tools over SSE."""

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from mcp.server import Server
from mcp.types import TextContent, Tool

from indexer_agent.config import Settings, get_settings
from indexer_agent.curator.extractor import EntityExtractor
from indexer_agent.db.graph import GraphStore
from indexer_agent.db.metadata import MetadataStore
from indexer_agent.db.vectors import VectorStore
from indexer_agent.embedding.factory import create_embedder
from indexer_agent.ingestion.chunker import Chunker
from indexer_agent.ingestion.parser import DocumentParser

logger = structlog.get_logger()


class KnowledgeBankApp:
    """Holds shared services for the MCP server."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedder = create_embedder(settings)
        self.chunker = Chunker(settings.chunk_size, settings.chunk_overlap)
        self.parser = DocumentParser()
        self.vector_store = VectorStore(
            settings.qdrant_url,
            settings.qdrant_collection,
            self.embedder.dimension,
        )
        self.graph_store = GraphStore(settings.kuzu_path)
        self.metadata_store = MetadataStore(settings.database_url)
        self.extractor = EntityExtractor(settings)

    async def initialize(self) -> None:
        await self.metadata_store.create_tables()


@asynccontextmanager
async def lifespan(app: FastAPI):
    kb: KnowledgeBankApp = app.state.kb
    await kb.initialize()
    logger.info("mcp_server_ready")
    yield
    logger.info("mcp_server_shutdown")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    kb = KnowledgeBankApp(settings)

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.state.kb = kb
    app.state.mcp_server = Server("indexer-agent")
    app.state.sessions: dict[str, asyncio.Queue] = {}

    _register_mcp_handlers(app)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/sse")
    async def sse_endpoint(request: Request):
        server: Server = request.app.state.mcp_server
        session_id = str(uuid.uuid4())
        queue: asyncio.Queue = asyncio.Queue()
        request.app.state.sessions[session_id] = queue
        logger.info("sse_session_started", session_id=session_id)

        async def event_stream():
            try:
                while True:
                    msg = await queue.get()
                    if msg is None:
                        break
                    yield f"event: message\ndata: {json.dumps(msg)}\n\n"
            except Exception as exc:
                logger.error("sse_stream_error", session_id=session_id, error=str(exc))
            finally:
                request.app.state.sessions.pop(session_id, None)
                logger.info("sse_session_ended", session_id=session_id)

        async def write_stream(msg):
            await queue.put(msg)

        # Run the MCP server in the background so the SSE stream can emit messages
        task = asyncio.create_task(
            server.run(
                _empty_read_stream(),
                write_stream,
                server.create_initialization_options(),
            )
        )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            background=task,
        )

    @app.post("/messages/{session_id}")
    async def messages_endpoint(session_id: str, request: Request):
        body = await request.json()
        queue = request.app.state.sessions.get(session_id)
        if not queue:
            return {"status": "error", "message": "session not found"}
        # In a full implementation, route client messages into the MCP server's read stream.
        # For this scaffold, we acknowledge receipt.
        logger.debug("message_received", session_id=session_id, message=body)
        return {"status": "ok"}

    return app


async def _empty_read_stream():
    # Placeholder: real implementation needs a queue fed by /messages/{session_id}
    while True:
        await asyncio.sleep(3600)
        yield {}


def _register_mcp_handlers(app: FastAPI) -> None:
    server: Server = app.state.mcp_server

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name="ingest_document",
                description="Ingest a text document into the knowledge bank.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "source_uri": {"type": "string"},
                        "title": {"type": "string"},
                        "text": {"type": "string"},
                        "mime_type": {"type": "string", "default": "text/plain"},
                        "metadata": {"type": "object", "default": {}},
                    },
                    "required": ["source_uri", "title", "text"],
                },
            ),
            Tool(
                name="semantic_search",
                description="Search the knowledge bank by semantic similarity.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 5},
                        "document_id": {"type": "string"},
                    },
                    "required": ["query"],
                },
            ),
            Tool(
                name="graph_query",
                description="Run a Cypher query against the knowledge graph.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "cypher": {"type": "string"},
                    },
                    "required": ["cypher"],
                },
            ),
            Tool(
                name="ask_knowledge_bank",
                description="Retrieve relevant chunks and graph context for a question.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "top_k": {"type": "integer", "default": 5},
                    },
                    "required": ["question"],
                },
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        kb: KnowledgeBankApp = app.state.kb

        if name == "ingest_document":
            return await _handle_ingest(kb, arguments)
        if name == "semantic_search":
            return await _handle_search(kb, arguments)
        if name == "graph_query":
            return _handle_graph_query(kb, arguments)
        if name == "ask_knowledge_bank":
            return await _handle_ask(kb, arguments)

        raise ValueError(f"Unknown tool: {name}")


async def _handle_ingest(kb: KnowledgeBankApp, args: dict) -> list[TextContent]:
    doc_id = str(uuid.uuid4())
    source_uri = args["source_uri"]
    title = args["title"]
    text = args["text"]
    mime_type = args.get("mime_type", "text/plain")
    metadata = args.get("metadata", {})

    chunks = kb.chunker.chunk(text, metadata={"document_id": doc_id})
    chunk_texts = [c["text"] for c in chunks]
    vectors = kb.embedder.embed(chunk_texts)

    chunk_ids = [f"{doc_id}#{c['index']}" for c in chunks]
    payloads = [
        {
            "document_id": doc_id,
            "title": title,
            "source_uri": source_uri,
            "index": c["index"],
            "text": c["text"],
        }
        for c in chunks
    ]

    kb.vector_store.upsert(chunk_ids, vectors, payloads)

    await kb.metadata_store.save_document(
        document_id=doc_id,
        source_uri=source_uri,
        title=title,
        mime_type=mime_type,
        text=text,
        metadata=metadata,
    )

    chunk_records = [
        {
            "id": str(uuid.uuid4()),
            "document_id": doc_id,
            "index": c["index"],
            "text": c["text"],
            "token_count": len(c["text"].split()),
            "embedding_id": chunk_ids[c["index"]],
            "metadata": c["metadata"],
        }
        for c in chunks
    ]
    await kb.metadata_store.save_chunks(chunk_records)

    # Initial graph node for the document (curator will enrich later)
    kb.graph_store.upsert_document(
        doc_id=doc_id,
        title=title,
        source_uri=source_uri,
        ingested_at=datetime.now(UTC),
    )

    return [
        TextContent(
            type="text",
            text=json.dumps(
                {
                    "document_id": doc_id,
                    "chunks": len(chunks),
                    "status": "pending_curation",
                }
            ),
        )
    ]


async def _handle_search(kb: KnowledgeBankApp, args: dict) -> list[TextContent]:
    query = args["query"]
    top_k = args.get("top_k", 5)
    document_id = args.get("document_id")

    qvec = kb.embedder.embed([query])[0]
    results = kb.vector_store.search(qvec, top_k=top_k, document_id=document_id)

    return [
        TextContent(
            type="text",
            text=json.dumps(results, indent=2, default=str),
        )
    ]


def _handle_graph_query(kb: KnowledgeBankApp, args: dict) -> list[TextContent]:
    cypher = args["cypher"]
    results = kb.graph_store.query(cypher)
    return [
        TextContent(
            type="text",
            text=json.dumps(results, indent=2, default=str),
        )
    ]


async def _handle_ask(kb: KnowledgeBankApp, args: dict) -> list[TextContent]:
    question = args["question"]
    top_k = args.get("top_k", 5)

    qvec = kb.embedder.embed([question])[0]
    chunks = kb.vector_store.search(qvec, top_k=top_k)

    # Gather graph context: entities mentioned in top chunks
    entity_names = set()
    for chunk in chunks:
        # Simple keyword overlap heuristic; curator extraction improves this
        words = question.lower().split()
        for word in words:
            if word in chunk["text"].lower():
                entity_names.add(word.title())

    graph_context = []
    for name in list(entity_names)[:5]:
        neighbors = kb.graph_store.query(
            "MATCH (e:Entity {name: $name})-[r]-(other) RETURN e, r, other LIMIT 10",
            {"name": name},
        )
        graph_context.extend(neighbors)

    response = {
        "question": question,
        "chunks": chunks,
        "graph_context": graph_context,
        "note": "Pass chunks + graph_context to an LLM for synthesis.",
    }

    return [
        TextContent(
            type="text",
            text=json.dumps(response, indent=2, default=str),
        )
    ]
