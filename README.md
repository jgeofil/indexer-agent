# indexer-agent

An AI-curated knowledge bank that ingests text documents, embeds them, stores vectors in Qdrant, builds a knowledge graph in Kùzu, and exposes everything through an MCP endpoint over HTTP/SSE.

## Architecture

```mermaid
flowchart LR
    Doc[Documents] --> Parser[Parser + Chunker]
    Parser --> Emb[Embedder]
    Emb --> Qdrant[Qdrant Vector DB]
    Parser --> Postgres[PostgreSQL Metadata]
    Parser --> Curator[Curator Agent]
    Curator --> Kuzu[Kùzu Graph DB]
    Client[AI Client] --> MCP[MCP Server SSE]
    MCP --> Qdrant & Kuzu & Postgres
```

## Quick Start

### 1. Install dependencies

Using `uv` (recommended):

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Or with plain `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Start infrastructure

```bash
docker compose up -d qdrant postgres
```

### 3. Initialize databases

```bash
python scripts/init_dbs.py
```

### 4. Run the MCP server

```bash
python -m indexer_agent.main
```

The server will be available at `http://localhost:8000`.

- Health check: `GET /health`
- MCP SSE endpoint: `GET /sse`
- MCP message posting: `POST /messages/{session_id}`

### 5. Run the curator worker

In another terminal:

```bash
python -m indexer_agent.main_curator
```

Or use Docker Compose to run everything:

```bash
docker compose up --build
```

## MCP Tools

| Tool | Description |
|------|-------------|
| `ingest_document` | Ingest a document into the knowledge bank |
| `semantic_search` | Vector search over chunks |
| `graph_query` | Run Cypher queries against the knowledge graph |
| `ask_knowledge_bank` | Retrieve chunks + graph context for a question |

## Configuration

Copy `.env.example` to `.env` and adjust values.

| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDING_PROVIDER` | `local` | `local`, `voyage`, `cohere`, or `ollama` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face model name |
| `EMBEDDING_DEVICE` | `cpu` | `cpu`, `cuda`, `cuda:0`, etc. |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant vector database URL |
| `KUZU_PATH` | `./data/kuzu_db` | Path to Kùzu graph database |
| `DATABASE_URL` | `postgresql+asyncpg://...` | PostgreSQL metadata database |
| `CURATOR_INTERVAL_SECONDS` | `300` | Curator run interval |
| `MCP_PORT` | `8000` | MCP HTTP server port |

## Embedding Providers

- **Local (Hugging Face)**: Default, privacy-preserving, runs on CPU/GPU.
- **Voyage AI**: High-quality retrieval embeddings. Set `VOYAGE_API_KEY`.
- **Cohere**: Multilingual and enterprise-friendly. Set `COHERE_API_KEY`.
- **Ollama**: Local LLM server for extraction and optional embeddings.

## Development

```bash
uv run ruff check src
uv run pytest
```

Or with the activated virtual environment:

```bash
ruff check src
pytest
```
