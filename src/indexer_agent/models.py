"""Shared domain models."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC datetime."""
    return datetime.now(UTC)


class Document(BaseModel):
    """A source document in the knowledge bank."""

    id: UUID = Field(default_factory=uuid4)
    source_uri: str
    title: str
    mime_type: str = "text/plain"
    metadata: dict = Field(default_factory=dict)
    text: str = ""
    ingested_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    curator_status: str = "pending"  # pending, processed, failed, archived


class Chunk(BaseModel):
    """A text chunk derived from a document."""

    id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    index: int
    text: str
    token_count: int = 0
    embedding_id: str | None = None
    metadata: dict = Field(default_factory=dict)


class IngestRequest(BaseModel):
    """Request to ingest a document."""

    source_uri: str
    title: str
    text: str
    mime_type: str = "text/plain"
    metadata: dict = Field(default_factory=dict)


class SearchRequest(BaseModel):
    """Request for semantic search."""

    query: str
    top_k: int = 5
    filters: dict | None = None


class SearchResult(BaseModel):
    """A single semantic search result."""

    chunk_id: str
    document_id: str
    score: float
    text: str
    metadata: dict
