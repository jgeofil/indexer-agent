"""SQLAlchemy metadata store for documents and chunks."""

from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class DocumentRecord(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source_uri: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), default="text/plain")
    metadata_: Mapped[dict] = mapped_column("metadata", JSON, default=dict)
    text: Mapped[str] = mapped_column(Text, default="")
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    curator_status: Mapped[str] = mapped_column(String(32), default="pending")

    chunks: Mapped[list["ChunkRecord"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class ChunkRecord(Base):
    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    embedding_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_: Mapped[dict] = mapped_column("metadata", JSON, default=dict)

    document: Mapped["DocumentRecord"] = relationship(back_populates="chunks")


class MetadataStore:
    """Async metadata store backed by SQLAlchemy."""

    def __init__(self, database_url: str):
        self.engine = create_async_engine(database_url, echo=False)

    async def create_tables(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def save_document(self, document_id: str, source_uri: str, title: str,
                            mime_type: str, text: str, metadata: dict) -> None:
        async with AsyncSession(self.engine) as session:
            record = DocumentRecord(
                id=document_id,
                source_uri=source_uri,
                title=title,
                mime_type=mime_type,
                metadata_=metadata,
                text=text,
            )
            await session.merge(record)
            await session.commit()

    async def save_chunks(self, chunks: list[dict]) -> None:
        async with AsyncSession(self.engine) as session:
            for chunk in chunks:
                record = ChunkRecord(
                    id=chunk["id"],
                    document_id=chunk["document_id"],
                    index=chunk["index"],
                    text=chunk["text"],
                    token_count=chunk.get("token_count", 0),
                    embedding_id=chunk.get("embedding_id"),
                    metadata_=chunk.get("metadata", {}),
                )
                await session.merge(record)
            await session.commit()

    async def get_pending_documents(self, limit: int = 10) -> list[dict]:
        async with AsyncSession(self.engine) as session:
            result = await session.execute(
                select(DocumentRecord)
                .where(DocumentRecord.curator_status == "pending")
                .limit(limit)
            )
            return [
                {
                    "id": r.id,
                    "source_uri": r.source_uri,
                    "title": r.title,
                    "text": r.text,
                    "metadata": r.metadata_,
                }
                for r in result.scalars().all()
            ]

    async def update_status(self, document_id: str, status: str) -> None:
        async with AsyncSession(self.engine) as session:
            record = await session.get(DocumentRecord, document_id)
            if record:
                record.curator_status = status
                record.updated_at = datetime.now(UTC)
                await session.commit()
