"""Kùzu graph store implementation."""

from datetime import datetime

import kuzu


class GraphStore:
    """Store and query document/entity relationships in Kùzu."""

    def __init__(self, db_path: str):
        self.db = kuzu.Database(db_path)
        self.conn = kuzu.Connection(self.db)
        self._init_schema()

    def _init_schema(self) -> None:
        tables = [
            (
                "CREATE NODE TABLE IF NOT EXISTS Document("
                "id STRING PRIMARY KEY, title STRING, source_uri STRING, ingested_at STRING)"
            ),
            (
                "CREATE NODE TABLE IF NOT EXISTS Chunk("
                "id STRING PRIMARY KEY, text STRING, index INT64)"
            ),
            (
                "CREATE NODE TABLE IF NOT EXISTS Entity("
                "name STRING PRIMARY KEY, type STRING, confidence DOUBLE)"
            ),
            "CREATE NODE TABLE IF NOT EXISTS Topic(name STRING PRIMARY KEY)",
            "CREATE REL TABLE IF NOT EXISTS HAS_CHUNK(FROM Document TO Chunk, MANY_MANY)",
            "CREATE REL TABLE IF NOT EXISTS MENTIONS(FROM Chunk TO Entity, MANY_MANY)",
            (
                "CREATE REL TABLE IF NOT EXISTS RELATES_TO("
                "FROM Entity TO Entity, relation STRING, confidence DOUBLE, "
                "evidence_chunk_id STRING, MANY_MANY)"
            ),
            "CREATE REL TABLE IF NOT EXISTS BELONGS_TO(FROM Document TO Topic, MANY_MANY)",
        ]
        for statement in tables:
            self.conn.execute(statement)

    def query(self, cypher: str, params: dict | None = None) -> list[dict]:
        result = self.conn.execute(cypher, params)
        column_names = result.get_column_names()
        rows = []
        while result.has_next():
            values = result.get_next()
            rows.append(dict(zip(column_names, values, strict=False)))
        return rows

    def upsert_document(
        self,
        doc_id: str,
        title: str,
        source_uri: str,
        ingested_at: datetime,
    ) -> None:
        self.conn.execute(
            (
                "MERGE (d:Document {id: $id}) "
                "SET d.title = $title, d.source_uri = $uri, d.ingested_at = $at"
            ),
            {
                "id": doc_id,
                "title": title,
                "uri": source_uri,
                "at": ingested_at.isoformat(),
            },
        )

    def upsert_chunk(self, chunk_id: str, doc_id: str, text: str, index: int) -> None:
        self.conn.execute(
            "MERGE (c:Chunk {id: $id}) SET c.text = $text, c.index = $idx",
            {"id": chunk_id, "text": text, "idx": index},
        )
        self.conn.execute(
            "MATCH (d:Document {id: $doc_id}), (c:Chunk {id: $chunk_id}) "
            "MERGE (d)-[:HAS_CHUNK]->(c)",
            {"doc_id": doc_id, "chunk_id": chunk_id},
        )

    def upsert_entity(
        self,
        name: str,
        entity_type: str,
        chunk_id: str,
        confidence: float = 1.0,
    ) -> None:
        self.conn.execute(
            "MERGE (e:Entity {name: $name}) SET e.type = $type, e.confidence = $confidence",
            {"name": name, "type": entity_type, "confidence": confidence},
        )
        self.conn.execute(
            "MATCH (c:Chunk {id: $chunk_id}), (e:Entity {name: $name}) "
            "MERGE (c)-[:MENTIONS]->(e)",
            {"chunk_id": chunk_id, "name": name},
        )

    def upsert_relation(
        self,
        source: str,
        target: str,
        relation: str,
        evidence_chunk_id: str,
        confidence: float = 1.0,
    ) -> None:
        self.conn.execute(
            (
                "MATCH (a:Entity {name: $source}), (b:Entity {name: $target}) "
                "MERGE (a)-[:RELATES_TO {relation: $relation, confidence: $confidence, "
                "evidence_chunk_id: $evidence}]->(b)"
            ),
            {
                "source": source,
                "target": target,
                "relation": relation,
                "confidence": confidence,
                "evidence": evidence_chunk_id,
            },
        )

    def upsert_topic(self, doc_id: str, topic: str) -> None:
        self.conn.execute(
            "MERGE (t:Topic {name: $topic})",
            {"topic": topic},
        )
        self.conn.execute(
            "MATCH (d:Document {id: $doc_id}), (t:Topic {name: $topic}) "
            "MERGE (d)-[:BELONGS_TO]->(t)",
            {"doc_id": doc_id, "topic": topic},
        )
