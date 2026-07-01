"""LLM-based entity and relation extraction for the curator."""

import json
import re

import httpx

from indexer_agent.config import Settings


class EntityExtractor:
    """Extract entities, relations, and topics from text chunks."""

    def __init__(self, settings: Settings):
        self.settings = settings

    async def extract(self, text: str) -> dict:
        """Return entities, relations, and topics for a chunk.

        Uses a local Ollama endpoint if configured, otherwise falls back to
        a simple regex/heuristic extractor for offline operation.
        """
        if self.settings.embedding_provider == "ollama":
            return await self._extract_with_ollama(text)
        return self._extract_heuristic(text)

    async def _extract_with_ollama(self, text: str) -> dict:
        prompt = (
            "Extract entities, relations, and topics from the following text. "
            "Return ONLY valid JSON with keys: entities (list of {name, type}), "
            "relations (list of {source, target, relation}), topics (list of strings).\n\n"
            f"Text: {text[:2000]}"
        )
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.settings.ollama_url}/api/generate",
                json={
                    "model": "llama3.2",
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                },
                timeout=60.0,
            )
            response.raise_for_status()
            data = response.json()
            raw = data.get("response", "")
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return self._extract_heuristic(text)

    def _extract_heuristic(self, text: str) -> dict:
        """Fallback extractor using simple heuristics."""
        # Simple capitalized phrase extraction as a placeholder
        candidates = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
        entities = [
            {"name": name, "type": "CONCEPT"}
            for name in set(candidates)
            if len(name) > 3
        ][:10]

        # Topic keywords: most frequent non-trivial words
        words = re.findall(r"\b[a-z]{5,}\b", text.lower())
        from collections import Counter

        topics = [word for word, _ in Counter(words).most_common(5)]

        return {"entities": entities, "relations": [], "topics": topics}
