from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from openai import OpenAI


@dataclass
class RetrievedChunk:
    text: str
    source: str
    mission: str
    chunk_id: str
    distance: float


class RAGClient:
    def __init__(
        self,
        chroma_dir: str = "chromadb",
        collection_name: str = "nasa_missions",
        embedding_model: str = "text-embedding-3-small",
        openai_api_key: Optional[str] = None,
    ) -> None:
        self.embedding_model = embedding_model
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")

        self.openai = OpenAI(api_key=api_key)
        self.chroma = chromadb.PersistentClient(path=chroma_dir)
        self.collection = self.chroma.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def embed_query(self, question: str) -> List[float]:
        resp = self.openai.embeddings.create(model=self.embedding_model, input=[question])
        return resp.data[0].embedding

    def retrieve(
        self,
        question: str,
        top_k: int = 6,
        mission: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        if not question.strip():
            return []

        q_emb = self.embed_query(question)

        where: Optional[Dict] = None
        if mission and mission != "All":
            where = {"mission": mission}

        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=max(1, top_k),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        ids = (res.get("ids") or [[]])[0]

        chunks: List[RetrievedChunk] = []
        for doc, md, dist, cid in zip(docs, metas, dists, ids):
            if not doc:
                continue
            md = md or {}
            chunks.append(
                RetrievedChunk(
                    text=str(doc),
                    source=str(md.get("source", "")),
                    mission=str(md.get("mission", "Unknown")),
                    chunk_id=str(cid),
                    distance=float(dist) if dist is not None else 0.0,
                )
            )

        # Sort by distance ascending (closest first), then dedupe by text.
        chunks.sort(key=lambda c: c.distance)
        seen = set()
        deduped: List[RetrievedChunk] = []
        for c in chunks:
            key = c.text.strip()[:200]
            if key in seen:
                continue
            seen.add(key)
            deduped.append(c)

        return deduped[:top_k]

    def build_context(self, chunks: List[RetrievedChunk], max_chars: int = 12000) -> str:
        """Format retrieved chunks into a single context string.

        Adds clear separators and source attributions.
        """

        if not chunks:
            return ""

        parts: List[str] = []
        total = 0
        for i, c in enumerate(chunks, start=1):
            source_name = Path(c.source).name if c.source else "unknown_source"
            header = f"[Snippet {i}] Mission: {c.mission} | Source: {source_name} | ChunkID: {c.chunk_id}"
            body = c.text.strip()
            block = f"{header}\n{body}\n"

            if total + len(block) > max_chars:
                break
            parts.append(block)
            total += len(block)

        return "\n---\n".join(parts)
