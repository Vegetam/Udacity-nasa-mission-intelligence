from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from openai import OpenAI

from utils import chunk_text, infer_mission_from_path, iter_text_files, stable_chunk_id


def _read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def embed_texts(
    client: OpenAI,
    texts: List[str],
    model: str,
    batch_size: int = 64,
) -> List[List[float]]:
    """Embed texts using OpenAI embeddings API.

    Uses simple batching to reduce request overhead.
    """

    embeddings: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        # OpenAI docs: client.embeddings.create(input=[...], model=...)
        resp = client.embeddings.create(model=model, input=batch)
        # response order matches input order
        embeddings.extend([d.embedding for d in resp.data])
    return embeddings


def get_collection(chroma_dir: str, collection_name: str):
    client = chromadb.PersistentClient(path=chroma_dir)
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def print_stats(collection) -> None:
    count = collection.count()
    print(f"Collection '{collection.name}' has {count} chunks")

    if count == 0:
        return

    # Aggregate by mission by reading metadatas (fine for small corpora).
    # Note: Chroma doesn't currently expose server-side aggregation in its basic API.
    res = collection.get(include=["metadatas"], limit=count)
    missions: Dict[str, int] = {}
    for md in res.get("metadatas", []) or []:
        m = (md or {}).get("mission", "Unknown")
        missions[m] = missions.get(m, 0) + 1

    print("Chunks by mission:")
    for mission, n in sorted(missions.items(), key=lambda x: (-x[1], x[0])):
        print(f"  - {mission}: {n}")


def upsert_file(
    collection,
    client: OpenAI,
    file_path: str,
    mission: Optional[str],
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    update_mode: str,
    batch_size: int,
) -> Tuple[int, int]:
    """Process a single file into chunks and write to Chroma.

    Returns: (chunks_written, chunks_skipped)
    """

    source = str(Path(file_path).resolve())
    text = _read_text(file_path)
    chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    if not chunks:
        return (0, 0)

    mission_name = mission or infer_mission_from_path(file_path)

    if update_mode == "replace":
        # Delete all existing chunks from this source file.
        try:
            collection.delete(where={"source": source})
        except Exception:
            # If collection is empty or backend doesn't support where-delete cleanly,
            # ignore and proceed.
            pass
        existing_ids = set()
    else:
        # Fetch existing IDs for this source (for skip/update).
        existing_ids = set()
        try:
            got = collection.get(where={"source": source}, include=["ids"], limit=100000)
            for _id in got.get("ids", []) or []:
                existing_ids.add(_id)
        except Exception:
            pass

    ids: List[str] = []
    metadatas: List[dict] = []
    documents: List[str] = []

    skipped = 0
    for idx, chunk in enumerate(chunks):
        cid = stable_chunk_id(source, idx, chunk)

        if update_mode == "skip" and cid in existing_ids:
            skipped += 1
            continue

        ids.append(cid)
        documents.append(chunk)
        metadatas.append(
            {
                "source": source,
                "mission": mission_name,
                "chunk_index": idx,
                "text_len": len(chunk),
            }
        )

    if not ids:
        return (0, skipped)

    embeddings = embed_texts(client, documents, model=embedding_model, batch_size=batch_size)

    if update_mode == "update":
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    else:
        # "skip" or "replace"
        collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    return (len(ids), skipped)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build embeddings + ChromaDB index for NASA mission docs")
    p.add_argument("--docs-dir", default="data", help="Directory containing .txt/.md mission docs")
    p.add_argument("--chroma-dir", default="chromadb", help="Directory for ChromaDB persistence")
    p.add_argument("--collection-name", default="nasa_missions", help="Chroma collection name")
    p.add_argument("--chunk-size", type=int, default=1200, help="Max chunk size (characters)")
    p.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap (characters)")
    p.add_argument(
        "--update-mode",
        choices=["skip", "update", "replace"],
        default="update",
        help="How to handle already-indexed documents",
    )
    p.add_argument(
        "--mission",
        choices=["Apollo 11", "Apollo 13", "Challenger", "Unknown"],
        default=None,
        help="Optional override mission label for ALL docs indexed in this run",
    )
    p.add_argument("--embedding-model", default="text-embedding-3-small", help="OpenAI embedding model")
    p.add_argument("--batch-size", type=int, default=64, help="Embedding request batch size")
    p.add_argument("--stats-only", action="store_true", help="Print collection stats and exit")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    collection = get_collection(args.chroma_dir, args.collection_name)

    if args.stats_only:
        print_stats(collection)
        return 0

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY is not set", file=sys.stderr)
        return 2

    openai_client = OpenAI(api_key=api_key)

    docs_dir = Path(args.docs_dir)
    if not docs_dir.exists():
        print(f"ERROR: docs-dir does not exist: {docs_dir}", file=sys.stderr)
        return 2

    total_written = 0
    total_skipped = 0

    files = list(iter_text_files(str(docs_dir)))
    if not files:
        print(f"No .txt/.md files found under {docs_dir}")
        return 0

    print(f"Indexing {len(files)} files into collection '{collection.name}'...")

    for fp in files:
        written, skipped = upsert_file(
            collection=collection,
            client=openai_client,
            file_path=fp,
            mission=args.mission,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            embedding_model=args.embedding_model,
            update_mode=args.update_mode,
            batch_size=args.batch_size,
        )
        total_written += written
        total_skipped += skipped
        print(f"- {Path(fp).name}: wrote {written} chunks (skipped {skipped})")

    print("Done.")
    print(f"Total chunks written: {total_written}")
    print(f"Total chunks skipped: {total_skipped}")

    print_stats(collection)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
