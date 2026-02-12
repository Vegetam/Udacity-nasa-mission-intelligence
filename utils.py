"""Utility helpers used across the NASA Mission Intelligence project.

The project is designed to be easy to run in Udacity workspaces:
- No heavy frameworks for chunking.
- Simple, deterministic IDs for documents.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


MISSION_ALIASES: Dict[str, str] = {
    # Apollo 11
    "apollo11": "Apollo 11",
    "apollo_11": "Apollo 11",
    "apollo 11": "Apollo 11",
    "a11": "Apollo 11",
    "as11": "Apollo 11",
    "as-506": "Apollo 11",
    "csm-107": "Apollo 11",
    "lm-5": "Apollo 11",
    # Apollo 13
    "apollo13": "Apollo 13",
    "apollo_13": "Apollo 13",
    "apollo 13": "Apollo 13",
    "a13": "Apollo 13",
    "as13": "Apollo 13",
    "as-508": "Apollo 13",
    # Challenger / STS-51L
    "challenger": "Challenger",
    "sts-51l": "Challenger",
    "sts 51l": "Challenger",
    "sts51l": "Challenger",
    "51l": "Challenger",
    "sts-51-l": "Challenger",
}


@dataclass(frozen=True)
class TextChunk:
    """A single chunk of text with the metadata we care about."""

    chunk_id: str
    text: str
    source: str
    mission: str
    chunk_index: int


def infer_mission_from_path(path: str) -> str:
    """Infer mission name from filename *or directory path*.

    Many real NASA files have opaque names (e.g., an NTRS ID). In practice,
    the most reliable signal is often the *folder* you put them in:
    `data/Apollo 11/...`, `data/Apollo 13/...`, `data/Challenger/...`.

    If we can't infer it, returns "Unknown".
    """

    # Use the full path so directory names participate in inference.
    raw = str(Path(path)).replace("\\", "/").lower()
    raw = re.sub(r"[^a-z0-9\s/_-]+", "", raw)

    # Make a couple of normalizations so "Apollo_13", "Apollo 13",
    # and "Apollo-13" all match.
    norm_spaces = re.sub(r"[\s/_-]+", " ", raw).strip()
    norm_compact = norm_spaces.replace(" ", "")

    for key, mission in MISSION_ALIASES.items():
        k_raw = key.lower()
        k_spaces = re.sub(r"[\s/_-]+", " ", k_raw).strip()
        k_compact = k_spaces.replace(" ", "")

        if k_raw and (k_raw in raw or k_spaces in norm_spaces or k_compact in norm_compact):
            return mission

    return "Unknown"


def stable_chunk_id(source_path: str, chunk_index: int, text: str) -> str:
    """Create a stable ID for a chunk.

    We include a short hash so that if the chunk's text changes, the ID changes
    too (useful for update-mode=update).
    """

    h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{Path(source_path).as_posix()}::{chunk_index:06d}::{h}"


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Chunk text into overlapping character windows.

    Requirements enforced:
    - Every chunk length <= chunk_size
    - Overlap (by characters) between consecutive chunks is chunk_overlap

    Note: chunk_size is in characters for simplicity and determinism.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")

    text = text.replace("\r\n", "\n")
    n = len(text)
    if n == 0:
        return []

    chunks: List[str] = []
    start = 0
    step = chunk_size - chunk_overlap

    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        # Trim leading/trailing whitespace but keep internal newlines.
        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


def iter_text_files(docs_dir: str) -> Iterable[str]:
    """Yield file paths under docs_dir that look like text files."""

    root = Path(docs_dir)
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".txt", ".md"}:
            yield str(p)
