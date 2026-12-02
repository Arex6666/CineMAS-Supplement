"""Semantic retrieval from a caller-supplied expert knowledge file."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .api import ModelGateway


DIMENSIONS = {"story_structure", "character_development", "thematic_expression", "dialogue_authenticity"}


class KnowledgeIndex:
    def __init__(self, path: Path, gateway: ModelGateway):
        raw = path.read_bytes()
        self.source_sha256 = hashlib.sha256(raw).hexdigest()
        self.entries = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(self.entries, list) or not self.entries:
            raise ValueError("Knowledge file must contain a nonempty JSON list")
        for entry in self.entries:
            if not isinstance(entry, dict) or set(entry) != {"id", "dimension", "text"}:
                raise ValueError("Each knowledge entry requires exactly id, dimension, text")
            if any(not isinstance(value, str) or not value.strip() for value in entry.values()):
                raise ValueError("Knowledge fields must be nonempty strings")
            if entry["dimension"] not in DIMENSIONS:
                raise ValueError("Unknown knowledge dimension")
        if len({entry["id"] for entry in self.entries}) != len(self.entries):
            raise ValueError("Knowledge IDs must be unique")
        self.gateway = gateway
        vectors = []
        for start in range(0, len(self.entries), 64):
            vectors.append(gateway.embed([entry["text"] for entry in self.entries[start:start + 64]]))
        self.vectors = np.concatenate(vectors, axis=0)
        self.vectors /= np.linalg.norm(self.vectors, axis=1, keepdims=True)

    def retrieve(self, query: str, top_k: int) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        vector = self.gateway.embed([query])[0]
        if vector.shape != self.vectors.shape[1:]:
            raise RuntimeError("Knowledge and query embedding dimensions differ")
        similarity = self.vectors @ (vector / np.linalg.norm(vector))
        indices = np.argsort(-similarity, kind="stable")[:top_k]
        return [{**self.entries[int(index)], "similarity": float(similarity[index])} for index in indices]
