"""Dual-mode Vector Store: MongoDB (rag_chunks) with automatic local JSON fallback & hydration."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

class NutritionVectorStore:
    def __init__(self, local_index_path: Path, collection_name: str = "rag_chunks") -> None:
        self.local_index_path = local_index_path
        self.local_index_path.parent.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.backend = "local"
        self._mongo_col = None
        self._records: List[Dict[str, Any]] = []
        self._matrix: np.ndarray | None = None

        self._try_connect_mongo()
        if self.backend == "mongodb":
            self._load_from_mongo()
            # Hydrate empty MongoDB vector collection from pre-built snapshot
            if not self._records and self.local_index_path.exists():
                self._load_local()
                if self._records and self._mongo_col is not None:
                    self._mongo_col.insert_many([dict(r) for r in self._records])
        elif self.local_index_path.exists():
            self._load_local()

    def _try_connect_mongo(self) -> None:
        uri = os.getenv("MONGODB_URI", "").strip()
        db_name = os.getenv("MONGODB_DB", "food_nutrition_ai").strip()
        if not uri:
            return
        try:
            from pymongo import MongoClient

            client = MongoClient(uri, serverSelectionTimeoutMS=2000)
            client.admin.command("ping")
            self._mongo_col = client[db_name][self.collection_name]
            self.backend = "mongodb"
        except Exception:
            self._mongo_col = None
            self.backend = "local"

    def _rebuild_matrix(self) -> None:
        if not self._records:
            self._matrix = None
            return
        mat = np.array([r["embedding"] for r in self._records], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
        self._matrix = mat / norms

    def _load_local(self) -> None:
        with open(self.local_index_path, "r", encoding="utf-8") as f:
            self._records = json.load(f)
        self._rebuild_matrix()

    def _load_from_mongo(self) -> None:
        assert self._mongo_col is not None
        self._records = list(self._mongo_col.find({}, {"_id": 0}))
        self._rebuild_matrix()

    def count(self) -> int:
        return len(self._records)

    def upsert_records(self, records: List[Dict[str, Any]]) -> int:
        self._records = records
        self._rebuild_matrix()
        if self.backend == "mongodb" and self._mongo_col is not None:
            self._mongo_col.delete_many({})
            if records:
                self._mongo_col.insert_many([dict(r) for r in records])
        with open(self.local_index_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False)
        return len(records)

    def search(self, query_embedding: List[float], top_k: int = 4) -> List[Dict[str, Any]]:
        if not self._records or self._matrix is None:
            return []
        q = np.array(query_embedding, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-12)
        scores = self._matrix @ q
        top_idx = np.argsort(-scores)[:top_k]
        return [
            {
                "chunk_id": self._records[int(idx)]["chunk_id"],
                "source_file": self._records[int(idx)]["source_file"],
                "doc_title": self._records[int(idx)]["doc_title"],
                "section": self._records[int(idx)]["section"],
                "text": self._records[int(idx)]["text"],
                "score": round(float(scores[int(idx)]), 4),
            }
            for idx in top_idx
        ]
