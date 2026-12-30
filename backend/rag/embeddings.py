"""Google Gemini Embedding client (gemini-embedding-001) with retry."""
from __future__ import annotations

import os
import time
from typing import List

import requests
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

class GeminiEmbedder:
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        self.model = (model or os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")).strip()
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is not configured in environment / .env")

    def _post_with_retry(self, url: str, payload: dict, timeout: int = 45) -> dict:
        last_err = ""
        for attempt in range(3):
            try:
                resp = requests.post(url, json=payload, timeout=(10, timeout))
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_err = f"(network timeout/error): {exc}"
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                break
            if resp.status_code == 200:
                return resp.json()
            last_err = f"({resp.status_code}): {resp.text[:300]}"
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            break
        raise RuntimeError(f"Gemini Embedding API failed {last_err}")

    def embed_query(self, text: str) -> List[float]:
        url = f"{GEMINI_API_BASE}/models/{self.model}:embedContent?key={self.api_key}"
        payload = {
            "model": f"models/{self.model}",
            "taskType": "RETRIEVAL_QUERY",
            "content": {"parts": [{"text": text}]},
        }
        return self._post_with_retry(url, payload, timeout=30)["embedding"]["values"]

    def embed_documents(self, texts: List[str], batch_size: int = 20) -> List[List[float]]:
        url = f"{GEMINI_API_BASE}/models/{self.model}:batchEmbedContents?key={self.api_key}"
        vectors: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            payload = {
                "requests": [
                    {
                        "model": f"models/{self.model}",
                        "taskType": "RETRIEVAL_DOCUMENT",
                        "content": {"parts": [{"text": t}]},
                    }
                    for t in batch
                ]
            }
            data = self._post_with_retry(url, payload, timeout=60)
            for emb in data["embeddings"]:
                vectors.append(emb["values"])
        return vectors
