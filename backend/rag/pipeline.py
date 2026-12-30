"""End-to-end RAG pipeline inside the unified backend (with retry & source citations)."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List

import requests
from dotenv import find_dotenv, load_dotenv

from backend.rag.embeddings import GEMINI_API_BASE, GeminiEmbedder
from backend.rag.preprocess import load_and_chunk_documents
from backend.rag.vector_store import NutritionVectorStore

load_dotenv(find_dotenv())

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCS_DIR = BACKEND_ROOT / "documents"
DEFAULT_INDEX_PATH = BACKEND_ROOT / "index" / "vector_store.json"

SYSTEM_PROMPT = """You are a factual Supermarket Food Nutrition Guideline Assistant.
Follow these rules strictly:
1. Answer the user's question using ONLY the provided reference passages below.
2. Every factual claim or numeric threshold MUST include an inline source citation formatted as [Source: <source_file> | <section>].
3. If different sources give different thresholds, clarify their scope (daily total vs. per-100g concentration vs. local policy) and never average them.
4. If the provided passages do NOT contain enough information to answer the question, explicitly state that the knowledge base does not cover this topic and do NOT fabricate facts.
5. Keep the answer clear, structured, and concise. Reply in the same language as the user's question."""

class NutritionRAGPipeline:
    def __init__(
        self,
        docs_dir: Path = DEFAULT_DOCS_DIR,
        index_path: Path = DEFAULT_INDEX_PATH,
        chunk_size: int = 700,
        chunk_overlap: int = 120,
    ) -> None:
        self.docs_dir = docs_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.llm_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        self.embedder = GeminiEmbedder(api_key=self.api_key)
        self.store = NutritionVectorStore(local_index_path=index_path)

    def ingest(self) -> Dict[str, Any]:
        chunks = load_and_chunk_documents(
            self.docs_dir, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        records = [
            {
                "chunk_id": c.chunk_id,
                "source_file": c.source_file,
                "doc_title": c.doc_title,
                "section": c.section,
                "text": c.text,
                "embedding": emb,
            }
            for c, emb in zip(chunks, embeddings)
        ]
        n = self.store.upsert_records(records)
        return {
            "documents_indexed": len({c.source_file for c in chunks}),
            "chunks_indexed": n,
            "embedding_model": self.embedder.model,
            "embedding_dim": len(embeddings[0]) if embeddings else 0,
            "vector_backend": self.store.backend,
        }

    def ensure_indexed(self) -> None:
        if self.store.count() == 0:
            self.ingest()

    def retrieve(self, question: str, top_k: int = 4) -> List[Dict[str, Any]]:
        self.ensure_indexed()
        q_emb = self.embedder.embed_query(question)
        return self.store.search(q_emb, top_k=top_k)

    def _generate_answer(self, question: str, hits: List[Dict[str, Any]]) -> str:
        context_blocks = [
            f"--- Passage {i} (source_file={h['source_file']}, section={h['section']}, similarity={h['score']}) ---\n{h['text']}"
            for i, h in enumerate(hits, start=1)
        ]
        user_prompt = f"Reference Passages:\n{'\n\n'.join(context_blocks)}\n\nUser Question: {question}"
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 700},
        }
        candidates = [self.llm_model, "gemini-flash-lite-latest", "gemini-flash-latest"]
        last_err = ""
        for attempt in range(4):
            mdl = candidates[min(attempt, len(candidates) - 1)] if attempt >= 1 else self.llm_model
            url = f"{GEMINI_API_BASE}/models/{mdl}:generateContent?key={self.api_key}"
            try:
                resp = requests.post(url, json=payload, timeout=(10, 45))
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_err = f"(network timeout/error on {mdl}): {exc}"
                if attempt < 3:
                    time.sleep(2 * (attempt + 1))
                    continue
                break
            if resp.status_code == 200:
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            last_err = f"({resp.status_code} on {mdl}): {resp.text[:300]}"
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2 * (attempt + 1))
                continue
            break
        raise RuntimeError(f"Gemini RAG generateContent failed {last_err}")

    def ask(self, question: str, top_k: int = 4) -> Dict[str, Any]:
        hits = self.retrieve(question, top_k=top_k)
        answer = self._generate_answer(question, hits)
        unique_citations = []
        seen = set()
        for h in hits:
            key = (h["source_file"], h["section"])
            if key not in seen:
                seen.add(key)
                unique_citations.append(
                    {
                        "source_file": h["source_file"],
                        "doc_title": h["doc_title"],
                        "section": h["section"],
                        "similarity": h["score"],
                    }
                )
        return {
            "question": question,
            "answer": answer,
            "citations": unique_citations,
            "retrieved_chunks": hits,
            "llm_model": self.llm_model,
            "embedding_model": self.embedder.model,
            "vector_backend": self.store.backend,
        }
