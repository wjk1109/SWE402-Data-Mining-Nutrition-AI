"""Document loading, text preprocessing, and section-aware overlapping chunking."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

@dataclass
class DocumentChunk:
    chunk_id: str
    source_file: str
    doc_title: str
    section: str
    text: str

def _read_file_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        import pypdf

        reader = pypdf.PdfReader(str(path))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    return path.read_text(encoding="utf-8")

def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    return fallback

def _split_sections(text: str) -> List[tuple[str, str]]:
    sections: List[tuple[str, str]] = []
    current_heading = "Overview"
    buf: List[str] = []
    for line in text.splitlines():
        if line.strip().startswith("## "):
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    sections.append((current_heading, body))
            current_heading = line.strip()[3:].strip()
            buf = []
        else:
            buf.append(line)
    if buf:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_heading, body))
    return sections

def _sliding_window(text: str, chunk_size: int = 700, chunk_overlap: int = 120) -> List[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            cut = max(text.rfind("\n", start + chunk_size // 2, end), text.rfind(". ", start + chunk_size // 2, end))
            if cut > start:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks

def load_and_chunk_documents(
    docs_dir: Path, chunk_size: int = 700, chunk_overlap: int = 120
) -> List[DocumentChunk]:
    all_chunks: List[DocumentChunk] = []
    files = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    for path in files:
        cleaned = clean_text(_read_file_text(path))
        doc_title = _extract_title(cleaned, fallback=path.stem)
        sections = _split_sections(cleaned)
        idx = 0
        for sec_name, sec_body in sections:
            for piece in _sliding_window(sec_body, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                idx += 1
                enriched = f"[{doc_title} | {sec_name}]\n{piece}"
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{path.stem}::chunk_{idx:02d}",
                        source_file=path.name,
                        doc_title=doc_title,
                        section=sec_name,
                        text=enriched,
                    )
                )
    return all_chunks
