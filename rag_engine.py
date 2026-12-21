"""Motor RAG local: leitura de documentos em docs/, cache em disco e pesquisa híbrida BM25 + TF-IDF."""

from __future__ import annotations

import json
import math
import re
import threading
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json", ".docx"}

# Palavras funcionais (PT + EN) para melhorar precisão da recuperação sem remover termos de programação
STOPWORDS = {
    "a", "as", "o", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "num", "numa", "nuns", "numas", "por", "pelo", "pela",
    "pelos", "pelas", "para", "pra", "com", "sem", "sob", "sobre", "entre", "ate", "apos",
    "e", "ou", "mas", "porem", "contudo", "todavia", "entretanto", "que", "se", "como",
    "quando", "onde", "porque", "porquê", "pois", "tambem", "ja", "ainda", "muito", "muita",
    "muitos", "muitas", "pouco", "pouca", "mais", "menos", "tão", "tao", "este", "esta",
    "estes", "estas", "esse", "essa", "esses", "essas", "aquele", "aquela", "aqueles",
    "aquelas", "isto", "isso", "aquilo", "ele", "ela", "eles", "elas", "nos", "vos", "eu",
    "tu", "voce", "voces", "meu", "minha", "seu", "sua", "nosso", "nossa", "ser", "estar",
    "ter", "haver", "foi", "era", "sao", "são", "eh", "esta", "estao", "vai", "vao", "pode",
    "podem", "qual", "quais", "quem", "cujo", "cuja", "nao", "sim", "ao", "aos", "à", "às",
    "the", "and", "or", "of", "to", "a", "an", "on", "at", "by", "this", "that", "these",
    "those", "be", "been", "being", "are", "was", "were", "have", "has", "had", "do", "does",
    "did", "will", "would", "can", "could", "should", "may", "might", "from", "with", "into",
}

TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
HYPHEN_WRAP_PATTERN = re.compile(r"([A-Za-zÀ-ÿ])-\s*\n\s*([A-Za-zÀ-ÿ])")
MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")
MULTI_SPACE_PATTERN = re.compile(r"[ \t]{2,}")


def normalize_text(text: str) -> str:
    """Remove acentos e converte para minúsculas mantendo letras, números e underscore."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    norm = normalize_text(text)
    raw = TOKEN_PATTERN.findall(norm)
    return [tok for tok in raw if len(tok) >= 2 and tok not in STOPWORDS]


def clean_extracted_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = HYPHEN_WRAP_PATTERN.sub(r"\1\2", text)
    # Remove linhas compostas apenas por pontos/traços de índices de livros (ex.: ". . . . 12")
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        stripped = MULTI_SPACE_PATTERN.sub(" ", line).strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        cleaned_lines.append(stripped)
    text = "\n".join(cleaned_lines)
    text = MULTI_NEWLINE_PATTERN.sub("\n\n", text)
    return text.strip()


def split_into_chunks(text: str, chunk_size: int = 900, overlap: int = 180) -> list[str]:
    """Divide texto em fragmentos sobrepostos preservando fronteiras de parágrafo/frase."""
    text = clean_extracted_text(text)
    if len(text) < 40:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Tenta cortar primeiro em parágrafo, depois frase, depois espaço
            window = text[start + int(chunk_size * 0.55):end]
            cut = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
                pos = window.rfind(sep)
                if pos != -1:
                    cut = start + int(chunk_size * 0.55) + pos + len(sep)
                    break
            if cut != -1 and cut > start:
                end = cut

        chunk = text[start:end].strip()
        if len(chunk) >= 40:
            chunks.append(chunk)

        if end >= length:
            break
        next_start = max(start + 1, end - overlap)
        # Avança para início de palavra
        if next_start < length and text[next_start - 1] not in " \n":
            ws = text.find(" ", next_start)
            if ws != -1 and ws < end:
                next_start = ws + 1
        start = next_start

    return chunks


def _extract_pdf(path: Path) -> tuple[list[tuple[int | None, str]], list[str]]:
    pages: list[tuple[int | None, str]] = []
    warnings: list[str] = []
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            warnings.append("PDF encriptado — não foi possível extrair texto.")
            return [], warnings

    for idx, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception as exc:
            warnings.append(f"Erro na página {idx}: {exc}")
            txt = ""
        cleaned = clean_extracted_text(txt)
        if cleaned:
            pages.append((idx, cleaned))
    return pages, warnings


def _extract_docx(path: Path) -> tuple[list[tuple[int | None, str]], list[str]]:
    paragraphs: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return [], ["Ficheiro DOCX inválido (word/document.xml ausente)."]
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    for para in root.findall(".//w:p", ns):
        texts = [node.text for node in para.findall(".//w:t", ns) if node.text]
        if texts:
            paragraphs.append("".join(texts))

    joined = clean_extracted_text("\n\n".join(paragraphs))
    return ([(None, joined)] if joined else []), []


def _extract_text_file(path: Path) -> tuple[list[tuple[int | None, str]], list[str]]:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            content = path.read_text(encoding=encoding)
            cleaned = clean_extracted_text(content)
            return ([(None, cleaned)] if cleaned else []), []
        except UnicodeDecodeError:
            continue
    return [], ["Não foi possível descodificar a codificação de texto do ficheiro."]


def extract_document_sections(path: Path) -> tuple[list[tuple[int | None, str]], int, list[str]]:
    """Extrai secções (página, texto) e devolve também o total de páginas (quando aplicável)."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        sections, warnings = _extract_pdf(path)
        try:
            total_pages = len(PdfReader(str(path)).pages)
        except Exception:
            total_pages = len(sections)
        return sections, total_pages, warnings
    if ext == ".docx":
        sections, warnings = _extract_docx(path)
        return sections, 0, warnings
    sections, warnings = _extract_text_file(path)
    return sections, 0, warnings


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_name: str
    page: int | None
    chunk_index: int
    text: str


@dataclass
class DocumentMeta:
    name: str
    extension: str
    size_bytes: int
    mtime_ns: int
    pages: int
    chunks: int
    chars: int
    warnings: list[str]


class RAGEngine:
    def __init__(
        self,
        docs_dir: Path | str = "docs",
        cache_dir: Path | str = ".rag_cache",
        chunk_size: int = 900,
        overlap: int = 180,
    ) -> None:
        self.docs_dir = Path(docs_dir).resolve()
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_file = self.cache_dir / "index_cache.json"
        self.chunk_size = chunk_size
        self.overlap = overlap

        self._lock = threading.RLock()
        self._docs: dict[str, DocumentMeta] = {}
        self._chunks: list[ChunkRecord] = []
        self._chunks_by_doc: dict[str, list[ChunkRecord]] = {}
        self._last_indexed: str | None = None

        # Estruturas de índice lexical (BM25 + TF-IDF)
        self._doc_freqs: Counter[str] = Counter()
        self._idf_bm25: dict[str, float] = {}
        self._idf_tfidf: dict[str, float] = {}
        self._chunk_tfs: list[Counter[str]] = []
        self._chunk_lens: np.ndarray = np.array([], dtype=np.float32)
        self._avg_chunk_len: float = 1.0
        self._chunk_tfidf_norms: np.ndarray = np.array([], dtype=np.float32)
        self._chunk_norm_texts: list[str] = []
        self._inverted_index: dict[str, list[tuple[int, int]]] = {}

    def _load_cache(self) -> tuple[dict[str, DocumentMeta], dict[str, list[ChunkRecord]]]:
        if not self.cache_file.exists():
            return {}, {}
        try:
            raw = json.loads(self.cache_file.read_text(encoding="utf-8"))
            if raw.get("chunk_size") != self.chunk_size or raw.get("overlap") != self.overlap:
                return {}, {}
            cached_docs: dict[str, DocumentMeta] = {}
            for name, meta in raw.get("docs", {}).items():
                cached_docs[name] = DocumentMeta(**meta)
            cached_chunks: dict[str, list[ChunkRecord]] = {}
            for name, items in raw.get("chunks_by_doc", {}).items():
                cached_chunks[name] = [ChunkRecord(**item) for item in items]
            return cached_docs, cached_chunks
        except Exception:
            return {}, {}

    def _save_cache(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "last_indexed": self._last_indexed,
            "docs": {name: asdict(meta) for name, meta in self._docs.items()},
            "chunks_by_doc": {
                name: [asdict(c) for c in items] for name, items in self._chunks_by_doc.items()
            },
        }
        tmp = self.cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache_file)

    def index_documents(self, force: bool = False) -> dict[str, Any]:
        """Lê docs/, reutiliza cache para ficheiros inalterados e constrói o índice BM25/TF-IDF."""
        with self._lock:
            self.docs_dir.mkdir(parents=True, exist_ok=True)
            cached_docs, cached_chunks = ({}, {}) if force else self._load_cache()

            disk_files = sorted(
                (
                    p
                    for p in self.docs_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                ),
                key=lambda p: p.name.lower(),
            )

            new_docs: dict[str, DocumentMeta] = {}
            new_chunks_by_doc: dict[str, list[ChunkRecord]] = {}
            reindexed_count = 0
            reused_count = 0

            for path in disk_files:
                stat = path.stat()
                name = path.name
                cached_meta = cached_docs.get(name)
                if (
                    not force
                    and cached_meta
                    and cached_meta.size_bytes == stat.st_size
                    and cached_meta.mtime_ns == stat.st_mtime_ns
                    and name in cached_chunks
                ):
                    new_docs[name] = cached_meta
                    new_chunks_by_doc[name] = cached_chunks[name]
                    reused_count += 1
                    continue

                sections, total_pages, warnings = extract_document_sections(path)
                doc_chunks: list[ChunkRecord] = []
                total_chars = 0
                c_idx = 0
                for page_num, section_text in sections:
                    total_chars += len(section_text)
                    for piece in split_into_chunks(section_text, self.chunk_size, self.overlap):
                        c_idx += 1
                        doc_chunks.append(
                            ChunkRecord(
                                chunk_id=f"{name}::c{c_idx}",
                                doc_name=name,
                                page=page_num,
                                chunk_index=c_idx,
                                text=piece,
                            )
                        )

                if not doc_chunks and not warnings:
                    warnings.append("Nenhum texto legível encontrado neste documento.")

                new_docs[name] = DocumentMeta(
                    name=name,
                    extension=path.suffix.lower(),
                    size_bytes=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    pages=total_pages,
                    chunks=len(doc_chunks),
                    chars=total_chars,
                    warnings=warnings,
                )
                new_chunks_by_doc[name] = doc_chunks
                reindexed_count += 1

            self._docs = new_docs
            self._chunks_by_doc = new_chunks_by_doc
            self._chunks = [c for name in sorted(new_chunks_by_doc) for c in new_chunks_by_doc[name]]
            self._last_indexed = datetime.now(timezone.utc).isoformat()

            self._build_lexical_index()
            self._save_cache()

            summary = self.get_summary()
            summary["reindexed_files"] = reindexed_count
            summary["reused_files"] = reused_count
            return summary

    def _build_lexical_index(self) -> None:
        num_chunks = len(self._chunks)
        self._doc_freqs = Counter()
        self._chunk_tfs = []
        self._inverted_index = {}
        self._chunk_norm_texts = []

        if num_chunks == 0:
            self._idf_bm25 = {}
            self._idf_tfidf = {}
            self._chunk_lens = np.array([], dtype=np.float32)
            self._avg_chunk_len = 1.0
            self._chunk_tfidf_norms = np.array([], dtype=np.float32)
            return

        lens = np.zeros(num_chunks, dtype=np.float32)
        for idx, chunk in enumerate(self._chunks):
            norm_text = normalize_text(chunk.text)
            self._chunk_norm_texts.append(norm_text)
            tokens = [tok for tok in TOKEN_PATTERN.findall(norm_text) if len(tok) >= 2 and tok not in STOPWORDS]
            tf = Counter(tokens)
            self._chunk_tfs.append(tf)
            lens[idx] = float(len(tokens))
            for term, freq in tf.items():
                self._doc_freqs[term] += 1
                self._inverted_index.setdefault(term, []).append((idx, freq))

        self._chunk_lens = lens
        self._avg_chunk_len = float(np.mean(lens)) if np.mean(lens) > 0 else 1.0

        self._idf_bm25 = {
            term: math.log(1.0 + (num_chunks - df + 0.5) / (df + 0.5))
            for term, df in self._doc_freqs.items()
        }
        self._idf_tfidf = {
            term: math.log((1.0 + num_chunks) / (1.0 + df)) + 1.0
            for term, df in self._doc_freqs.items()
        }

        norms = np.zeros(num_chunks, dtype=np.float32)
        for idx, tf in enumerate(self._chunk_tfs):
            sq = 0.0
            for term, freq in tf.items():
                weight = (1.0 + math.log(freq)) * self._idf_tfidf[term]
                sq += weight * weight
            norms[idx] = math.sqrt(sq) if sq > 0 else 1.0
        self._chunk_tfidf_norms = norms

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            docs_list = [asdict(self._docs[k]) for k in sorted(self._docs, key=str.lower)]
            return {
                "docs_dir": str(self.docs_dir),
                "total_documents": len(docs_list),
                "total_pages": sum(d["pages"] for d in docs_list),
                "total_chunks": len(self._chunks),
                "last_indexed": self._last_indexed,
                "documents": docs_list,
                "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
            }

    def search(
        self,
        query: str,
        top_k: int = 5,
        selected_docs: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Pesquisa híbrida BM25 + TF-IDF cosseno com bónus de bigramas exatos."""
        with self._lock:
            if not self._chunks:
                return []

            query_tokens = tokenize(query)
            if not query_tokens:
                return []

            allowed_docs = set(selected_docs) if selected_docs else None
            num_chunks = len(self._chunks)

            bm25_scores = np.zeros(num_chunks, dtype=np.float64)
            tfidf_dots = np.zeros(num_chunks, dtype=np.float64)

            k1 = 1.5
            b = 0.75
            query_tf = Counter(query_tokens)

            # Peso do vetor da consulta para cosseno TF-IDF
            q_norm_sq = 0.0
            for term, q_freq in query_tf.items():
                idf_tf = self._idf_tfidf.get(term)
                if idf_tf is None:
                    continue
                q_w = (1.0 + math.log(q_freq)) * idf_tf
                q_norm_sq += q_w * q_w
                idf_bm = self._idf_bm25[term]

                for doc_idx, d_freq in self._inverted_index.get(term, ()):
                    if allowed_docs is not None and self._chunks[doc_idx].doc_name not in allowed_docs:
                        continue
                    dl = self._chunk_lens[doc_idx]
                    denom = d_freq + k1 * (1.0 - b + b * (dl / self._avg_chunk_len))
                    bm25_scores[doc_idx] += idf_bm * (d_freq * (k1 + 1.0)) / denom
                    d_w = (1.0 + math.log(d_freq)) * idf_tf
                    tfidf_dots[doc_idx] += q_w * d_w

            q_norm = math.sqrt(q_norm_sq) if q_norm_sq > 0 else 1.0
            tfidf_cos = tfidf_dots / (self._chunk_tfidf_norms * q_norm)

            max_bm25 = float(np.max(bm25_scores))
            if max_bm25 <= 0:
                return []

            bm25_norm = bm25_scores / max_bm25
            max_cos = float(np.max(tfidf_cos))
            cos_norm = tfidf_cos / max_cos if max_cos > 0 else tfidf_cos

            combined = 0.65 * bm25_norm + 0.35 * cos_norm

            # Bónus ligeiro quando bigramas da pergunta aparecem literalmente no fragmento
            bigrams = [f"{query_tokens[i]} {query_tokens[i + 1]}" for i in range(len(query_tokens) - 1)]
            candidate_count = min(max(top_k * 4, 20), num_chunks)
            if candidate_count >= num_chunks:
                candidates = np.arange(num_chunks)
            else:
                candidates = np.argpartition(combined, -candidate_count)[-candidate_count:]

            scored_candidates: list[tuple[float, int]] = []
            for idx_np in candidates:
                idx = int(idx_np)
                score = float(combined[idx])
                if score <= 0:
                    continue
                if allowed_docs is not None and self._chunks[idx].doc_name not in allowed_docs:
                    continue
                if bigrams:
                    norm_txt = self._chunk_norm_texts[idx]
                    matches = sum(1 for bg in bigrams if bg in norm_txt)
                    if matches:
                        score += min(0.18, 0.06 * matches)
                scored_candidates.append((score, idx))

            scored_candidates.sort(key=lambda item: item[0], reverse=True)
            if not scored_candidates:
                return []

            top_raw = scored_candidates[0][0]
            results: list[dict[str, Any]] = []
            for rank, (raw_score, idx) in enumerate(scored_candidates[: max(1, top_k)], start=1):
                chunk = self._chunks[idx]
                rel_score = round(min(100.0, (raw_score / top_raw) * 100.0), 1) if top_raw > 0 else 0.0
                results.append(
                    {
                        "rank": rank,
                        "chunk_id": chunk.chunk_id,
                        "doc_name": chunk.doc_name,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "score": rel_score,
                        "raw_score": round(raw_score, 4),
                        "text": chunk.text,
                    }
                )
            return results
