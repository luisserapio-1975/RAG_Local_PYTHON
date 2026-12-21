"""Servidor Web Flask para o RAG Local PYTHON com Ollama."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Generator

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from ollama_client import OllamaClient, OllamaError
from rag_engine import SUPPORTED_EXTENSIONS, RAGEngine

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CACHE_DIR = BASE_DIR / ".rag_cache"

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB por envio

rag_engine = RAGEngine(docs_dir=DOCS_DIR, cache_dir=CACHE_DIR, chunk_size=900, overlap=180)
ollama_client = OllamaClient()

SYSTEM_PROMPT = (
    "És um assistente técnico rigoroso que responde em português claro e bem estruturado "
    "com base exclusivamente nos documentos fornecidos no contexto abaixo.\n\n"
    "Regras obrigatórias:\n"
    "1. Fundamenta a resposta nos excertos de [Fonte N] fornecidos e cita as fontes usadas "
    "(exemplo: [Fonte 1], [Fonte 2]).\n"
    "2. Se a informação não constar ou não for suficiente nos documentos fornecidos, "
    "indica isso claramente ao utilizador em vez de inventar factos.\n"
    "3. Quando apresentares código ou exemplos técnicos presentes nos documentos, "
    "utiliza blocos Markdown com a linguagem adequada (ex.: ```python).\n"
    "4. Mantém a resposta objetiva, organizada e fácil de ler."
)


def _safe_filename(raw_name: str) -> str:
    """Sanitiza nomes de ficheiro preservando acentos e espaços, bloqueando path traversal."""
    name = Path(raw_name.replace("\\", "/")).name
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().strip(".")
    if not name:
        return "documento.txt"
    return name


def _format_source_label(src: dict[str, Any]) -> str:
    doc = src.get("doc_name", "Documento")
    page = src.get("page")
    if page:
        return f"{doc} (pág. {page})"
    return doc


def _build_context_prompt(question: str, sources: list[dict[str, Any]]) -> str:
    if not sources:
        return (
            "Não foram encontrados excertos relevantes nos documentos selecionados da pasta docs/ "
            "para esta pergunta.\n\n"
            f"Pergunta do utilizador: {question}\n\n"
            "Informa claramente o utilizador que não existem excertos correspondentes nos documentos "
            "e sugere reformular a pergunta ou verificar os documentos selecionados."
        )

    blocks: list[str] = []
    for src in sources:
        label = _format_source_label(src)
        blocks.append(f"[Fonte {src['rank']}] {label} (relevância: {src['score']}%)\n{src['text']}")
    context = "\n\n---\n\n".join(blocks)
    return (
        f"CONTEXTO EXTRAÍDO DOS DOCUMENTOS (docs/):\n\n{context}\n\n"
        f"========================================\n"
        f"PERGUNTA DO UTILIZADOR: {question}\n\n"
        "Responde em português com base apenas no contexto acima e cita as fontes utilizadas "
        "(ex.: [Fonte 1])."
    )


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _format_export_txt(entries: list[dict[str, Any]], include_sources: bool = True) -> str:
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    lines: list[str] = [
        "========================================================================",
        "RAG LOCAL PYTHON (OLLAMA) — EXPORTAÇÃO DE RESPOSTA",
        f"Data de exportação: {now_str}",
        f"Total de registos: {len(entries)}",
        "========================================================================",
        "",
    ]

    for i, entry in enumerate(entries, start=1):
        question = (entry.get("question") or "").strip()
        answer = (entry.get("answer") or "").strip()
        model = (entry.get("model") or "—").strip()
        timestamp = (entry.get("timestamp") or now_str).strip()
        sources = entry.get("sources") or []
        stats = entry.get("stats") or {}

        if len(entries) > 1:
            lines.append(f"--- REGISTO #{i} ---")
        lines.append(f"Data/Hora: {timestamp}")
        lines.append(f"Modelo utilizado: {model}")

        meta_parts: list[str] = []
        if stats.get("elapsed_s") is not None:
            meta_parts.append(f"Tempo: {stats['elapsed_s']} s")
        if stats.get("tokens_per_sec") is not None:
            meta_parts.append(f"Velocidade: {stats['tokens_per_sec']} tok/s")
        if stats.get("eval_count"):
            meta_parts.append(f"Tokens gerados: {stats['eval_count']}")
        if meta_parts:
            lines.append("Métricas: " + " | ".join(meta_parts))

        lines.append("")
        lines.append("PERGUNTA:")
        lines.append(question or "—")
        lines.append("")
        lines.append("RESPOSTA:")
        lines.append(answer or "—")

        if include_sources and sources:
            lines.append("")
            lines.append(f"FONTES CONSULTADAS ({len(sources)}):")
            for idx, src in enumerate(sources, start=1):
                rank = src.get("rank", idx)
                label = _format_source_label(src)
                score = src.get("score")
                score_txt = f" | relevância: {score}%" if score is not None else ""
                excerpt = (src.get("text") or "").strip().replace("\r\n", "\n")
                lines.append(f"  [Fonte {rank}] {label}{score_txt}")
                for ex_line in excerpt.splitlines():
                    lines.append(f"    {ex_line}")
                lines.append("")

        if i < len(entries):
            lines.append("------------------------------------------------------------------------")
            lines.append("")

    # CRLF para compatibilidade perfeita com o Bloco de Notas do Windows
    return "\r\n".join(lines).rstrip("\r\n") + "\r\n"


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/status")
def api_status() -> Response:
    ollama_online = False
    models: list[dict[str, Any]] = []
    ollama_error: str | None = None

    try:
        models = ollama_client.list_models()
        ollama_online = True
    except OllamaError as exc:
        ollama_error = str(exc)

    return jsonify(
        {
            "ollama": {
                "online": ollama_online,
                "host": ollama_client.base_url,
                "models": models,
                "error": ollama_error,
            },
            "index": rag_engine.get_summary(),
        }
    )


@app.route("/api/models")
def api_models() -> tuple[Response, int] | Response:
    try:
        models = ollama_client.list_models()
        return jsonify({"online": True, "host": ollama_client.base_url, "models": models})
    except OllamaError as exc:
        return jsonify({"online": False, "host": ollama_client.base_url, "models": [], "error": str(exc)}), 503


@app.route("/api/documents")
def api_documents() -> Response:
    return jsonify(rag_engine.get_summary())


@app.route("/api/reindex", methods=["POST"])
def api_reindex() -> Response:
    payload = request.get_json(silent=True) or {}
    force = bool(payload.get("force", False))
    summary = rag_engine.index_documents(force=force)
    return jsonify(summary)


@app.route("/api/upload", methods=["POST"])
def api_upload() -> tuple[Response, int] | Response:
    if "file" not in request.files:
        return jsonify({"error": "Nenhum ficheiro selecionado."}), 400

    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Nome de ficheiro inválido."}), 400

    filename = _safe_filename(uploaded.filename)
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return jsonify({"error": f"Formato não suportado ({ext}). Formatos aceites: {allowed}"}), 400

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    target = DOCS_DIR / filename
    uploaded.save(str(target))

    summary = rag_engine.index_documents(force=False)
    return jsonify({"uploaded": filename, "index": summary})


@app.route("/api/ask", methods=["POST"])
def api_ask() -> Response | tuple[Response, int]:
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    model = (payload.get("model") or "").strip()
    top_k = max(1, min(15, int(payload.get("top_k", 5))))
    temperature = max(0.0, min(1.5, float(payload.get("temperature", 0.2))))
    selected_docs = payload.get("selected_docs")
    history = payload.get("history") or []

    if not question:
        return jsonify({"error": "Por favor, introduz uma pergunta."}), 400
    if not model:
        return jsonify({"error": "Por favor, seleciona um modelo do Ollama."}), 400

    if isinstance(selected_docs, list):
        selected_docs = [str(d) for d in selected_docs if d]
        if not selected_docs:
            return jsonify({"error": "Seleciona pelo menos um documento em docs/."}), 400
    else:
        selected_docs = None

    sources = rag_engine.search(question, top_k=top_k, selected_docs=selected_docs)

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Mantém apenas os últimos 4 turnos breves de histórico para contexto conversacional
    for turn in history[-4:]:
        q_prev = (turn.get("question") or "").strip()
        a_prev = (turn.get("answer") or "").strip()
        if q_prev and a_prev:
            messages.append({"role": "user", "content": q_prev})
            messages.append({"role": "assistant", "content": a_prev[:1500]})

    messages.append({"role": "user", "content": _build_context_prompt(question, sources)})

    def event_stream() -> Generator[str, None, None]:
        started = time.perf_counter()
        full_answer: list[str] = []
        full_thinking: list[str] = []
        final_stats: dict[str, Any] = {}

        # Envia imediatamente as fontes recuperadas
        yield _sse_event("sources", {"sources": sources})

        try:
            for item in ollama_client.stream_chat(model=model, messages=messages, temperature=temperature):
                kind = item["type"]
                if kind == "thinking":
                    full_thinking.append(item["text"])
                    yield _sse_event("thinking", {"text": item["text"]})
                elif kind == "token":
                    full_answer.append(item["text"])
                    yield _sse_event("token", {"text": item["text"]})
                elif kind == "done":
                    final_stats = item.get("stats") or {}
        except OllamaError as exc:
            yield _sse_event("error", {"error": str(exc)})
            return
        except Exception as exc:
            yield _sse_event("error", {"error": f"Erro interno ao gerar resposta: {exc}"})
            return

        elapsed_s = round(time.perf_counter() - started, 2)
        final_stats["elapsed_s"] = elapsed_s
        yield _sse_event(
            "done",
            {
                "answer": "".join(full_answer),
                "thinking": "".join(full_thinking),
                "model": model,
                "stats": final_stats,
                "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            },
        )

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
    }
    return Response(stream_with_context(event_stream()), mimetype="text/event-stream", headers=headers)


@app.route("/api/export", methods=["POST"])
def api_export() -> Response | tuple[Response, int]:
    payload = request.get_json(silent=True) or {}
    entries = payload.get("entries") or []
    include_sources = bool(payload.get("include_sources", True))
    mode = payload.get("mode", "single")

    if not isinstance(entries, list) or not entries:
        return jsonify({"error": "Não existem respostas para exportar."}), 400

    txt_content = _format_export_txt(entries, include_sources=include_sources)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"conversa_rag_{stamp}.txt" if mode == "all" else f"resposta_rag_{stamp}.txt"

    return Response(
        txt_content.encode("utf-8"),
        mimetype="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Export-Filename": filename,
        },
    )


def _startup_index() -> None:
    print(f"[RAG] A indexar documentos em: {DOCS_DIR}")
    t0 = time.perf_counter()
    summary = rag_engine.index_documents(force=False)
    dt = time.perf_counter() - t0
    print(
        f"[RAG] Pronto em {dt:.2f}s — {summary['total_documents']} documento(s), "
        f"{summary['total_pages']} página(s), {summary['total_chunks']} fragmento(s) "
        f"(novos/alterados: {summary['reindexed_files']}, em cache: {summary['reused_files']})."
    )


if __name__ == "__main__":
    _startup_index()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"[RAG] Interface web disponível em: http://{host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
