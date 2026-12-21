"""Cliente HTTP simples para comunicar com uma instância local do Ollama."""

from __future__ import annotations

import json
import os
from typing import Any, Generator

import httpx

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")


class OllamaError(Exception):
    """Erro de comunicação ou execução no servidor Ollama."""


def _format_size_gb(num_bytes: int | float | None) -> str:
    if not num_bytes:
        return "—"
    gb = num_bytes / (1024 ** 3)
    return f"{gb:.1f} GB"


class OllamaClient:
    def __init__(self, base_url: str = DEFAULT_OLLAMA_HOST, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def check_health(self) -> bool:
        try:
            with httpx.Client(timeout=3.0) as client:
                response = client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[dict[str, Any]]:
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                payload = response.json()
        except httpx.ConnectError as exc:
            raise OllamaError(
                f"Não foi possível ligar ao Ollama em {self.base_url}. "
                "Confirme que o Ollama está iniciado no computador."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Erro ao obter a lista de modelos do Ollama: {exc}") from exc

        models: list[dict[str, Any]] = []
        for item in payload.get("models", []):
            details = item.get("details") or {}
            name = item.get("name") or ""
            if not name:
                continue
            models.append(
                {
                    "name": name,
                    "size_bytes": item.get("size", 0),
                    "size_label": _format_size_gb(item.get("size")),
                    "parameter_size": details.get("parameter_size", ""),
                    "quantization": details.get("quantization_level", ""),
                    "family": details.get("family", ""),
                    "modified_at": item.get("modified_at", ""),
                }
            )

        # Ordena por tamanho crescente para facilitar encontrar modelos rápidos
        models.sort(key=lambda m: (m["size_bytes"] or 0, m["name"].lower()))
        return models

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
    ) -> Generator[dict[str, Any], None, None]:
        """Envia uma conversa para /api/chat em streaming e emite eventos."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": max(0.0, min(2.0, float(temperature))),
            },
        }

        timeout = httpx.Timeout(connect=10.0, read=self.timeout, write=30.0, pool=10.0)
        try:
            with httpx.Client(timeout=timeout) as client:
                with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                    if response.status_code != 200:
                        raw = response.read().decode("utf-8", errors="replace")
                        try:
                            err_msg = json.loads(raw).get("error", raw)
                        except json.JSONDecodeError:
                            err_msg = raw
                        raise OllamaError(f"Ollama respondeu com erro ({response.status_code}): {err_msg}")

                    for line in response.iter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        if chunk.get("error"):
                            raise OllamaError(str(chunk["error"]))

                        msg = chunk.get("message") or {}
                        thinking = msg.get("thinking") or ""
                        content = msg.get("content") or ""

                        if thinking:
                            yield {"type": "thinking", "text": thinking}
                        if content:
                            yield {"type": "token", "text": content}

                        if chunk.get("done"):
                            eval_count = chunk.get("eval_count") or 0
                            eval_duration_ns = chunk.get("eval_duration") or 0
                            total_duration_ns = chunk.get("total_duration") or 0
                            tok_per_sec = (
                                round(eval_count / (eval_duration_ns / 1e9), 1)
                                if eval_count and eval_duration_ns
                                else None
                            )
                            yield {
                                "type": "done",
                                "stats": {
                                    "eval_count": eval_count,
                                    "prompt_eval_count": chunk.get("prompt_eval_count") or 0,
                                    "total_duration_s": round(total_duration_ns / 1e9, 2)
                                    if total_duration_ns
                                    else None,
                                    "tokens_per_sec": tok_per_sec,
                                },
                            }
        except httpx.ConnectError as exc:
            raise OllamaError(
                f"Não foi possível ligar ao Ollama em {self.base_url}. "
                "Confirme que o serviço Ollama está em execução."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise OllamaError(
                f"O modelo '{model}' demorou demasiado tempo a responder (timeout)."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Falha na ligação ao Ollama: {exc}") from exc
