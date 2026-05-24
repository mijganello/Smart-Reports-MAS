from __future__ import annotations

import os
from typing import TYPE_CHECKING, Literal

import ollama

if TYPE_CHECKING:
    from log_collector import LogCollector

LLMMode = Literal["ollama", "deepseek"]

_OLLAMA_MODEL = "llama3:8b"
_DEEPSEEK_MODEL = "deepseek-chat"
_DEEPSEEK_BASE_URL = "https://api.deepseek.com"


def _format_messages(messages: list[dict]) -> str:
    """Форматирует список сообщений в читаемый текст для логов."""
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "?").upper()
        content = str(msg.get("content", ""))
        parts.append(f"[{role}]\n{content}")
    return "\n\n" + "─" * 60 + "\n\n".join(parts) + "\n" + "─" * 60


def chat(
    messages: list[dict],
    mode: LLMMode,
    *,
    force_json: bool = True,
    logger: "LogCollector | None" = None,
    source: str = "LLM",
) -> str:
    """Единый интерфейс к LLM: Ollama (локальная) или DeepSeek API.

    Args:
        messages: Список сообщений в формате [{"role": ..., "content": ...}].
        mode: Режим работы — "ollama" или "deepseek".
        force_json: Запросить у модели ответ строго в JSON.
        logger: Коллектор логов (необязательный).
        source: Имя источника для записей лога (например «Архитектор»).

    Returns:
        Текстовое содержимое ответа модели.

    Raises:
        ValueError: Если DEEPSEEK_API_KEY не задан при mode="deepseek".
    """
    model_name = _OLLAMA_MODEL if mode == "ollama" else _DEEPSEEK_MODEL

    if logger:
        logger.llm(
            source,
            f"→ Запрос к {model_name} ({mode})",
            detail=_format_messages(messages),
        )

    if mode == "ollama":
        response = ollama.chat(
            model=_OLLAMA_MODEL,
            messages=messages,
            format="json" if force_json else None,
        )
        result = response["message"]["content"]

    elif mode == "deepseek":
        # Импортируем здесь, чтобы не падало при отсутствии openai в ollama-режиме
        from openai import OpenAI  # type: ignore[import-untyped]

        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY не задан. Добавьте его в .env файл."
            )

        client = OpenAI(api_key=api_key, base_url=_DEEPSEEK_BASE_URL)

        kwargs: dict = {
            "model": _DEEPSEEK_MODEL,
            "messages": messages,
        }
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}

        response = client.chat.completions.create(**kwargs)
        result = response.choices[0].message.content or ""

    else:
        raise ValueError(f"Неизвестный режим LLM: {mode!r}")

    if logger:
        logger.llm(
            source,
            f"← Ответ от {model_name} ({len(result)} симв.)",
            detail=result,
        )

    return result

