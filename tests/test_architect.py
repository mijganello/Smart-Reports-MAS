"""
Тесты для agents/architect.py.

Реальные вызовы Ollama мокируются через unittest.mock, чтобы тесты
работали без запущенного сервера и были детерминированными.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from agents.architect import ArchitectValidationError, run_architect
from schemas import BlockInstruction, ReportPlan

# ---------------------------------------------------------------------------
# Вспомогательные данные
# ---------------------------------------------------------------------------

SAMPLE_DATA = {
    "report_period": "Q1 2026",
    "summary": {"total_revenue": 4872300.5, "total_orders": 1523},
    "monthly_revenue": [
        {"month": "January", "revenue": 1420000.0},
        {"month": "February", "revenue": 1530500.75},
    ],
}

VALID_PLAN_JSON = json.dumps({
    "report_title": "Аналитика продаж Q1 2026",
    "blocks": [
        {"block_type": "metric_card",    "generation_task": "Рассчитай суммарную выручку из поля summary.total_revenue"},
        {"block_type": "trend_analysis", "generation_task": "Покажи динамику выручки по monthly_revenue[*].revenue"},
        {"block_type": "anomaly_table",  "generation_task": "Найди аномалии в monthly_revenue по резким изменениям revenue"},
    ],
})


def _make_ollama_response(content: str) -> dict:
    """Строит минимальный ответ, имитирующий ollama.chat."""
    return {"message": {"content": content}}


# ---------------------------------------------------------------------------
# Тесты успешного сценария
# ---------------------------------------------------------------------------

class TestRunArchitectSuccess:
    @patch("agents.architect.ollama.chat")
    def test_returns_report_plan(self, mock_chat):
        mock_chat.return_value = _make_ollama_response(VALID_PLAN_JSON)
        plan = run_architect(SAMPLE_DATA, "Дай общую сводку по продажам")
        assert isinstance(plan, ReportPlan)

    @patch("agents.architect.ollama.chat")
    def test_report_title_populated(self, mock_chat):
        mock_chat.return_value = _make_ollama_response(VALID_PLAN_JSON)
        plan = run_architect(SAMPLE_DATA, "Дай общую сводку по продажам")
        assert len(plan.report_title) > 0

    @patch("agents.architect.ollama.chat")
    def test_blocks_are_block_instructions(self, mock_chat):
        mock_chat.return_value = _make_ollama_response(VALID_PLAN_JSON)
        plan = run_architect(SAMPLE_DATA, "Дай общую сводку по продажам")
        assert len(plan.blocks) == 3
        for block in plan.blocks:
            assert isinstance(block, BlockInstruction)

    @patch("agents.architect.ollama.chat")
    def test_block_types_valid(self, mock_chat):
        mock_chat.return_value = _make_ollama_response(VALID_PLAN_JSON)
        plan = run_architect(SAMPLE_DATA, "Дай общую сводку по продажам")
        valid_types = {"metric_card", "trend_analysis", "anomaly_table"}
        for block in plan.blocks:
            assert block.block_type in valid_types

    @patch("agents.architect.ollama.chat")
    def test_ollama_called_with_json_format(self, mock_chat):
        mock_chat.return_value = _make_ollama_response(VALID_PLAN_JSON)
        run_architect(SAMPLE_DATA, "Покажи проблемы")
        _, kwargs = mock_chat.call_args
        assert kwargs.get("format") == "json"

    @patch("agents.architect.ollama.chat")
    def test_ollama_called_with_correct_model(self, mock_chat):
        mock_chat.return_value = _make_ollama_response(VALID_PLAN_JSON)
        run_architect(SAMPLE_DATA, "Покажи проблемы")
        _, kwargs = mock_chat.call_args
        assert kwargs.get("model") == "llama3:8b"

    @patch("agents.architect.ollama.chat")
    def test_user_prompt_in_message(self, mock_chat):
        mock_chat.return_value = _make_ollama_response(VALID_PLAN_JSON)
        prompt = "Уникальный запрос XYZ-123"
        run_architect(SAMPLE_DATA, prompt)
        _, kwargs = mock_chat.call_args
        messages = kwargs.get("messages", [])
        user_msg = next(m for m in messages if m["role"] == "user")
        assert prompt in user_msg["content"]

    @patch("agents.architect.ollama.chat")
    def test_skeleton_sent_not_raw_data(self, mock_chat):
        """Проверяем, что модели отправляется скелет, а не полные данные."""
        mock_chat.return_value = _make_ollama_response(VALID_PLAN_JSON)
        run_architect(SAMPLE_DATA, "Сводка")
        _, kwargs = mock_chat.call_args
        messages = kwargs.get("messages", [])
        user_msg = next(m for m in messages if m["role"] == "user")
        # Значение revenue не должно попасть в скелет
        assert "4872300" not in user_msg["content"]
        # Ключи верхнего уровня должны присутствовать
        assert "summary" in user_msg["content"]


# ---------------------------------------------------------------------------
# Тесты обработки ошибок
# ---------------------------------------------------------------------------

class TestRunArchitectErrors:
    @patch("agents.architect.ollama.chat")
    def test_invalid_json_raises_architect_error(self, mock_chat):
        mock_chat.return_value = _make_ollama_response("не JSON вообще")
        with pytest.raises(ArchitectValidationError):
            run_architect(SAMPLE_DATA, "Любой запрос")

    @patch("agents.architect.ollama.chat")
    def test_wrong_schema_raises_architect_error(self, mock_chat):
        bad_json = json.dumps({"wrong_key": "value", "blocks": []})
        mock_chat.return_value = _make_ollama_response(bad_json)
        with pytest.raises(ArchitectValidationError):
            run_architect(SAMPLE_DATA, "Любой запрос")

    @patch("agents.architect.ollama.chat")
    def test_invalid_block_type_raises_architect_error(self, mock_chat):
        bad_plan = json.dumps({
            "report_title": "Test",
            "blocks": [{"block_type": "unknown_type", "generation_task": "do something"}],
        })
        mock_chat.return_value = _make_ollama_response(bad_plan)
        with pytest.raises(ArchitectValidationError):
            run_architect(SAMPLE_DATA, "Любой запрос")

    @patch("agents.architect.ollama.chat")
    def test_error_message_contains_raw_response(self, mock_chat):
        raw = "BROKEN_OUTPUT"
        mock_chat.return_value = _make_ollama_response(raw)
        with pytest.raises(ArchitectValidationError, match=raw):
            run_architect(SAMPLE_DATA, "Запрос")
