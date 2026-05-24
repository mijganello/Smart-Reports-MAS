"""
Тесты для agents/generator.py.
Вызовы Ollama мокируются, чтобы тесты были детерминированными.
"""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from agents.generator import BLOCK_DISPATCHER, GeneratorValidationError, run_generator
from schemas import (
    AnomalyBlockStructure,
    BlockInstruction,
    MetricCardStructure,
    TrendBlockStructure,
)

# ---------------------------------------------------------------------------
# Вспомогательные данные
# ---------------------------------------------------------------------------

SAMPLE_DATA = {
    "summary": {"total_revenue": 4872300.5, "total_orders": 1523},
    "monthly_revenue": [
        {"month": "January",  "revenue": 1420000.0},
        {"month": "February", "revenue": 1530500.75},
        {"month": "March",    "revenue": 1921799.75},
    ],
    "anomalies_flag": {
        "SKU-004": {"reason": "low rating", "delta": -0.1},
    },
}

METRIC_CARD_JSON = json.dumps({
    "metric_name": "Общая выручка",
    "value": 4872300.5,
    "is_positive_trend": True,
    "ai_interpretation": "Выручка за квартал превысила 4.8 млн рублей.",
})

TREND_JSON = json.dumps({
    "title": "Динамика выручки по месяцам",
    "metric_key": "monthly_revenue",
    "triggers": [
        "Рост спроса в марте",
        "Выход нового продукта",
        "Снижение цен конкурентов",
    ],
})

ANOMALY_JSON = json.dumps({
    "title": "Аномальные SKU",
    "anomaly_keys": ["SKU-004"],
    "justification": "Рейтинг ниже порогового значения 4.0",
})


def _resp(content: str) -> dict:
    return {"message": {"content": content}}


INSTRUCTION_METRIC   = BlockInstruction(block_type="metric_card",    generation_task="Рассчитай общую выручку")
INSTRUCTION_TREND    = BlockInstruction(block_type="trend_analysis",  generation_task="Покажи тренд по monthly_revenue")
INSTRUCTION_ANOMALY  = BlockInstruction(block_type="anomaly_table",   generation_task="Найди аномалии в anomalies_flag")


# ---------------------------------------------------------------------------
# Тесты словаря-диспетчера
# ---------------------------------------------------------------------------

class TestBlockDispatcher:
    def test_all_block_types_registered(self):
        assert "metric_card"    in BLOCK_DISPATCHER
        assert "trend_analysis" in BLOCK_DISPATCHER
        assert "anomaly_table"  in BLOCK_DISPATCHER

    def test_schemas_mapped_correctly(self):
        assert BLOCK_DISPATCHER["metric_card"].schema    is MetricCardStructure
        assert BLOCK_DISPATCHER["trend_analysis"].schema is TrendBlockStructure
        assert BLOCK_DISPATCHER["anomaly_table"].schema  is AnomalyBlockStructure

    def test_each_entry_has_non_empty_prompt(self):
        for block_type, entry in BLOCK_DISPATCHER.items():
            assert len(entry.system_prompt) > 50, f"Промпт для {block_type} слишком короткий"


# ---------------------------------------------------------------------------
# Тесты успешного сценария
# ---------------------------------------------------------------------------

class TestRunGeneratorSuccess:
    @patch("agents.generator.ollama.chat")
    def test_metric_card_returns_correct_type(self, mock_chat):
        mock_chat.return_value = _resp(METRIC_CARD_JSON)
        result = run_generator(SAMPLE_DATA, INSTRUCTION_METRIC)
        assert isinstance(result, MetricCardStructure)

    @patch("agents.generator.ollama.chat")
    def test_trend_block_returns_correct_type(self, mock_chat):
        mock_chat.return_value = _resp(TREND_JSON)
        result = run_generator(SAMPLE_DATA, INSTRUCTION_TREND)
        assert isinstance(result, TrendBlockStructure)

    @patch("agents.generator.ollama.chat")
    def test_anomaly_block_returns_correct_type(self, mock_chat):
        mock_chat.return_value = _resp(ANOMALY_JSON)
        result = run_generator(SAMPLE_DATA, INSTRUCTION_ANOMALY)
        assert isinstance(result, AnomalyBlockStructure)

    @patch("agents.generator.ollama.chat")
    def test_metric_card_fields(self, mock_chat):
        mock_chat.return_value = _resp(METRIC_CARD_JSON)
        result = run_generator(SAMPLE_DATA, INSTRUCTION_METRIC)
        assert result.value == pytest.approx(4872300.5)
        assert result.is_positive_trend is True

    @patch("agents.generator.ollama.chat")
    def test_trend_block_triggers_count(self, mock_chat):
        mock_chat.return_value = _resp(TREND_JSON)
        result = run_generator(SAMPLE_DATA, INSTRUCTION_TREND)
        assert 3 <= len(result.triggers) <= 5

    @patch("agents.generator.ollama.chat")
    def test_ollama_called_with_json_format(self, mock_chat):
        mock_chat.return_value = _resp(METRIC_CARD_JSON)
        run_generator(SAMPLE_DATA, INSTRUCTION_METRIC)
        _, kwargs = mock_chat.call_args
        assert kwargs.get("format") == "json"

    @patch("agents.generator.ollama.chat")
    def test_ollama_called_with_correct_model(self, mock_chat):
        mock_chat.return_value = _resp(METRIC_CARD_JSON)
        run_generator(SAMPLE_DATA, INSTRUCTION_METRIC)
        _, kwargs = mock_chat.call_args
        assert kwargs.get("model") == "llama3:8b"

    @patch("agents.generator.ollama.chat")
    def test_generation_task_in_user_message(self, mock_chat):
        mock_chat.return_value = _resp(METRIC_CARD_JSON)
        run_generator(SAMPLE_DATA, INSTRUCTION_METRIC)
        _, kwargs = mock_chat.call_args
        messages = kwargs.get("messages", [])
        user_msg = next(m for m in messages if m["role"] == "user")
        assert INSTRUCTION_METRIC.generation_task in user_msg["content"]

    @patch("agents.generator.ollama.chat")
    def test_raw_data_sent_in_user_message(self, mock_chat):
        """Генератор передаёт полные данные, а не скелет."""
        mock_chat.return_value = _resp(METRIC_CARD_JSON)
        run_generator(SAMPLE_DATA, INSTRUCTION_METRIC)
        _, kwargs = mock_chat.call_args
        messages = kwargs.get("messages", [])
        user_msg = next(m for m in messages if m["role"] == "user")
        # Конкретное значение должно присутствовать в запросе
        assert "4872300.5" in user_msg["content"]

    @patch("agents.generator.ollama.chat")
    def test_correct_system_prompt_dispatched(self, mock_chat):
        """Для каждого типа блока передаётся соответствующий системный промпт."""
        mock_chat.return_value = _resp(TREND_JSON)
        run_generator(SAMPLE_DATA, INSTRUCTION_TREND)
        _, kwargs = mock_chat.call_args
        messages = kwargs.get("messages", [])
        sys_msg = next(m for m in messages if m["role"] == "system")
        assert "тренд" in sys_msg["content"].lower()


# ---------------------------------------------------------------------------
# Тесты обработки ошибок
# ---------------------------------------------------------------------------

class TestRunGeneratorErrors:
    @patch("agents.generator.ollama.chat")
    def test_invalid_json_raises_generator_error(self, mock_chat):
        mock_chat.return_value = _resp("не JSON")
        with pytest.raises(GeneratorValidationError):
            run_generator(SAMPLE_DATA, INSTRUCTION_METRIC)

    @patch("agents.generator.ollama.chat")
    def test_wrong_schema_raises_generator_error(self, mock_chat):
        bad_json = json.dumps({"unexpected_key": 123})
        mock_chat.return_value = _resp(bad_json)
        with pytest.raises(GeneratorValidationError):
            run_generator(SAMPLE_DATA, INSTRUCTION_METRIC)

    @patch("agents.generator.ollama.chat")
    def test_error_message_contains_block_type(self, mock_chat):
        mock_chat.return_value = _resp("BAD")
        with pytest.raises(GeneratorValidationError, match="metric_card"):
            run_generator(SAMPLE_DATA, INSTRUCTION_METRIC)

    @patch("agents.generator.ollama.chat")
    def test_error_message_contains_raw_response(self, mock_chat):
        raw = "BROKEN_OUTPUT_XYZ"
        mock_chat.return_value = _resp(raw)
        with pytest.raises(GeneratorValidationError, match=raw):
            run_generator(SAMPLE_DATA, INSTRUCTION_METRIC)

    def test_unknown_block_type_raises_key_error(self):
        bad_instruction = BlockInstruction(
            block_type="metric_card", generation_task="task"
        )
        bad_instruction.__dict__["block_type"] = "nonexistent_type"
        with pytest.raises(KeyError):
            run_generator(SAMPLE_DATA, bad_instruction)
