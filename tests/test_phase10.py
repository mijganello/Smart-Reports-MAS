"""Тесты Фазы 10 — финализация и устойчивость.

Покрывает три аспекта:
1. Маршрутизация Архитектора: «Покажи проблемы» → anomaly_table,
   «Дай общую сводку» → metric_card / kpi_grid.
2. Устойчивость при «сломанных» данных: JSON с пустыми строками вместо чисел.
3. Интеграция фикстур: убедиться, что все три доменных JSON-файла загружаются
   и содержат ожидаемые ключи.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from agents.architect import ArchitectValidationError, _SYSTEM_PROMPT, run_architect
from agents.verifier import run_verifier
from data_loader import extract_all_numbers, load_json
from pipeline import ErrorBlockStructure, run_pipeline
from schemas import (
    AnomalyBlockStructure,
    MetricCardStructure,
)

# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

_FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _make_ollama_response(content: str) -> dict:
    return {"message": {"content": content}}


def _plan_json(block_types: list[str], title: str = "Тест") -> str:
    blocks = [
        {"block_type": bt, "generation_task": f"Задача {i}"}
        for i, bt in enumerate(block_types)
    ]
    return json.dumps({"report_title": title, "blocks": blocks}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 1. Маршрутизация Архитектора — содержимое системного промпта
# ---------------------------------------------------------------------------

class TestArchitectRoutingPrompt:
    """Статические проверки системного промпта Архитектора."""

    def test_anomaly_routing_rule_present(self):
        """Промпт должен явно указывать «Покажи проблемы» → anomaly_table."""
        assert "anomaly_table" in _SYSTEM_PROMPT
        assert "Покажи проблемы" in _SYSTEM_PROMPT

    def test_summary_routing_rule_present(self):
        """Промпт должен явно указывать «Дай сводку» → metric_card или kpi_grid."""
        assert "Дай сводку" in _SYSTEM_PROMPT
        assert "metric_card" in _SYSTEM_PROMPT

    def test_trend_routing_rule_present(self):
        assert "trend_analysis" in _SYSTEM_PROMPT
        assert "Тренд" in _SYSTEM_PROMPT

    def test_anomaly_flags_rule_present(self):
        """Промпт обязывает использовать поле anomaly_flags в anomaly_table."""
        assert "anomaly_flags" in _SYSTEM_PROMPT

    def test_block_count_rule_present(self):
        """Промпт ограничивает число блоков от 2 до 6."""
        assert "2 до 6" in _SYSTEM_PROMPT

    def test_russian_language_rule_present(self):
        assert "РУССКОМ" in _SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 2. Маршрутизация Архитектора — поведение функции run_architect
# ---------------------------------------------------------------------------

_SAMPLE_DATA = {
    "summary": {"revenue": 1_000_000.0, "orders": 5000},
    "anomaly_flags": ["SKU-001", "REP-03"],
}


class TestArchitectBlockTypeRouting:
    """Проверяем, что Архитектор принимает правильные планы и отвергает неверные."""

    @patch("agents.architect.ollama.chat")
    def test_problems_prompt_accepts_anomaly_heavy_plan(self, mock_chat):
        """При «Покажи проблемы» план с преобладанием anomaly_table валиден."""
        mock_chat.return_value = _make_ollama_response(
            _plan_json(["anomaly_table", "anomaly_table", "metric_card"])
        )
        plan = run_architect(_SAMPLE_DATA, "Покажи проблемы и аномалии")
        anomaly_count = sum(1 for b in plan.blocks if b.block_type == "anomaly_table")
        assert anomaly_count >= 1

    @patch("agents.architect.ollama.chat")
    def test_summary_prompt_accepts_metric_heavy_plan(self, mock_chat):
        """При «Дай общую сводку» план с преобладанием metric_card валиден."""
        mock_chat.return_value = _make_ollama_response(
            _plan_json(["metric_card", "metric_card", "trend_analysis"])
        )
        plan = run_architect(_SAMPLE_DATA, "Дай общую сводку")
        metric_count = sum(
            1 for b in plan.blocks
            if b.block_type in ("metric_card", "kpi_grid")
        )
        assert metric_count >= 1

    @patch("agents.architect.ollama.chat")
    def test_problems_prompt_majority_anomaly_blocks(self, mock_chat):
        """Проверяем, что план с большинством anomaly_table принимается нормально."""
        mock_chat.return_value = _make_ollama_response(
            _plan_json(["anomaly_table", "anomaly_table", "anomaly_table", "metric_card"])
        )
        plan = run_architect(_SAMPLE_DATA, "Покажи проблемы")
        anomaly_count = sum(1 for b in plan.blocks if b.block_type == "anomaly_table")
        total = len(plan.blocks)
        assert anomaly_count / total > 0.5

    @patch("agents.architect.ollama.chat")
    def test_summary_prompt_majority_metric_blocks(self, mock_chat):
        """Проверяем, что план с большинством metric_card принимается нормально."""
        mock_chat.return_value = _make_ollama_response(
            _plan_json(["metric_card", "kpi_grid", "metric_card", "trend_analysis"])
        )
        plan = run_architect(_SAMPLE_DATA, "Дай общую сводку по всем показателям")
        metric_count = sum(
            1 for b in plan.blocks
            if b.block_type in ("metric_card", "kpi_grid")
        )
        total = len(plan.blocks)
        assert metric_count / total > 0.5

    @patch("agents.architect.ollama.chat")
    def test_user_prompt_problems_in_message(self, mock_chat):
        """Запрос «Покажи проблемы» передаётся модели в тексте сообщения."""
        mock_chat.return_value = _make_ollama_response(
            _plan_json(["anomaly_table"])
        )
        run_architect(_SAMPLE_DATA, "Покажи проблемы")
        _, kwargs = mock_chat.call_args
        user_content = next(
            m["content"] for m in kwargs["messages"] if m["role"] == "user"
        )
        assert "Покажи проблемы" in user_content

    @patch("agents.architect.ollama.chat")
    def test_user_prompt_summary_in_message(self, mock_chat):
        """Запрос «Дай общую сводку» передаётся модели в тексте сообщения."""
        mock_chat.return_value = _make_ollama_response(
            _plan_json(["metric_card"])
        )
        run_architect(_SAMPLE_DATA, "Дай общую сводку")
        _, kwargs = mock_chat.call_args
        user_content = next(
            m["content"] for m in kwargs["messages"] if m["role"] == "user"
        )
        assert "Дай общую сводку" in user_content


# ---------------------------------------------------------------------------
# 3. Устойчивость к «сломанным» данным — пустые строки вместо чисел
# ---------------------------------------------------------------------------

_BROKEN_DATA = {
    "revenue":    "",
    "orders":     "",
    "error_rate": "",
    "nested": {
        "value": "",
        "items": ["", "", ""],
    },
}


class TestRobustnessEmptyStrings:
    def test_extract_all_numbers_returns_empty_for_string_values(self):
        """extract_all_numbers должна игнорировать строковые значения."""
        result = extract_all_numbers(_BROKEN_DATA)
        assert isinstance(result, set)
        assert result == set()

    def test_extract_all_numbers_skips_empty_list_strings(self):
        data = {"items": ["", "", "x", "y"]}
        result = extract_all_numbers(data)
        assert result == set()

    def test_verifier_rejects_block_when_source_is_empty(self):
        """Верификатор отклоняет блок с числом, если source_numbers пуст."""
        block = MetricCardStructure(
            metric_name="Выручка",
            value=99999.0,
            is_positive_trend=True,
            ai_interpretation="Выручка составила 99999.0 рублей.",
        )
        source_numbers: set[float] = set()   # пусто — как при broken data
        result = run_verifier(block, source_numbers)
        assert result.valid is False
        assert result.error_message is not None

    def test_verifier_rejects_anomaly_block_when_source_is_empty(self):
        """Верификатор отклоняет AnomalyBlock с числом в justification при пустом источнике."""
        block = AnomalyBlockStructure(
            title="Аномалии SKU",
            anomaly_keys=["SKU-001"],
            justification="Отклонение превысило 42.5% от нормы.",
        )
        source_numbers: set[float] = set()
        result = run_verifier(block, source_numbers)
        assert result.valid is False

    def test_pipeline_with_broken_data_does_not_raise(self):
        """run_pipeline не должен падать при данных с пустыми строками.

        Ожидается возврат ErrorBlockStructure (все попытки провалились),
        а не необработанное исключение.
        """
        architect_plan = json.dumps({
            "report_title": "Тест устойчивости",
            "blocks": [
                {
                    "block_type": "metric_card",
                    "generation_task": "Покажи выручку из поля revenue",
                }
            ],
        })
        # Генератор возвращает блок с числом, которого нет в источнике (источник пуст)
        generator_block = MetricCardStructure(
            metric_name="Выручка",
            value=123.0,
            is_positive_trend=True,
            ai_interpretation="Значение 123.0.",
        )
        with (
            patch("pipeline.run_architect") as mock_arch,
            patch("pipeline.run_generator", return_value=generator_block),
        ):
            from schemas import BlockInstruction, ReportPlan
            mock_arch.return_value = ReportPlan(
                report_title="Тест",
                blocks=[
                    BlockInstruction(
                        block_type="metric_card",
                        generation_task="Покажи revenue",
                    )
                ],
            )
            _title, blocks = run_pipeline(_BROKEN_DATA, "Дай сводку")

        # Блок должен быть отклонён верификатором (число 123.0 не в источнике)
        assert len(blocks) == 1
        assert isinstance(blocks[0], ErrorBlockStructure)

    def test_mixed_data_some_valid_numbers(self):
        """extract_all_numbers корректно обрабатывает смешанные данные."""
        data = {
            "revenue": 500.0,   # корректное число
            "label": "",        # пустая строка
            "count": 10,        # целое число
            "flag": None,       # None
        }
        result = extract_all_numbers(data)
        assert 500.0 in result
        assert 10.0 in result
        assert len(result) == 2

    def test_none_values_handled_gracefully(self):
        """extract_all_numbers не падает на None-значениях."""
        data = {"a": None, "b": None, "c": 42.0}
        result = extract_all_numbers(data)
        assert 42.0 in result

    def test_nested_broken_data_handled(self):
        """Глубоко вложенные пустые строки не вызывают исключения."""
        data = {
            "level1": {
                "level2": {
                    "level3": {"value": ""},
                }
            }
        }
        result = extract_all_numbers(data)  # не должен упасть
        assert result == set()


# ---------------------------------------------------------------------------
# 4. Интеграция фикстур: все три доменных файла загружаются
# ---------------------------------------------------------------------------

class TestFixturesLoadable:
    @pytest.mark.parametrize("filename", [
        "sales.json",
        "server_logs.json",
        "hr_metrics.json",
    ])
    def test_fixture_loads_as_dict(self, filename):
        path = _FIXTURES_DIR / filename
        assert path.exists(), f"Фикстура не найдена: {path}"
        data = load_json(str(path))
        assert isinstance(data, dict)
        assert len(data) > 0

    @pytest.mark.parametrize("filename", [
        "sales.json",
        "server_logs.json",
        "hr_metrics.json",
    ])
    def test_fixture_contains_numbers(self, filename):
        """В каждой фикстуре есть числовые значения для верификации."""
        data = load_json(str(_FIXTURES_DIR / filename))
        numbers = extract_all_numbers(data)
        assert len(numbers) > 0, f"{filename}: не найдено ни одного числа"

    def test_sales_fixture_has_expected_keys(self):
        data = load_json(str(_FIXTURES_DIR / "sales.json"))
        for key in ("meta", "summary", "products", "anomaly_flags"):
            assert key in data, f"Ключ '{key}' отсутствует в sales.json"

    def test_server_logs_fixture_has_expected_keys(self):
        data = load_json(str(_FIXTURES_DIR / "server_logs.json"))
        for key in ("meta", "overview", "incidents", "anomaly_flags"):
            assert key in data, f"Ключ '{key}' отсутствует в server_logs.json"

    def test_hr_metrics_fixture_has_expected_keys(self):
        data = load_json(str(_FIXTURES_DIR / "hr_metrics.json"))
        for key in ("headcount_summary", "departments", "anomaly_flags"):
            assert key in data, f"Ключ '{key}' отсутствует в hr_metrics.json"

    @pytest.mark.parametrize("filename", [
        "sales.json",
        "server_logs.json",
        "hr_metrics.json",
    ])
    def test_fixture_has_anomaly_flags(self, filename):
        """Все фикстуры содержат anomaly_flags для тестирования anomaly_table."""
        data = load_json(str(_FIXTURES_DIR / filename))
        assert "anomaly_flags" in data, f"{filename}: отсутствует anomaly_flags"
        assert len(data["anomaly_flags"]) > 0

    @pytest.mark.parametrize("filename,prompt,expected_dominant_type", [
        ("sales.json",       "Покажи проблемы",    "anomaly_table"),
        ("server_logs.json", "Покажи проблемы",    "anomaly_table"),
        ("hr_metrics.json",  "Дай общую сводку",   "metric_card"),
    ])
    def test_architect_accepts_routing_plan_for_fixture(
        self, filename, prompt, expected_dominant_type
    ):
        """Архитектор принимает план с доминирующим типом для каждой фикстуры."""
        data = load_json(str(_FIXTURES_DIR / filename))
        plan_json = _plan_json(
            [expected_dominant_type, expected_dominant_type, "trend_analysis"]
        )
        with patch("agents.architect.ollama.chat") as mock_chat:
            mock_chat.return_value = _make_ollama_response(plan_json)
            plan = run_architect(data, prompt)

        dominant_count = sum(
            1 for b in plan.blocks if b.block_type == expected_dominant_type
        )
        assert dominant_count >= 1
