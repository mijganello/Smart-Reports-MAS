"""Тесты для модуля benchmark.py (Фаза 9).

Все тесты статичные — без реального вызова Ollama.
Используют unittest.mock для подмены run_naive_method и run_pipeline.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import benchmark as bm
from benchmark import (
    BenchmarkReport,
    RunResult,
    _count_hallucinations,
    _extract_numbers_from_text,
    _pipeline_blocks_to_text,
    _save_results,
    run_benchmark,
    run_naive_method,
)
from pipeline import ErrorBlockStructure
from schemas import MetricCardStructure


# ===========================================================================
# 1. _extract_numbers_from_text
# ===========================================================================

class TestExtractNumbersFromText:
    def test_integers(self):
        assert _extract_numbers_from_text("Выручка 1523 рублей") == {1523.0}

    def test_floats(self):
        assert _extract_numbers_from_text("Значение 3.14 и 2.71") == {3.14, 2.71}

    def test_mixed(self):
        result = _extract_numbers_from_text("Рост на 12.5% при объёме 1000")
        assert 12.5 in result
        assert 1000.0 in result

    def test_empty_string(self):
        assert _extract_numbers_from_text("") == set()

    def test_no_numbers(self):
        assert _extract_numbers_from_text("Текст без чисел") == set()

    def test_negative_number(self):
        result = _extract_numbers_from_text("Убыток -500.5 тыс.")
        assert -500.5 in result

    def test_all_values_float(self):
        result = _extract_numbers_from_text("42 и 7")
        assert all(isinstance(v, float) for v in result)


# ===========================================================================
# 2. _count_hallucinations
# ===========================================================================

class TestCountHallucinations:
    def test_no_hallucinations(self):
        source = {100.0, 200.0, 300.0}
        result = _count_hallucinations("Значение 100 и 200", source)
        assert result == []

    def test_hallucination_detected(self):
        source = {100.0, 200.0}
        result = _count_hallucinations("Значение 999", source)
        assert 999.0 in result

    def test_within_tolerance(self):
        """Число, отличающееся в пределах допуска 0.01, не считается галлюцинацией."""
        source = {100.005}
        result = _count_hallucinations("Значение 100.01", source)
        assert result == []

    def test_beyond_tolerance(self):
        source = {100.0}
        result = _count_hallucinations("Значение 100.02", source)
        assert 100.02 in result

    def test_empty_text(self):
        assert _count_hallucinations("", {1.0, 2.0}) == []

    def test_empty_source_any_number_is_hallucination(self):
        result = _count_hallucinations("Значение 42", set())
        assert 42.0 in result

    def test_multiple_hallucinations(self):
        source = {10.0}
        result = _count_hallucinations("Значение 20 и 30", source)
        assert len(result) == 2

    def test_returns_list(self):
        result = _count_hallucinations("Значение 999", {1.0})
        assert isinstance(result, list)


# ===========================================================================
# 3. _pipeline_blocks_to_text
# ===========================================================================

class TestPipelineBlocksToText:
    def test_metric_card_serialized(self):
        block = MetricCardStructure(
            metric_name="Тест",
            value=42.0,
            is_positive_trend=True,
            ai_interpretation="Хорошо.",
        )
        text = _pipeline_blocks_to_text([block])
        assert "42" in text
        assert "Тест" in text

    def test_error_block_serialized(self):
        block = ErrorBlockStructure(error_message="Ошибка верификации")
        text = _pipeline_blocks_to_text([block])
        assert "Ошибка" in text

    def test_empty_list(self):
        assert _pipeline_blocks_to_text([]) == ""

    def test_multiple_blocks(self):
        b1 = MetricCardStructure(
            metric_name="A", value=1.0, is_positive_trend=True, ai_interpretation="ok."
        )
        b2 = MetricCardStructure(
            metric_name="B", value=2.0, is_positive_trend=False, ai_interpretation="нет."
        )
        text = _pipeline_blocks_to_text([b1, b2])
        assert "1.0" in text
        assert "2.0" in text


# ===========================================================================
# 4. run_naive_method (с моком Ollama)
# ===========================================================================

class TestRunNaiveMethod:
    def test_returns_string(self):
        mock_response = {"message": {"content": "Аналитический отчёт готов."}}
        with patch("benchmark.ollama.chat", return_value=mock_response):
            result = run_naive_method({"revenue": 1000}, "дай сводку")
        assert isinstance(result, str)
        assert "Аналитический отчёт готов." == result

    def test_passes_user_prompt_to_ollama(self):
        mock_response = {"message": {"content": "ответ"}}
        with patch("benchmark.ollama.chat", return_value=mock_response) as mock_chat:
            run_naive_method({"x": 1}, "мой запрос")
        call_args = mock_chat.call_args
        messages = call_args[1]["messages"] if call_args[1] else call_args[0][1]
        user_msg = next(m["content"] for m in messages if m["role"] == "user")
        assert "мой запрос" in user_msg

    def test_passes_data_to_ollama(self):
        mock_response = {"message": {"content": "ответ"}}
        with patch("benchmark.ollama.chat", return_value=mock_response) as mock_chat:
            run_naive_method({"revenue": 99999}, "запрос")
        call_args = mock_chat.call_args
        messages = call_args[1]["messages"] if call_args[1] else call_args[0][1]
        user_msg = next(m["content"] for m in messages if m["role"] == "user")
        assert "99999" in user_msg

    def test_uses_llama3_model(self):
        mock_response = {"message": {"content": "ответ"}}
        with patch("benchmark.ollama.chat", return_value=mock_response) as mock_chat:
            run_naive_method({}, "запрос")
        assert mock_chat.call_args[1]["model"] == "llama3:8b"

    def test_system_prompt_in_russian(self):
        mock_response = {"message": {"content": "ответ"}}
        with patch("benchmark.ollama.chat", return_value=mock_response) as mock_chat:
            run_naive_method({}, "запрос")
        messages = mock_chat.call_args[1]["messages"]
        sys_msg = next(m["content"] for m in messages if m["role"] == "system")
        assert any(char in sys_msg for char in "аеиоуыэюя")  # есть кириллица


# ===========================================================================
# 5. RunResult и BenchmarkReport (dataclass)
# ===========================================================================

class TestRunResult:
    def test_fields_accessible(self):
        r = RunResult(
            method="naive",
            run_index=0,
            elapsed_sec=1.5,
            hallucinated_numbers=[],
            hallucination_count=0,
            structure_failures=0,
            output_text_length=100,
            raw_output_preview="текст",
        )
        assert r.method == "naive"
        assert r.elapsed_sec == 1.5

    def test_asdict_serializable(self):
        from dataclasses import asdict
        r = RunResult(
            method="pipeline",
            run_index=1,
            elapsed_sec=2.0,
            hallucinated_numbers=[5.0],
            hallucination_count=1,
            structure_failures=0,
            output_text_length=50,
            raw_output_preview="x",
        )
        d = asdict(r)
        assert d["hallucinated_numbers"] == [5.0]


class TestBenchmarkReport:
    def test_default_empty_runs(self):
        r = BenchmarkReport(
            raw_data_keys=["a", "b"],
            user_prompt="тест",
            n_runs=3,
            source_numbers_count=10,
        )
        assert r.naive_runs == []
        assert r.pipeline_runs == []
        assert r.naive_avg_time_sec == 0.0


# ===========================================================================
# 6. _save_results
# ===========================================================================

class TestSaveResults:
    def test_creates_json_file(self, tmp_path):
        report = BenchmarkReport(
            raw_data_keys=["k"],
            user_prompt="тест",
            n_runs=1,
            source_numbers_count=5,
        )
        out = tmp_path / "results.json"
        _save_results(report, out)
        assert out.exists()
        data = json.loads(out.read_text())
        assert isinstance(data, list)
        assert len(data) == 1

    def test_appends_to_existing_file(self, tmp_path):
        out = tmp_path / "results.json"
        out.write_text("[]", encoding="utf-8")

        report = BenchmarkReport(
            raw_data_keys=["k"],
            user_prompt="тест",
            n_runs=1,
            source_numbers_count=5,
        )
        _save_results(report, out)
        _save_results(report, out)
        data = json.loads(out.read_text())
        assert len(data) == 2

    def test_handles_corrupted_existing_file(self, tmp_path):
        out = tmp_path / "results.json"
        out.write_text("NOT JSON", encoding="utf-8")
        report = BenchmarkReport(
            raw_data_keys=[],
            user_prompt="тест",
            n_runs=1,
            source_numbers_count=0,
        )
        _save_results(report, out)   # не должен упасть
        data = json.loads(out.read_text())
        assert isinstance(data, list)

    def test_json_has_prompt(self, tmp_path):
        out = tmp_path / "results.json"
        report = BenchmarkReport(
            raw_data_keys=[],
            user_prompt="мой запрос",
            n_runs=1,
            source_numbers_count=0,
        )
        _save_results(report, out)
        data = json.loads(out.read_text())
        assert data[0]["user_prompt"] == "мой запрос"


# ===========================================================================
# 7. run_benchmark (интеграционный — всё замоканное)
# ===========================================================================

_DUMMY_DATA = {"revenue": 312000.0, "orders": 18742, "error_rate": 0.02}
_DUMMY_PROMPT = "дай общую сводку"


def _make_mock_block() -> MetricCardStructure:
    return MetricCardStructure(
        metric_name="Выручка",
        value=312000.0,
        is_positive_trend=True,
        ai_interpretation="Выручка составила 312000.0 рублей.",
    )


class TestRunBenchmark:
    def _mock_naive(self, *a, **kw):
        return "Выручка 312000.0 рублей. Заказов 18742."

    def _mock_pipeline(self, raw_data, user_prompt):
        return ("Тест-отчёт", [_make_mock_block()])

    def test_returns_benchmark_report(self, tmp_path):
        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=self._mock_naive),
            patch("benchmark.run_pipeline", side_effect=self._mock_pipeline),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=2, output_file=out)
        assert isinstance(result, BenchmarkReport)

    def test_n_runs_respected(self, tmp_path):
        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=self._mock_naive),
            patch("benchmark.run_pipeline", side_effect=self._mock_pipeline),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=3, output_file=out)
        assert len(result.naive_runs) == 3
        assert len(result.pipeline_runs) == 3

    def test_saves_results_file(self, tmp_path):
        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=self._mock_naive),
            patch("benchmark.run_pipeline", side_effect=self._mock_pipeline),
        ):
            run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=1, output_file=out)
        assert out.exists()

    def test_avg_time_computed(self, tmp_path):
        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=self._mock_naive),
            patch("benchmark.run_pipeline", side_effect=self._mock_pipeline),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=2, output_file=out)
        assert result.naive_avg_time_sec >= 0
        assert result.pipeline_avg_time_sec >= 0

    def test_hallucination_count_pipeline_low(self, tmp_path):
        """Пайплайн возвращает блок с реальными числами — галлюцинаций нет."""
        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=self._mock_naive),
            patch("benchmark.run_pipeline", side_effect=self._mock_pipeline),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=1, output_file=out)
        assert result.pipeline_avg_hallucinations == 0.0

    def test_error_block_counted_as_failure(self, tmp_path):
        def _pipeline_with_error(raw_data, user_prompt):
            return ("Отчёт", [ErrorBlockStructure(error_message="Ошибка")])

        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=self._mock_naive),
            patch("benchmark.run_pipeline", side_effect=_pipeline_with_error),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=1, output_file=out)
        assert result.pipeline_avg_failures == 1.0

    def test_pipeline_exception_counted_as_failure(self, tmp_path):
        def _pipeline_crash(*a, **kw):
            raise RuntimeError("Сбой")

        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=self._mock_naive),
            patch("benchmark.run_pipeline", side_effect=_pipeline_crash),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=1, output_file=out)
        assert result.pipeline_avg_failures == 1.0

    def test_naive_exception_counted_as_failure(self, tmp_path):
        def _naive_crash(*a, **kw):
            raise RuntimeError("Сбой")

        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=_naive_crash),
            patch("benchmark.run_pipeline", side_effect=self._mock_pipeline),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=1, output_file=out)
        assert result.naive_avg_failures == 1.0

    def test_speedup_ratio_computed(self, tmp_path):
        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=self._mock_naive),
            patch("benchmark.run_pipeline", side_effect=self._mock_pipeline),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=2, output_file=out)
        # speedup_ratio должен быть неотрицательным числом
        assert result.speedup_ratio >= 0

    def test_source_numbers_count_correct(self, tmp_path):
        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=self._mock_naive),
            patch("benchmark.run_pipeline", side_effect=self._mock_pipeline),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=1, output_file=out)
        # _DUMMY_DATA содержит 3 числа
        assert result.source_numbers_count == 3

    def test_raw_data_keys_recorded(self, tmp_path):
        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", side_effect=self._mock_naive),
            patch("benchmark.run_pipeline", side_effect=self._mock_pipeline),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=1, output_file=out)
        assert set(result.raw_data_keys) == {"revenue", "orders", "error_rate"}

    def test_output_preview_truncated(self, tmp_path):
        long_output = "X" * 1000
        out = tmp_path / "r.json"
        with (
            patch("benchmark.run_naive_method", return_value=long_output),
            patch("benchmark.run_pipeline", side_effect=self._mock_pipeline),
        ):
            result = run_benchmark(_DUMMY_DATA, _DUMMY_PROMPT, n_runs=1, output_file=out)
        assert len(result.naive_runs[0].raw_output_preview) <= 400
