"""
Тесты для pipeline.py.
Все агенты мокируются — тестируется только логика оркестрации.
"""
from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import pytest

from pipeline import ErrorBlockStructure, run_pipeline
from schemas import (
    BlockInstruction,
    MetricCardStructure,
    ReportPlan,
    TrendBlockStructure,
    VerificationResult,
)

# ---------------------------------------------------------------------------
# Вспомогательные данные
# ---------------------------------------------------------------------------

RAW_DATA = {
    "summary": {"total_revenue": 4872300.5, "total_orders": 1523},
}

METRIC_BLOCK = MetricCardStructure(
    metric_name="Выручка",
    value=4872300.5,
    is_positive_trend=True,
    ai_interpretation="Выручка за квартал.",
)

TREND_BLOCK = TrendBlockStructure(
    title="Динамика",
    metric_key="monthly_revenue",
    triggers=["Рост спроса", "Новый продукт", "Сезон"],
)

PLAN_ONE_BLOCK = ReportPlan(
    report_title="Сводка Q1",
    blocks=[
        BlockInstruction(block_type="metric_card", generation_task="Рассчитай выручку"),
    ],
)

PLAN_TWO_BLOCKS = ReportPlan(
    report_title="Полный отчёт",
    blocks=[
        BlockInstruction(block_type="metric_card",    generation_task="Рассчитай выручку"),
        BlockInstruction(block_type="trend_analysis", generation_task="Покажи тренд"),
    ],
)

VALID_VERIFICATION   = VerificationResult(valid=True,  error_message=None)
INVALID_VERIFICATION = VerificationResult(valid=False, error_message="Галлюцинация: число 999")


# ---------------------------------------------------------------------------
# Успешный сценарий
# ---------------------------------------------------------------------------

class TestRunPipelineSuccess:
    @patch("pipeline.run_verifier",  return_value=VALID_VERIFICATION)
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_returns_tuple(self, mock_arch, mock_gen, mock_ver):
        result = run_pipeline(RAW_DATA, "Дай сводку")
        assert isinstance(result, tuple)
        assert len(result) == 2

    @patch("pipeline.run_verifier",  return_value=VALID_VERIFICATION)
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_returns_report_title(self, mock_arch, mock_gen, mock_ver):
        title, _ = run_pipeline(RAW_DATA, "Дай сводку")
        assert title == "Сводка Q1"

    @patch("pipeline.run_verifier",  return_value=VALID_VERIFICATION)
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_returns_blocks_list(self, mock_arch, mock_gen, mock_ver):
        _, blocks = run_pipeline(RAW_DATA, "Дай сводку")
        assert isinstance(blocks, list)
        assert len(blocks) == 1
        assert blocks[0] is METRIC_BLOCK

    @patch("pipeline.run_verifier",  return_value=VALID_VERIFICATION)
    @patch("pipeline.run_generator", side_effect=[METRIC_BLOCK, TREND_BLOCK])
    @patch("pipeline.run_architect", return_value=PLAN_TWO_BLOCKS)
    def test_two_blocks_returned(self, mock_arch, mock_gen, mock_ver):
        _, blocks = run_pipeline(RAW_DATA, "Полная аналитика")
        assert len(blocks) == 2
        assert isinstance(blocks[0], MetricCardStructure)
        assert isinstance(blocks[1], TrendBlockStructure)

    @patch("pipeline.run_verifier",  return_value=VALID_VERIFICATION)
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_architect_called_once(self, mock_arch, mock_gen, mock_ver):
        run_pipeline(RAW_DATA, "Дай сводку")
        mock_arch.assert_called_once_with(RAW_DATA, "Дай сводку")

    @patch("pipeline.run_verifier",  return_value=VALID_VERIFICATION)
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_generator_called_once_on_first_success(self, mock_arch, mock_gen, mock_ver):
        run_pipeline(RAW_DATA, "Дай сводку")
        assert mock_gen.call_count == 1

    @patch("pipeline.run_verifier",  return_value=VALID_VERIFICATION)
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_verifier_receives_source_numbers(self, mock_arch, mock_gen, mock_ver):
        run_pipeline(RAW_DATA, "Дай сводку")
        _, kwargs = mock_ver.call_args
        # второй позиционный аргумент — source_numbers
        args = mock_ver.call_args.args
        assert isinstance(args[1], set)
        assert all(isinstance(n, float) for n in args[1])


# ---------------------------------------------------------------------------
# Повторные попытки при ошибке верификации
# ---------------------------------------------------------------------------

class TestRunPipelineRetries:
    @patch("pipeline.run_verifier",
           side_effect=[INVALID_VERIFICATION, INVALID_VERIFICATION, VALID_VERIFICATION])
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_retries_until_valid(self, mock_arch, mock_gen, mock_ver):
        _, blocks = run_pipeline(RAW_DATA, "Дай сводку")
        assert mock_gen.call_count == 3
        assert len(blocks) == 1
        assert isinstance(blocks[0], MetricCardStructure)

    @patch("pipeline.run_verifier",  return_value=INVALID_VERIFICATION)
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_error_block_after_all_retries_fail(self, mock_arch, mock_gen, mock_ver):
        _, blocks = run_pipeline(RAW_DATA, "Дай сводку")
        assert len(blocks) == 1
        assert isinstance(blocks[0], ErrorBlockStructure)

    @patch("pipeline.run_verifier",  return_value=INVALID_VERIFICATION)
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_generator_called_max_3_times(self, mock_arch, mock_gen, mock_ver):
        run_pipeline(RAW_DATA, "Дай сводку")
        assert mock_gen.call_count == 3

    @patch("pipeline.run_verifier",  return_value=INVALID_VERIFICATION)
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_error_block_contains_last_error_message(self, mock_arch, mock_gen, mock_ver):
        _, blocks = run_pipeline(RAW_DATA, "Дай сводку")
        error_block = blocks[0]
        assert isinstance(error_block, ErrorBlockStructure)
        assert "Галлюцинация" in error_block.error_message

    @patch("pipeline.run_verifier",  return_value=INVALID_VERIFICATION)
    @patch("pipeline.run_generator", return_value=METRIC_BLOCK)
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_error_block_contains_block_type(self, mock_arch, mock_gen, mock_ver):
        _, blocks = run_pipeline(RAW_DATA, "Дай сводку")
        assert "metric_card" in blocks[0].error_message


# ---------------------------------------------------------------------------
# Ошибка в генераторе (исключение)
# ---------------------------------------------------------------------------

class TestRunPipelineGeneratorException:
    @patch("pipeline.run_verifier",  return_value=VALID_VERIFICATION)
    @patch("pipeline.run_generator",
           side_effect=[Exception("сбой модели"), Exception("сбой модели"), METRIC_BLOCK])
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_recovers_after_generator_exception(self, mock_arch, mock_gen, mock_ver):
        _, blocks = run_pipeline(RAW_DATA, "Дай сводку")
        assert len(blocks) == 1
        assert isinstance(blocks[0], MetricCardStructure)
        assert mock_gen.call_count == 3

    @patch("pipeline.run_verifier",  return_value=VALID_VERIFICATION)
    @patch("pipeline.run_generator", side_effect=Exception("сбой модели"))
    @patch("pipeline.run_architect", return_value=PLAN_ONE_BLOCK)
    def test_error_block_on_persistent_generator_exception(self, mock_arch, mock_gen, mock_ver):
        _, blocks = run_pipeline(RAW_DATA, "Дай сводку")
        assert isinstance(blocks[0], ErrorBlockStructure)


# ---------------------------------------------------------------------------
# ErrorBlockStructure
# ---------------------------------------------------------------------------

class TestErrorBlockStructure:
    def test_default_block_type(self):
        block = ErrorBlockStructure(error_message="тест")
        assert block.block_type == "error"

    def test_custom_error_message(self):
        msg = "Верификация провалена: число 9999 не найдено"
        block = ErrorBlockStructure(error_message=msg)
        assert block.error_message == msg
