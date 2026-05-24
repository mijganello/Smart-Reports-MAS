"""
Тесты для agents/verifier.py.
"""
from __future__ import annotations

import pytest

from agents.verifier import extract_numbers_from_text, run_verifier
from schemas import (
    AnomalyBlockStructure,
    MetricCardStructure,
    TrendBlockStructure,
    VerificationResult,
)

# ---------------------------------------------------------------------------
# Вспомогательные данные
# ---------------------------------------------------------------------------

SOURCE_NUMBERS: set[float] = {
    4872300.5, 1523.0, 0.034, 4.7, 1420000.0, 1530500.75, 1921799.75,
    210.0, 485.0, 330.0,
}

VALID_METRIC = MetricCardStructure(
    metric_name="Общая выручка",
    value=4872300.5,
    is_positive_trend=True,
    ai_interpretation="Выручка составила 4872300.5 рублей за квартал.",
)

VALID_TREND = TrendBlockStructure(
    title="Динамика выручки",
    metric_key="monthly_revenue",
    triggers=["Рост спроса", "Новый продукт", "Снижение цен конкурентов"],
)

VALID_ANOMALY = AnomalyBlockStructure(
    title="Аномальные SKU",
    anomaly_keys=["SKU-004"],
    justification="Рейтинг ниже порогового значения 4.0",  # 4.0 ≈ 4.0, но 4.0 нет в SOURCE; проверяем отдельно
)


# ---------------------------------------------------------------------------
# extract_numbers_from_text
# ---------------------------------------------------------------------------

class TestExtractNumbersFromText:
    def test_simple_integers(self):
        result = extract_numbers_from_text("значение 42 и ещё 7")
        assert 42.0 in result
        assert 7.0 in result

    def test_floats(self):
        result = extract_numbers_from_text("выручка 4872300.5 рублей")
        assert 4872300.5 in result

    def test_negative_number(self):
        result = extract_numbers_from_text("delta -0.1")
        assert -0.1 in result

    def test_positive_sign(self):
        result = extract_numbers_from_text("+15.3%")
        assert 15.3 in result

    def test_no_numbers(self):
        result = extract_numbers_from_text("нет чисел здесь")
        assert result == set()

    def test_empty_string(self):
        assert extract_numbers_from_text("") == set()

    def test_all_values_are_float(self):
        result = extract_numbers_from_text("10 20.5 300")
        assert all(isinstance(v, float) for v in result)


# ---------------------------------------------------------------------------
# run_verifier — успешный сценарий (числа есть в источнике)
# ---------------------------------------------------------------------------

class TestRunVerifierValid:
    def test_metric_card_valid(self):
        result = run_verifier(VALID_METRIC, SOURCE_NUMBERS)
        assert isinstance(result, VerificationResult)
        assert result.valid is True
        assert result.error_message is None

    def test_trend_block_valid(self):
        # TrendBlockStructure не имеет числовых полей — всегда валиден
        result = run_verifier(VALID_TREND, SOURCE_NUMBERS)
        assert result.valid is True

    def test_empty_source_no_numbers_in_block(self):
        block = TrendBlockStructure(
            title="Без чисел",
            metric_key="some_key",
            triggers=["a", "b", "c"],
        )
        result = run_verifier(block, set())
        assert result.valid is True

    def test_value_within_tolerance(self):
        # Значение в блоке 4872300.499 — отличается от эталона на < 0.01
        block = MetricCardStructure(
            metric_name="X",
            value=4872300.499,
            is_positive_trend=True,
            ai_interpretation="Без чисел",
        )
        result = run_verifier(block, {4872300.5})
        assert result.valid is True


# ---------------------------------------------------------------------------
# run_verifier — галлюцинации (числа НЕ в источнике)
# ---------------------------------------------------------------------------

class TestRunVerifierHallucination:
    def test_fabricated_value_in_numeric_field(self):
        block = MetricCardStructure(
            metric_name="Выручка",
            value=9999999.0,        # нет в SOURCE_NUMBERS
            is_positive_trend=True,
            ai_interpretation="Без цифр",
        )
        result = run_verifier(block, SOURCE_NUMBERS)
        assert result.valid is False
        assert "9999999.0" in result.error_message

    def test_fabricated_number_in_text_field(self):
        block = MetricCardStructure(
            metric_name="Выручка",
            value=4872300.5,        # ОК
            is_positive_trend=True,
            ai_interpretation="Выручка составила 1234567 рублей",  # 1234567 нет в источнике
        )
        result = run_verifier(block, SOURCE_NUMBERS)
        assert result.valid is False
        assert "1234567" in result.error_message

    def test_fabricated_number_in_justification(self):
        block = AnomalyBlockStructure(
            title="Аномалия",
            anomaly_keys=["id-1"],
            justification="Значение превышает порог в 88888 раз",  # 88888 нет в источнике
        )
        result = run_verifier(block, SOURCE_NUMBERS)
        assert result.valid is False
        assert "88888" in result.error_message

    def test_error_message_contains_hallucination_label(self):
        block = MetricCardStructure(
            metric_name="X",
            value=777.0,
            is_positive_trend=False,
            ai_interpretation="ok",
        )
        result = run_verifier(block, {1.0, 2.0})
        assert result.valid is False
        assert "галлюцинация" in result.error_message.lower()

    def test_returns_verification_result_type(self):
        block = MetricCardStructure(
            metric_name="X",
            value=0.0,
            is_positive_trend=False,
            ai_interpretation="ok",
        )
        result = run_verifier(block, {0.0})
        assert isinstance(result, VerificationResult)


# ---------------------------------------------------------------------------
# Граничные случаи
# ---------------------------------------------------------------------------

class TestRunVerifierEdgeCases:
    def test_zero_value_in_source(self):
        block = MetricCardStructure(
            metric_name="X",
            value=0.0,
            is_positive_trend=False,
            ai_interpretation="ноль",
        )
        result = run_verifier(block, {0.0, 1.0})
        assert result.valid is True

    def test_bool_fields_not_treated_as_numbers(self):
        # is_positive_trend=True не должен проверяться как число 1.0
        block = MetricCardStructure(
            metric_name="X",
            value=1523.0,
            is_positive_trend=True,
            ai_interpretation="ok",
        )
        # source содержит только 1523.0; если True интерпретируется как 1.0 — тест упадёт
        result = run_verifier(block, {1523.0})
        assert result.valid is True


class TestRunVerifierPercentage:
    def test_percentage_form_of_fraction_accepted(self):
        """4.2 в тексте соответствует 0.042 в источнике (процентное представление)."""
        block = AnomalyBlockStructure(
            title="Аномалия",
            anomaly_keys=["Support"],
            justification="Уровень текучести составляет 4.2, превышая норму.",
        )
        result = run_verifier(block, {0.042, 847.0})
        assert result.valid is True

    def test_percentage_form_threshold_accepted(self):
        """4.0 в тексте соответствует 0.04 в источнике (порог из строки JSON)."""
        block = AnomalyBlockStructure(
            title="Аномалия",
            anomaly_keys=["Support"],
            justification="Превышен порог в 4.0.",
        )
        result = run_verifier(block, {0.04, 847.0})
        assert result.valid is True

    def test_completely_fabricated_large_number_rejected(self):
        """88888 не является процентным представлением ничего из источника."""
        block = AnomalyBlockStructure(
            title="Аномалия",
            anomaly_keys=["id-1"],
            justification="Значение равно 88888.",
        )
        result = run_verifier(block, {0.042, 847.0})
        assert result.valid is False
