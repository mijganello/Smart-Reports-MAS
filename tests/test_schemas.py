import pytest
from pydantic import ValidationError

from schemas import (
    AnomalyBlockStructure,
    BlockInstruction,
    MetricCardStructure,
    ReportPlan,
    TrendBlockStructure,
    VerificationResult,
)


VALID_REPORT_PLAN_DICT = {
    "report_title": "Аналитический отчёт по продажам Q1",
    "blocks": [
        {
            "block_type": "metric_card",
            "generation_task": "Рассчитай общую выручку за квартал",
        },
        {
            "block_type": "trend_analysis",
            "generation_task": "Покажи динамику выручки по месяцам",
        },
        {
            "block_type": "anomaly_table",
            "generation_task": "Найди аномальные значения выручки",
        },
    ],
}


class TestReportPlan:
    def test_valid_report_plan(self):
        plan = ReportPlan.model_validate(VALID_REPORT_PLAN_DICT)
        assert plan.report_title == "Аналитический отчёт по продажам Q1"
        assert len(plan.blocks) == 3

    def test_blocks_are_block_instructions(self):
        plan = ReportPlan.model_validate(VALID_REPORT_PLAN_DICT)
        for block in plan.blocks:
            assert isinstance(block, BlockInstruction)

    def test_block_types_parsed_correctly(self):
        plan = ReportPlan.model_validate(VALID_REPORT_PLAN_DICT)
        assert plan.blocks[0].block_type == "metric_card"
        assert plan.blocks[1].block_type == "trend_analysis"
        assert plan.blocks[2].block_type == "anomaly_table"

    def test_invalid_block_type_raises(self):
        bad_dict = {
            "report_title": "Test",
            "blocks": [{"block_type": "unknown_type", "generation_task": "do something"}],
        }
        with pytest.raises(ValidationError):
            ReportPlan.model_validate(bad_dict)

    def test_missing_report_title_raises(self):
        bad_dict = {"blocks": []}
        with pytest.raises(ValidationError):
            ReportPlan.model_validate(bad_dict)


class TestMetricCardStructure:
    def test_valid(self):
        card = MetricCardStructure.model_validate(
            {
                "metric_name": "Выручка",
                "value": 1_234_567.89,
                "is_positive_trend": True,
                "ai_interpretation": "Выручка выросла на 15% относительно прошлого квартала",
            }
        )
        assert card.value == pytest.approx(1_234_567.89)
        assert card.is_positive_trend is True

    def test_value_coerced_to_float(self):
        card = MetricCardStructure.model_validate(
            {
                "metric_name": "Кол-во заказов",
                "value": 42,
                "is_positive_trend": False,
                "ai_interpretation": "Снижение числа заказов",
            }
        )
        assert isinstance(card.value, float)

    def test_missing_field_raises(self):
        with pytest.raises(ValidationError):
            MetricCardStructure.model_validate({"metric_name": "X", "value": 1.0})


class TestTrendBlockStructure:
    def test_valid(self):
        block = TrendBlockStructure.model_validate(
            {
                "title": "Динамика выручки",
                "metric_key": "revenue",
                "triggers": ["Рост спроса", "Новый продукт", "Сезонный эффект"],
            }
        )
        assert block.metric_key == "revenue"
        assert len(block.triggers) == 3

    def test_too_few_triggers_raises(self):
        with pytest.raises(ValidationError):
            TrendBlockStructure.model_validate(
                {
                    "title": "T",
                    "metric_key": "k",
                    "triggers": ["Только одна причина", "Две причины"],
                }
            )

    def test_too_many_triggers_raises(self):
        with pytest.raises(ValidationError):
            TrendBlockStructure.model_validate(
                {
                    "title": "T",
                    "metric_key": "k",
                    "triggers": ["1", "2", "3", "4", "5", "6"],
                }
            )


class TestAnomalyBlockStructure:
    def test_valid(self):
        block = AnomalyBlockStructure.model_validate(
            {
                "title": "Аномальные сделки",
                "anomaly_keys": ["order_42", "order_99"],
                "justification": "Значения превышают среднее на 3 сигмы",
            }
        )
        assert len(block.anomaly_keys) == 2


class TestVerificationResult:
    def test_valid_true(self):
        result = VerificationResult.model_validate({"valid": True})
        assert result.valid is True
        assert result.error_message is None

    def test_valid_false_with_message(self):
        result = VerificationResult.model_validate(
            {"valid": False, "error_message": "Галлюцинация: число 9999 не найдено в источнике"}
        )
        assert result.valid is False
        assert "9999" in result.error_message
