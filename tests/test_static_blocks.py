"""
Тесты для новых статичных блоков:
  - Схемы: BarChartBlockStructure, PieChartBlockStructure, ScatterPlotBlockStructure,
           HistogramBlockStructure, KpiGridBlockStructure, RankingTableBlockStructure
  - Чистые helper-функции app.py: _build_chart_series, _build_scatter_df,
    _build_histogram_values, _build_kpi_values, _build_ranking_df
  - Регистрация в BLOCK_DISPATCHER
  - Верификатор: поле insight, пропуск полей bins / limit
  - Генератор (с мокированием Ollama)
"""
from __future__ import annotations

import importlib
import json
import sys
import types
import unittest.mock
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from agents.generator import BLOCK_DISPATCHER, GeneratorValidationError, run_generator
from agents.verifier import run_verifier, _CONFIG_NUMERIC_FIELDS, _TEXT_FIELDS_WITH_NUMBERS
from schemas import (
    BarChartBlockStructure,
    BlockInstruction,
    HistogramBlockStructure,
    KpiGridBlockStructure,
    PieChartBlockStructure,
    RankingTableBlockStructure,
    ScatterPlotBlockStructure,
    VerificationResult,
)

# ---------------------------------------------------------------------------
# Тестовые данные (переиспользуются во многих тестах)
# ---------------------------------------------------------------------------

DEPT_DICT = {
    "Sales": 125,
    "Engineering": 340,
    "Support": 78,
    "HR": 42,
}

EMPLOYEES = [
    {"dept": "Sales",       "salary": 60000, "tenure": 2.5, "score": 4.1},
    {"dept": "Engineering", "salary": 95000, "tenure": 5.0, "score": 4.7},
    {"dept": "Support",     "salary": 48000, "tenure": 1.2, "score": 3.8},
    {"dept": "HR",          "salary": 55000, "tenure": 3.1, "score": 4.2},
]

SOURCE_DATA = {
    "headcount": DEPT_DICT,
    "employees": EMPLOYEES,
    "summary": {
        "total": 585,
        "avg_salary": 64500.0,
        "avg_score": 4.2,
        "turnover_rate": 0.12,
    },
    "scores": [4.1, 4.7, 3.8, 4.2, 3.5, 4.9],
}


# ===========================================================================
# 1. Схемы — валидация
# ===========================================================================

class TestBarChartBlockStructure:
    def test_valid_with_dict_key(self):
        b = BarChartBlockStructure.model_validate(
            {"title": "Численность по отделам", "data_key": "headcount", "insight": "Инженеры — самый крупный отдел"}
        )
        assert b.data_key == "headcount"
        assert b.value_field is None
        assert b.label_field is None

    def test_valid_with_record_fields(self):
        b = BarChartBlockStructure.model_validate(
            {
                "title": "Зарплаты",
                "data_key": "employees",
                "value_field": "salary",
                "label_field": "dept",
                "insight": "Инженеры получают больше всех",
            }
        )
        assert b.value_field == "salary"
        assert b.label_field == "dept"

    def test_missing_title_raises(self):
        with pytest.raises(ValidationError):
            BarChartBlockStructure.model_validate({"data_key": "headcount", "insight": "ok"})

    def test_missing_data_key_raises(self):
        with pytest.raises(ValidationError):
            BarChartBlockStructure.model_validate({"title": "T", "insight": "ok"})

    def test_insight_max_length(self):
        with pytest.raises(ValidationError):
            BarChartBlockStructure.model_validate(
                {"title": "T", "data_key": "k", "insight": "x" * 301}
            )

    def test_insight_exactly_300_allowed(self):
        b = BarChartBlockStructure.model_validate(
            {"title": "T", "data_key": "k", "insight": "А" * 300}
        )
        assert len(b.insight) == 300


class TestPieChartBlockStructure:
    def test_valid_minimal(self):
        b = PieChartBlockStructure.model_validate(
            {"title": "Доли", "data_key": "headcount", "insight": "Sales — наименьший отдел"}
        )
        assert b.title == "Доли"

    def test_optional_fields_default_none(self):
        b = PieChartBlockStructure.model_validate(
            {"title": "T", "data_key": "k", "insight": "i"}
        )
        assert b.value_field is None
        assert b.label_field is None

    def test_insight_too_long_raises(self):
        with pytest.raises(ValidationError):
            PieChartBlockStructure.model_validate(
                {"title": "T", "data_key": "k", "insight": "y" * 301}
            )


class TestScatterPlotBlockStructure:
    def test_valid(self):
        b = ScatterPlotBlockStructure.model_validate(
            {
                "title": "Зарплата vs. Оценка",
                "data_key": "employees",
                "x_field": "salary",
                "y_field": "score",
                "insight": "Положительная корреляция",
            }
        )
        assert b.x_field == "salary"
        assert b.y_field == "score"
        assert b.color_field is None

    def test_with_color_field(self):
        b = ScatterPlotBlockStructure.model_validate(
            {
                "title": "T",
                "data_key": "employees",
                "x_field": "salary",
                "y_field": "score",
                "color_field": "dept",
                "insight": "i",
            }
        )
        assert b.color_field == "dept"

    def test_missing_x_field_raises(self):
        with pytest.raises(ValidationError):
            ScatterPlotBlockStructure.model_validate(
                {"title": "T", "data_key": "k", "y_field": "y", "insight": "i"}
            )

    def test_missing_y_field_raises(self):
        with pytest.raises(ValidationError):
            ScatterPlotBlockStructure.model_validate(
                {"title": "T", "data_key": "k", "x_field": "x", "insight": "i"}
            )


class TestHistogramBlockStructure:
    def test_valid_defaults(self):
        b = HistogramBlockStructure.model_validate(
            {"title": "Распределение оценок", "data_key": "scores", "insight": "Большинство > 4"}
        )
        assert b.bins == 10
        assert b.value_field is None

    def test_custom_bins(self):
        b = HistogramBlockStructure.model_validate(
            {"title": "T", "data_key": "k", "bins": 20, "insight": "i"}
        )
        assert b.bins == 20

    def test_bins_min_ge_2(self):
        with pytest.raises(ValidationError):
            HistogramBlockStructure.model_validate(
                {"title": "T", "data_key": "k", "bins": 1, "insight": "i"}
            )

    def test_bins_max_le_50(self):
        with pytest.raises(ValidationError):
            HistogramBlockStructure.model_validate(
                {"title": "T", "data_key": "k", "bins": 51, "insight": "i"}
            )

    def test_bins_boundary_2_allowed(self):
        b = HistogramBlockStructure.model_validate(
            {"title": "T", "data_key": "k", "bins": 2, "insight": "i"}
        )
        assert b.bins == 2

    def test_bins_boundary_50_allowed(self):
        b = HistogramBlockStructure.model_validate(
            {"title": "T", "data_key": "k", "bins": 50, "insight": "i"}
        )
        assert b.bins == 50


class TestKpiGridBlockStructure:
    def test_valid(self):
        b = KpiGridBlockStructure.model_validate(
            {
                "title": "Ключевые метрики",
                "metric_keys": ["summary.total", "summary.avg_salary"],
                "labels": ["Всего сотрудников", "Средняя зарплата"],
                "insight": "Средняя зарплата выше рынка",
            }
        )
        assert len(b.metric_keys) == 2
        assert len(b.labels) == 2

    def test_min_length_2(self):
        with pytest.raises(ValidationError):
            KpiGridBlockStructure.model_validate(
                {"title": "T", "metric_keys": ["k1"], "labels": ["L1"], "insight": "i"}
            )

    def test_max_length_6(self):
        with pytest.raises(ValidationError):
            KpiGridBlockStructure.model_validate(
                {
                    "title": "T",
                    "metric_keys": [f"k{i}" for i in range(7)],
                    "labels": [f"L{i}" for i in range(7)],
                    "insight": "i",
                }
            )

    def test_six_items_allowed(self):
        b = KpiGridBlockStructure.model_validate(
            {
                "title": "T",
                "metric_keys": [f"k{i}" for i in range(6)],
                "labels": [f"L{i}" for i in range(6)],
                "insight": "i",
            }
        )
        assert len(b.metric_keys) == 6


class TestRankingTableBlockStructure:
    def test_valid_defaults(self):
        b = RankingTableBlockStructure.model_validate(
            {
                "title": "Топ сотрудников",
                "data_key": "employees",
                "sort_field": "salary",
                "insight": "Инженеры лидируют",
            }
        )
        assert b.order == "desc"
        assert b.limit == 5

    def test_asc_order(self):
        b = RankingTableBlockStructure.model_validate(
            {"title": "T", "data_key": "k", "sort_field": "f", "order": "asc", "insight": "i"}
        )
        assert b.order == "asc"

    def test_invalid_order_raises(self):
        with pytest.raises(ValidationError):
            RankingTableBlockStructure.model_validate(
                {"title": "T", "data_key": "k", "sort_field": "f", "order": "random", "insight": "i"}
            )

    def test_limit_ge_1(self):
        with pytest.raises(ValidationError):
            RankingTableBlockStructure.model_validate(
                {"title": "T", "data_key": "k", "sort_field": "f", "limit": 0, "insight": "i"}
            )

    def test_limit_le_20(self):
        with pytest.raises(ValidationError):
            RankingTableBlockStructure.model_validate(
                {"title": "T", "data_key": "k", "sort_field": "f", "limit": 21, "insight": "i"}
            )

    def test_limit_boundary_20_allowed(self):
        b = RankingTableBlockStructure.model_validate(
            {"title": "T", "data_key": "k", "sort_field": "f", "limit": 20, "insight": "i"}
        )
        assert b.limit == 20


# ===========================================================================
# 2. Helper-функции app.py
# ===========================================================================

# Импортируем pandas/numpy ДО патчинга sys.modules, чтобы предотвратить
# повторную загрузку numpy при импорте app (это вызывает numpy reload warning
# и нестабильную работу numpy-ufunc в pandas).
import numpy as _np  # noqa: F401  — гарантируем, что numpy в sys.modules
import pandas as _pd  # noqa: F401  — гарантируем, что pandas в sys.modules

# Создаём заглушки для streamlit и plotly.express до импорта app
class _FakeSidebar:
    """Заглушка sidebar, поддерживающая контекстный менеджер."""
    def __getattr__(self, name):
        return lambda *a, **kw: None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None


def _make_st_stub():
    st = types.ModuleType("streamlit")
    for attr in ("set_page_config", "subheader", "caption", "info", "warning",
                 "error", "metric", "dataframe", "title", "divider", "stop",
                 "spinner", "file_uploader", "text_input", "button", "columns",
                 "markdown", "write", "json", "plotly_chart", "container"):
        setattr(st, attr, lambda *a, **kw: None)
    st.sidebar = _FakeSidebar()
    return st

_st_stub = _make_st_stub()

with unittest.mock.patch.dict(sys.modules, {
    "streamlit": _st_stub,
    "plotly": types.ModuleType("plotly"),
    "plotly.express": types.ModuleType("plotly.express"),
}):
    import app as _app

_build_chart_series    = _app._build_chart_series
_build_scatter_df      = _app._build_scatter_df
_build_histogram_values = _app._build_histogram_values
_build_kpi_values      = _app._build_kpi_values
_build_ranking_df      = _app._build_ranking_df
_resolve_metric_key    = _app._resolve_metric_key
_deep_search           = _app._deep_search


class TestBuildChartSeriesDict:
    """_build_chart_series с данными типа dict."""

    def test_dict_returns_keys_and_values(self):
        labels, values = _build_chart_series(SOURCE_DATA, "headcount")
        assert labels == list(DEPT_DICT.keys())
        assert values == [float(v) for v in DEPT_DICT.values()]

    def test_dict_with_non_numeric_values_returns_none(self):
        data = {"key": {"a": "text", "b": "text2"}}
        labels, values = _build_chart_series(data, "key")
        assert labels is None and values is None

    def test_missing_key_returns_none(self):
        labels, values = _build_chart_series(SOURCE_DATA, "nonexistent")
        assert labels is None and values is None


class TestBuildChartSeriesListOfDicts:
    """_build_chart_series с данными типа list[dict]."""

    def test_list_of_dicts_auto_detect_columns(self):
        labels, values = _build_chart_series(SOURCE_DATA, "employees")
        # Должна найти первый str-столбец (dept) и первый num-столбец (salary)
        assert labels == [e["dept"] for e in EMPLOYEES]
        assert values == [float(e["salary"]) for e in EMPLOYEES]

    def test_list_of_dicts_explicit_fields(self):
        labels, values = _build_chart_series(
            SOURCE_DATA, "employees", label_field="dept", value_field="score"
        )
        assert labels == [e["dept"] for e in EMPLOYEES]
        assert values == pytest.approx([e["score"] for e in EMPLOYEES])

    def test_list_of_dicts_wrong_value_field_falls_back_to_auto(self):
        labels, values = _build_chart_series(
            SOURCE_DATA, "employees", value_field="nonexistent_field"
        )
        # Должен упасть на auto-detect
        assert values is not None


class TestBuildChartSeriesFlatList:
    """_build_chart_series с данными типа list[number]."""

    def test_flat_numeric_list(self):
        labels, values = _build_chart_series(SOURCE_DATA, "scores")
        assert labels == list(range(6))
        assert values == pytest.approx(SOURCE_DATA["scores"])


class TestBuildScatterDf:
    def test_valid_returns_dataframe(self):
        import pandas as pd
        df = _build_scatter_df(SOURCE_DATA, "employees", "salary", "score")
        assert df is not None
        assert list(df.columns) == ["salary", "score"]
        assert len(df) == 4

    def test_with_color_field(self):
        df = _build_scatter_df(SOURCE_DATA, "employees", "salary", "score", "dept")
        assert "dept" in df.columns
        assert len(df.columns) == 3

    def test_missing_x_field_returns_none(self):
        df = _build_scatter_df(SOURCE_DATA, "employees", "nonexistent", "score")
        assert df is None

    def test_missing_y_field_returns_none(self):
        df = _build_scatter_df(SOURCE_DATA, "employees", "salary", "nonexistent")
        assert df is None

    def test_non_list_data_returns_none(self):
        df = _build_scatter_df(SOURCE_DATA, "headcount", "x", "y")
        assert df is None

    def test_missing_data_key_returns_none(self):
        df = _build_scatter_df(SOURCE_DATA, "no_such_key", "x", "y")
        assert df is None


class TestBuildHistogramValues:
    def test_flat_list(self):
        values = _build_histogram_values(SOURCE_DATA, "scores")
        assert values == pytest.approx(SOURCE_DATA["scores"])

    def test_list_of_dicts_auto_detect(self):
        values = _build_histogram_values(SOURCE_DATA, "employees")
        # Должен взять первый числовой столбец (salary)
        assert values == pytest.approx([e["salary"] for e in EMPLOYEES])

    def test_list_of_dicts_explicit_value_field(self):
        values = _build_histogram_values(SOURCE_DATA, "employees", value_field="score")
        assert values == pytest.approx([e["score"] for e in EMPLOYEES])

    def test_missing_key_returns_none(self):
        values = _build_histogram_values(SOURCE_DATA, "no_such_key")
        assert values is None

    def test_non_numeric_dict_returns_none(self):
        data = {"cats": {"a": "cat", "b": "dog"}}
        values = _build_histogram_values(data, "cats")
        assert values is None


class TestBuildKpiValues:
    def test_resolves_dot_notation(self):
        kpi = _build_kpi_values(
            SOURCE_DATA,
            ["summary.total", "summary.avg_salary"],
            ["Всего", "Ср. зарплата"],
        )
        assert kpi is not None
        assert kpi[0] == ("Всего", 585.0)
        assert kpi[1] == ("Ср. зарплата", 64500.0)

    def test_skips_non_numeric_keys(self):
        kpi = _build_kpi_values(SOURCE_DATA, ["headcount", "summary.total"], ["Отдел", "Всего"])
        # headcount — dict, не число → пропускается; total числовое
        assert kpi is not None
        labels = [item[0] for item in kpi]
        assert "Всего" in labels
        assert "Отдел" not in labels

    def test_all_invalid_keys_returns_none(self):
        kpi = _build_kpi_values(SOURCE_DATA, ["no_key_1", "no_key_2"], ["A", "B"])
        assert kpi is None

    def test_partial_valid_keys(self):
        kpi = _build_kpi_values(
            SOURCE_DATA, ["no_key", "summary.total"], ["Нет", "Всего"]
        )
        assert kpi is not None
        assert len(kpi) == 1
        assert kpi[0] == ("Всего", 585.0)


class TestBuildRankingDf:
    def test_desc_order_top3(self):
        df = _build_ranking_df(SOURCE_DATA, "employees", "salary", "desc", 3)
        assert df is not None
        assert len(df) == 3
        assert df.iloc[0]["salary"] == 95000  # Engineering первый

    def test_asc_order_bottom2(self):
        df = _build_ranking_df(SOURCE_DATA, "employees", "salary", "asc", 2)
        assert df is not None
        assert len(df) == 2
        assert df.iloc[0]["salary"] == 48000  # Support первый

    def test_limit_larger_than_data_returns_all(self):
        df = _build_ranking_df(SOURCE_DATA, "employees", "salary", "desc", 100)
        assert len(df) == 4

    def test_missing_sort_field_returns_none(self):
        df = _build_ranking_df(SOURCE_DATA, "employees", "nonexistent_field", "desc", 5)
        assert df is None

    def test_non_list_data_returns_none(self):
        df = _build_ranking_df(SOURCE_DATA, "headcount", "sort", "desc", 5)
        assert df is None

    def test_missing_data_key_returns_none(self):
        df = _build_ranking_df(SOURCE_DATA, "no_such_key", "salary", "desc", 5)
        assert df is None


# ===========================================================================
# 3. BLOCK_DISPATCHER — регистрация всех 9 типов
# ===========================================================================

class TestBlockDispatcherRegistration:
    EXPECTED_TYPES = [
        "metric_card",
        "trend_analysis",
        "anomaly_table",
        "bar_chart",
        "pie_chart",
        "scatter_plot",
        "histogram",
        "kpi_grid",
        "ranking_table",
    ]

    def test_all_block_types_registered(self):
        for bt in self.EXPECTED_TYPES:
            assert bt in BLOCK_DISPATCHER, f"Тип «{bt}» не зарегистрирован в BLOCK_DISPATCHER"

    def test_each_entry_has_prompt_and_schema(self):
        for bt, entry in BLOCK_DISPATCHER.items():
            assert entry.system_prompt, f"Пустой промпт у типа «{bt}»"
            assert entry.schema is not None, f"Отсутствует схема у типа «{bt}»"

    def test_bar_chart_schema_is_bar_chart_structure(self):
        from schemas import BarChartBlockStructure
        assert BLOCK_DISPATCHER["bar_chart"].schema is BarChartBlockStructure

    def test_pie_chart_schema_is_pie_chart_structure(self):
        from schemas import PieChartBlockStructure
        assert BLOCK_DISPATCHER["pie_chart"].schema is PieChartBlockStructure

    def test_scatter_schema_is_scatter_structure(self):
        from schemas import ScatterPlotBlockStructure
        assert BLOCK_DISPATCHER["scatter_plot"].schema is ScatterPlotBlockStructure

    def test_histogram_schema_is_histogram_structure(self):
        from schemas import HistogramBlockStructure
        assert BLOCK_DISPATCHER["histogram"].schema is HistogramBlockStructure

    def test_kpi_grid_schema_is_kpi_grid_structure(self):
        from schemas import KpiGridBlockStructure
        assert BLOCK_DISPATCHER["kpi_grid"].schema is KpiGridBlockStructure

    def test_ranking_table_schema_is_ranking_table_structure(self):
        from schemas import RankingTableBlockStructure
        assert BLOCK_DISPATCHER["ranking_table"].schema is RankingTableBlockStructure


class TestBlockDispatcherPrompts:
    """Проверяем, что промпты содержат ключевые русскоязычные инструкции."""

    def test_bar_chart_prompt_forbids_english(self):
        prompt = BLOCK_DISPATCHER["bar_chart"].system_prompt
        assert "ЗАПРЕЩЕНО" in prompt

    def test_pie_chart_prompt_russian(self):
        prompt = BLOCK_DISPATCHER["pie_chart"].system_prompt
        assert "ТОЛЬКО НА РУССКОМ" in prompt

    def test_scatter_prompt_mentions_x_y_fields(self):
        prompt = BLOCK_DISPATCHER["scatter_plot"].system_prompt
        assert "x_field" in prompt and "y_field" in prompt

    def test_histogram_prompt_mentions_bins(self):
        prompt = BLOCK_DISPATCHER["histogram"].system_prompt
        assert "bins" in prompt

    def test_kpi_grid_prompt_mentions_metric_keys(self):
        prompt = BLOCK_DISPATCHER["kpi_grid"].system_prompt
        assert "metric_keys" in prompt

    def test_ranking_table_prompt_mentions_order(self):
        prompt = BLOCK_DISPATCHER["ranking_table"].system_prompt
        assert "order" in prompt and "desc" in prompt


# ===========================================================================
# 4. Верификатор — поле insight + пропуск bins/limit
# ===========================================================================

class TestVerifierInsightField:
    def test_insight_in_text_fields(self):
        assert "insight" in _TEXT_FIELDS_WITH_NUMBERS

    def test_hallucinated_number_in_insight_rejected(self):
        block = BarChartBlockStructure(
            title="Тест",
            data_key="k",
            insight="Значение составляет 999999 единиц",  # 999999 не в source_numbers
        )
        result = run_verifier(block, source_numbers={1.0, 2.0, 3.0})
        assert result.valid is False
        assert "999999" in result.error_message

    def test_real_number_in_insight_accepted(self):
        block = BarChartBlockStructure(
            title="Тест",
            data_key="k",
            insight="Значение составляет 125 единиц",
        )
        result = run_verifier(block, source_numbers={125.0, 340.0})
        assert result.valid is True

    def test_no_numbers_in_insight_accepted(self):
        block = BarChartBlockStructure(
            title="Тест",
            data_key="k",
            insight="Отдел показывает стабильные результаты",
        )
        result = run_verifier(block, source_numbers=set())
        assert result.valid is True


class TestVerifierConfigFieldsSkipped:
    def test_bins_not_in_config_numeric_fields_name(self):
        assert "bins" in _CONFIG_NUMERIC_FIELDS

    def test_limit_not_in_config_numeric_fields_name(self):
        assert "limit" in _CONFIG_NUMERIC_FIELDS

    def test_histogram_bins_not_verified_against_source(self):
        """bins=15 не должен вызывать ошибку, даже если 15 нет в source_numbers."""
        block = HistogramBlockStructure(
            title="Тест",
            data_key="scores",
            bins=15,
            insight="Равномерное распределение",
        )
        result = run_verifier(block, source_numbers={4.1, 4.7, 3.8, 4.2})
        assert result.valid is True

    def test_ranking_limit_not_verified_against_source(self):
        """limit=7 не должен вызывать ошибку."""
        block = RankingTableBlockStructure(
            title="Топ",
            data_key="employees",
            sort_field="salary",
            order="desc",
            limit=7,
            insight="Высокие зарплаты в инженерном отделе",
        )
        result = run_verifier(block, source_numbers={60000.0, 95000.0, 48000.0, 55000.0})
        assert result.valid is True


class TestVerifierNewBlocksPassWithRealNumbers:
    def test_bar_chart_valid(self):
        block = BarChartBlockStructure(
            title="Численность",
            data_key="headcount",
            insight="Крупнейший отдел имеет 340 сотрудников",
        )
        result = run_verifier(block, source_numbers={125.0, 340.0, 78.0, 42.0})
        assert result.valid is True

    def test_kpi_grid_hallucinated_number_rejected(self):
        block = KpiGridBlockStructure(
            title="Ключевые метрики",
            metric_keys=["summary.total", "summary.avg_salary"],
            labels=["Всего", "Ср. зарплата"],
            insight="Общий штат вырос до 77777 человек",  # 77777 не в source
        )
        result = run_verifier(block, source_numbers={585.0, 64500.0})
        assert result.valid is False

    def test_scatter_valid_no_numbers(self):
        block = ScatterPlotBlockStructure(
            title="Корреляция",
            data_key="employees",
            x_field="salary",
            y_field="score",
            insight="Прослеживается положительная корреляция",
        )
        result = run_verifier(block, source_numbers={1.0})
        assert result.valid is True


# ===========================================================================
# 5. Генератор — мок Ollama для новых типов блоков
# ===========================================================================

def _resp(content: str) -> dict:
    return {"message": {"content": content}}


SAMPLE_RAW_DATA = {
    "departments": DEPT_DICT,
    "employees": EMPLOYEES,
    "scores": SOURCE_DATA["scores"],
    "summary": SOURCE_DATA["summary"],
}


class TestGeneratorBarChart:
    def test_returns_bar_chart_structure(self):
        payload = json.dumps({
            "title": "Численность по отделам",
            "data_key": "departments",
            "value_field": None,
            "label_field": None,
            "insight": "Инженерный отдел самый крупный",
        })
        instruction = BlockInstruction(block_type="bar_chart", generation_task="Покажи численность")
        with patch("agents.generator.ollama.chat", return_value=_resp(payload)):
            result = run_generator(SAMPLE_RAW_DATA, instruction)
        assert isinstance(result, BarChartBlockStructure)
        assert result.data_key == "departments"

    def test_invalid_json_raises(self):
        instruction = BlockInstruction(block_type="bar_chart", generation_task="Задача")
        with patch("agents.generator.ollama.chat", return_value=_resp("not-json")):
            with pytest.raises(GeneratorValidationError):
                run_generator(SAMPLE_RAW_DATA, instruction)


class TestGeneratorPieChart:
    def test_returns_pie_chart_structure(self):
        payload = json.dumps({
            "title": "Структура штата",
            "data_key": "departments",
            "value_field": None,
            "label_field": None,
            "insight": "Отдел Engineering занимает 58%",
        })
        instruction = BlockInstruction(block_type="pie_chart", generation_task="Доли отделов")
        with patch("agents.generator.ollama.chat", return_value=_resp(payload)):
            result = run_generator(SAMPLE_RAW_DATA, instruction)
        assert isinstance(result, PieChartBlockStructure)


class TestGeneratorScatterPlot:
    def test_returns_scatter_structure(self):
        payload = json.dumps({
            "title": "Зарплата vs Оценка",
            "data_key": "employees",
            "x_field": "salary",
            "y_field": "score",
            "color_field": "dept",
            "insight": "Корреляция положительная",
        })
        instruction = BlockInstruction(block_type="scatter_plot", generation_task="Корреляция")
        with patch("agents.generator.ollama.chat", return_value=_resp(payload)):
            result = run_generator(SAMPLE_RAW_DATA, instruction)
        assert isinstance(result, ScatterPlotBlockStructure)
        assert result.x_field == "salary"

    def test_missing_x_field_raises(self):
        payload = json.dumps({
            "title": "T",
            "data_key": "employees",
            "y_field": "score",
            "insight": "i",
        })
        instruction = BlockInstruction(block_type="scatter_plot", generation_task="T")
        with patch("agents.generator.ollama.chat", return_value=_resp(payload)):
            with pytest.raises(GeneratorValidationError):
                run_generator(SAMPLE_RAW_DATA, instruction)


class TestGeneratorHistogram:
    def test_returns_histogram_structure(self):
        payload = json.dumps({
            "title": "Распределение оценок",
            "data_key": "scores",
            "value_field": None,
            "bins": 8,
            "insight": "Большинство оценок выше 4",
        })
        instruction = BlockInstruction(block_type="histogram", generation_task="Распределение")
        with patch("agents.generator.ollama.chat", return_value=_resp(payload)):
            result = run_generator(SAMPLE_RAW_DATA, instruction)
        assert isinstance(result, HistogramBlockStructure)
        assert result.bins == 8

    def test_bins_out_of_range_raises(self):
        payload = json.dumps({
            "title": "T", "data_key": "scores", "bins": 100, "insight": "i"
        })
        instruction = BlockInstruction(block_type="histogram", generation_task="T")
        with patch("agents.generator.ollama.chat", return_value=_resp(payload)):
            with pytest.raises(GeneratorValidationError):
                run_generator(SAMPLE_RAW_DATA, instruction)


class TestGeneratorKpiGrid:
    def test_returns_kpi_grid_structure(self):
        payload = json.dumps({
            "title": "Ключевые показатели",
            "metric_keys": ["summary.total", "summary.avg_salary"],
            "labels": ["Всего сотрудников", "Средняя зарплата"],
            "insight": "Показатели в норме",
        })
        instruction = BlockInstruction(block_type="kpi_grid", generation_task="Ключевые метрики")
        with patch("agents.generator.ollama.chat", return_value=_resp(payload)):
            result = run_generator(SAMPLE_RAW_DATA, instruction)
        assert isinstance(result, KpiGridBlockStructure)
        assert len(result.metric_keys) == 2

    def test_too_few_metrics_raises(self):
        payload = json.dumps({
            "title": "T",
            "metric_keys": ["k1"],
            "labels": ["L1"],
            "insight": "i",
        })
        instruction = BlockInstruction(block_type="kpi_grid", generation_task="T")
        with patch("agents.generator.ollama.chat", return_value=_resp(payload)):
            with pytest.raises(GeneratorValidationError):
                run_generator(SAMPLE_RAW_DATA, instruction)


class TestGeneratorRankingTable:
    def test_returns_ranking_table_structure(self):
        payload = json.dumps({
            "title": "Топ сотрудников по зарплате",
            "data_key": "employees",
            "sort_field": "salary",
            "order": "desc",
            "limit": 3,
            "insight": "Инженеры получают больше всего",
        })
        instruction = BlockInstruction(block_type="ranking_table", generation_task="Топ")
        with patch("agents.generator.ollama.chat", return_value=_resp(payload)):
            result = run_generator(SAMPLE_RAW_DATA, instruction)
        assert isinstance(result, RankingTableBlockStructure)
        assert result.order == "desc"
        assert result.limit == 3

    def test_invalid_order_raises(self):
        payload = json.dumps({
            "title": "T",
            "data_key": "employees",
            "sort_field": "salary",
            "order": "ascending",  # неверное значение
            "limit": 5,
            "insight": "i",
        })
        instruction = BlockInstruction(block_type="ranking_table", generation_task="T")
        with patch("agents.generator.ollama.chat", return_value=_resp(payload)):
            with pytest.raises(GeneratorValidationError):
                run_generator(SAMPLE_RAW_DATA, instruction)


# ===========================================================================
# 6. BlockInstruction — новые типы принимаются
# ===========================================================================

class TestBlockInstructionNewTypes:
    @pytest.mark.parametrize("block_type", [
        "bar_chart", "pie_chart", "scatter_plot",
        "histogram", "kpi_grid", "ranking_table",
    ])
    def test_new_block_types_accepted(self, block_type):
        bi = BlockInstruction(block_type=block_type, generation_task="Задача")
        assert bi.block_type == block_type

    def test_unknown_type_still_raises(self):
        with pytest.raises(ValidationError):
            BlockInstruction(block_type="unknown_chart", generation_task="T")
