from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class BlockInstruction(BaseModel):
    block_type: Literal[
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
    generation_task: str


class ReportPlan(BaseModel):
    report_title: str
    blocks: list[BlockInstruction]


class MetricCardStructure(BaseModel):
    metric_name: str
    value: float
    is_positive_trend: bool
    ai_interpretation: str = Field(..., max_length=200)


class TrendBlockStructure(BaseModel):
    title: str
    metric_key: str
    triggers: list[str] = Field(..., min_length=3, max_length=5)


class AnomalyBlockStructure(BaseModel):
    title: str
    anomaly_keys: list[str]
    justification: str


class VerificationResult(BaseModel):
    valid: bool
    error_message: str | None = None


# ---------------------------------------------------------------------------
# Новые статичные блоки
# ---------------------------------------------------------------------------

class BarChartBlockStructure(BaseModel):
    """Столбчатая диаграмма: data_key → dict{метка: число} или список записей."""

    title: str
    data_key: str
    value_field: str | None = None  # поле со значением внутри каждой записи
    label_field: str | None = None  # поле с меткой категории внутри каждой записи
    insight: str = Field(..., max_length=300)


class PieChartBlockStructure(BaseModel):
    """Круговая / кольцевая диаграмма долей."""

    title: str
    data_key: str
    value_field: str | None = None
    label_field: str | None = None
    insight: str = Field(..., max_length=300)


class ScatterPlotBlockStructure(BaseModel):
    """Диаграмма рассеяния: data_key → список записей, x_field / y_field — оси."""

    title: str
    data_key: str
    x_field: str
    y_field: str
    color_field: str | None = None
    insight: str = Field(..., max_length=300)


class HistogramBlockStructure(BaseModel):
    """Гистограмма распределения числовых значений."""

    title: str
    data_key: str
    value_field: str | None = None  # если data_key ведёт к списку записей
    bins: int = Field(default=10, ge=2, le=50)
    insight: str = Field(..., max_length=300)


class KpiGridBlockStructure(BaseModel):
    """Сетка KPI-карточек: несколько метрик из разных ключей."""

    title: str
    metric_keys: list[str] = Field(..., min_length=2, max_length=10)
    labels: list[str] = Field(..., min_length=2, max_length=10)
    insight: str = Field(..., max_length=300)


class RankingTableBlockStructure(BaseModel):
    """Ранжированная таблица: top-N / bottom-N по числовому полю."""

    title: str
    data_key: str
    sort_field: str
    order: Literal["desc", "asc"] = "desc"
    limit: int = Field(default=5, ge=1, le=20)
    insight: str = Field(..., max_length=300)
