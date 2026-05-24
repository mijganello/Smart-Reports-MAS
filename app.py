from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from pipeline import ErrorBlockStructure, run_pipeline
from schemas import (
    AnomalyBlockStructure,
    BarChartBlockStructure,
    HistogramBlockStructure,
    KpiGridBlockStructure,
    MetricCardStructure,
    PieChartBlockStructure,
    RankingTableBlockStructure,
    ScatterPlotBlockStructure,
    TrendBlockStructure,
)

# ---------------------------------------------------------------------------
# Конфигурация страницы
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SmartReport-MAS",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Функции рендеринга блоков
# ---------------------------------------------------------------------------

def render_metric_card(data: MetricCardStructure) -> None:
    """Отображает карточку метрики через st.metric."""
    delta_label = "↑ позитивный тренд" if data.is_positive_trend else "↓ негативный тренд"
    delta_color = "normal" if data.is_positive_trend else "inverse"

    st.metric(
        label=data.metric_name,
        value=f"{data.value:,.2f}",
        delta=delta_label,
        delta_color=delta_color,
    )
    st.caption(data.ai_interpretation)


def _deep_search(data, key: str):
    """Рекурсивно ищет первое вхождение ключа `key` в любом вложенном словаре."""
    if isinstance(data, dict):
        if key in data:
            return data[key]
        for v in data.values():
            result = _deep_search(v, key)
            if result is not None:
                return result
    elif isinstance(data, list):
        for item in data:
            result = _deep_search(item, key)
            if result is not None:
                return result
    return None


def _resolve_metric_key(source_data: dict, metric_key: str):
    """Разрешает metric_key в значение из source_data.

    Порядок стратегий:
    1. Прямое совпадение ключа верхнего уровня.
    2. Dot-notation ('hiring.offers_accepted' → data['hiring']['offers_accepted']).
    3. Рекурсивный поиск по имени последнего сегмента ('offers_accepted' → любое вложение).
    """
    # 1. Прямое совпадение
    value = source_data.get(metric_key)
    if value is not None:
        return value
    # 2. Dot-notation
    parts = metric_key.split(".")
    node = source_data
    for part in parts:
        if not isinstance(node, dict):
            node = None
            break
        node = node.get(part)
    if node is not None:
        return node
    # 3. Рекурсивный поиск по последнему сегменту
    leaf_key = parts[-1]
    return _deep_search(source_data, leaf_key)


def render_trend_analysis(data: TrendBlockStructure, source_data: dict) -> None:
    """Строит график Plotly по ключу metric_key и выводит список факторов."""
    st.subheader(data.title)

    raw_series = _resolve_metric_key(source_data, data.metric_key)

    if raw_series is not None:
        # Список словарей → ищем числовое поле и строим линейный график
        if isinstance(raw_series, list) and raw_series and isinstance(raw_series[0], dict):
            df = pd.DataFrame(raw_series)
            numeric_cols = df.select_dtypes(include="number").columns.tolist()
            str_cols     = df.select_dtypes(include="object").columns.tolist()

            if numeric_cols:
                x_col = str_cols[0] if str_cols else df.index.name or "index"
                y_col = numeric_cols[0]
                fig = px.line(
                    df,
                    x=x_col if x_col in df.columns else df.index,
                    y=y_col,
                    markers=True,
                    title=data.title,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info(f"Ключ «{data.metric_key}» не содержит числовых колонок для графика.")

        # Плоский список чисел → индексный график
        elif isinstance(raw_series, list) and all(isinstance(v, (int, float)) for v in raw_series):
            fig = px.line(y=raw_series, markers=True, title=data.title)
            st.plotly_chart(fig, use_container_width=True)

        # Скалярное число → показываем как метрику вместо графика
        elif isinstance(raw_series, (int, float)) and not isinstance(raw_series, bool):
            st.metric(label=data.metric_key, value=f"{raw_series:,.2f}")

        # Плоский словарь с числовыми значениями → bar chart
        elif isinstance(raw_series, dict):
            numeric_items = {
                k: v for k, v in raw_series.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if numeric_items:
                fig = px.bar(
                    x=list(numeric_items.keys()),
                    y=list(numeric_items.values()),
                    title=data.title,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info(f"Ключ «{data.metric_key}» не содержит числовых значений для графика.")

        else:
            st.info(f"Не удалось построить график для ключа «{data.metric_key}».")
    else:
        st.warning(f"Ключ «{data.metric_key}» не найден в исходных данных.")

    # Факторы / триггеры
    st.markdown("**Ключевые факторы:**")
    for trigger in data.triggers:
        st.write(f"• {trigger}")


def render_anomaly_table(data: AnomalyBlockStructure, source_data: dict) -> None:
    """Фильтрует данные по anomaly_keys и отображает таблицу + обоснование."""
    st.subheader(data.title)

    # Пробуем найти хотя бы один список словарей в верхнем уровне данных
    records: list[dict] = []
    for value in source_data.values():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            records.extend(value)

    if records:
        df = pd.DataFrame(records)

        # Ищем столбец-идентификатор, содержащий хотя бы один из anomaly_keys
        id_col: str | None = None
        for col in df.columns:
            if df[col].astype(str).isin(data.anomaly_keys).any():
                id_col = col
                break

        if id_col:
            filtered = df[df[id_col].astype(str).isin(data.anomaly_keys)]
        else:
            # Ключей не нашли — показываем все записи с пометкой
            filtered = df
            st.info(
                f"Идентификаторы {data.anomaly_keys} не найдены в столбцах; "
                "отображаются все записи."
            )

        st.dataframe(filtered, use_container_width=True)
    else:
        st.info("Табличные данные для отображения аномалий не найдены.")
        st.json({"anomaly_keys": data.anomaly_keys})

    st.warning(data.justification)


def render_error_block(data: ErrorBlockStructure) -> None:
    """Отображает заглушку при ошибке генерации блока."""
    st.error(f"⚠️ Блок не сгенерирован: {data.error_message}")


# ---------------------------------------------------------------------------
# Вспомогательные чистые функции (без Streamlit — удобно для тестирования)
# ---------------------------------------------------------------------------

def _build_chart_series(
    source_data: dict,
    data_key: str,
    *,
    label_field: str | None = None,
    value_field: str | None = None,
) -> tuple[list, list[float]] | tuple[None, None]:
    """Извлекает пару (метки, значения) для bar/pie диаграмм.

    Стратегии:
    - dict {label: value} → keys / values
    - list[dict] → label_field / value_field (или первые str/num колонки)
    - list[number] → индексы / значения
    """
    raw = _resolve_metric_key(source_data, data_key)
    if raw is None:
        return None, None

    if isinstance(raw, dict):
        items = {
            k: v for k, v in raw.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if not items:
            return None, None
        return list(items.keys()), [float(v) for v in items.values()]

    if isinstance(raw, list) and raw:
        if isinstance(raw[0], dict):
            df = pd.DataFrame(raw)
            str_cols = df.select_dtypes("object").columns.tolist()
            num_cols = df.select_dtypes("number").columns.tolist()
            lf = label_field if (label_field and label_field in df.columns) else (str_cols[0] if str_cols else None)
            vf = value_field if (value_field and value_field in df.columns) else (num_cols[0] if num_cols else None)
            if lf and vf:
                return df[lf].tolist(), df[vf].apply(float).tolist()
            if vf:
                return list(range(len(df))), df[vf].apply(float).tolist()
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
            return list(range(len(raw))), [float(v) for v in raw]

    return None, None


def _build_scatter_df(
    source_data: dict,
    data_key: str,
    x_field: str,
    y_field: str,
    color_field: str | None = None,
) -> pd.DataFrame | None:
    """Строит DataFrame для scatter plot из списка записей."""
    raw = _resolve_metric_key(source_data, data_key)
    if not isinstance(raw, list) or not raw or not isinstance(raw[0], dict):
        return None
    df = pd.DataFrame(raw)
    if x_field not in df.columns or y_field not in df.columns:
        return None
    cols = [x_field, y_field]
    if color_field and color_field in df.columns:
        cols.append(color_field)
    return df[cols].dropna()


def _build_histogram_values(
    source_data: dict,
    data_key: str,
    value_field: str | None = None,
) -> list[float] | None:
    """Извлекает список числовых значений для гистограммы."""
    raw = _resolve_metric_key(source_data, data_key)
    if raw is None:
        return None

    if isinstance(raw, list) and raw:
        if isinstance(raw[0], dict):
            if value_field is None:
                df = pd.DataFrame(raw)
                num_cols = df.select_dtypes("number").columns.tolist()
                if not num_cols:
                    return None
                value_field = num_cols[0]
            return [float(r[value_field]) for r in raw if value_field in r and isinstance(r[value_field], (int, float))]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
            return [float(v) for v in raw]

    return None


def _build_kpi_values(
    source_data: dict,
    metric_keys: list[str],
    labels: list[str],
) -> list[tuple[str, float]] | None:
    """Разрешает каждый ключ и возвращает список (метка, значение)."""
    result: list[tuple[str, float]] = []
    for key, label in zip(metric_keys, labels):
        val = _resolve_metric_key(source_data, key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            result.append((label, float(val)))
    return result if result else None


def _build_ranking_df(
    source_data: dict,
    data_key: str,
    sort_field: str,
    order: str,
    limit: int,
) -> pd.DataFrame | None:
    """Сортирует список записей по sort_field и возвращает top-N / bottom-N."""
    raw = _resolve_metric_key(source_data, data_key)
    if not isinstance(raw, list) or not raw or not isinstance(raw[0], dict):
        return None
    df = pd.DataFrame(raw)
    if sort_field not in df.columns:
        return None
    ascending = order == "asc"
    return df.sort_values(sort_field, ascending=ascending).head(limit).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Render-функции для новых статичных блоков
# ---------------------------------------------------------------------------

def render_bar_chart(data: BarChartBlockStructure, source_data: dict) -> None:
    """Строит столбчатую диаграмму."""
    st.subheader(data.title)
    labels, values = _build_chart_series(
        source_data, data.data_key,
        label_field=data.label_field, value_field=data.value_field,
    )
    if labels is not None and values is not None:
        fig = px.bar(x=labels, y=values, title=data.title)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"Ключ «{data.data_key}» не содержит данных для столбчатой диаграммы.")
    st.caption(data.insight)


def render_pie_chart(data: PieChartBlockStructure, source_data: dict) -> None:
    """Строит круговую диаграмму."""
    st.subheader(data.title)
    labels, values = _build_chart_series(
        source_data, data.data_key,
        label_field=data.label_field, value_field=data.value_field,
    )
    if labels is not None and values is not None:
        fig = px.pie(names=labels, values=values, title=data.title)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"Ключ «{data.data_key}» не содержит данных для круговой диаграммы.")
    st.caption(data.insight)


def render_scatter_plot(data: ScatterPlotBlockStructure, source_data: dict) -> None:
    """Строит диаграмму рассеяния."""
    st.subheader(data.title)
    df = _build_scatter_df(source_data, data.data_key, data.x_field, data.y_field, data.color_field)
    if df is not None and not df.empty:
        color_arg = data.color_field if (data.color_field and data.color_field in df.columns) else None
        fig = px.scatter(df, x=data.x_field, y=data.y_field, color=color_arg, title=data.title)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"Ключ «{data.data_key}» не содержит данных для диаграммы рассеяния.")
    st.caption(data.insight)


def render_histogram(data: HistogramBlockStructure, source_data: dict) -> None:
    """Строит гистограмму распределения."""
    st.subheader(data.title)
    values = _build_histogram_values(source_data, data.data_key, data.value_field)
    if values:
        fig = px.histogram(x=values, nbins=data.bins, title=data.title)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"Ключ «{data.data_key}» не содержит числовых значений для гистограммы.")
    st.caption(data.insight)


def render_kpi_grid(data: KpiGridBlockStructure, source_data: dict) -> None:
    """Отображает сетку KPI-карточек."""
    st.subheader(data.title)
    kpi_items = _build_kpi_values(source_data, data.metric_keys, data.labels)
    if kpi_items:
        cols = st.columns(len(kpi_items))
        for col, (label, value) in zip(cols, kpi_items):
            col.metric(label=label, value=f"{value:,.2f}")
    else:
        st.info("Не удалось извлечь метрики по указанным ключам.")
    st.caption(data.insight)


def render_ranking_table(data: RankingTableBlockStructure, source_data: dict) -> None:
    """Отображает ранжированную таблицу."""
    st.subheader(data.title)
    df = _build_ranking_df(source_data, data.data_key, data.sort_field, data.order, data.limit)
    if df is not None and not df.empty:
        st.dataframe(df, use_container_width=True)
    else:
        st.info(f"Ключ «{data.data_key}» не содержит данных для таблицы рейтинга.")
    st.caption(data.insight)


# ---------------------------------------------------------------------------
# Сайдбар
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("SmartReport-MAS")
    st.caption("Мультиагентный аналитический дашборд")
    st.divider()

    uploaded_file = st.file_uploader(
        "Загрузите JSON-файл с данными",
        type=["json"],
        help="Произвольный JSON-файл. Агент-Архитектор сам разберётся со структурой.",
    )

    user_prompt = st.text_input(
        "Аналитический запрос",
        placeholder="Например: «Дай общую сводку» или «Покажи проблемы»",
        help="Опишите, какой срез аналитики вас интересует.",
    )

    generate_btn = st.button(
        "Сгенерировать контролируемый отчёт",
        type="primary",
        disabled=(uploaded_file is None or not user_prompt.strip()),
        use_container_width=True,
    )

    st.divider()
    st.markdown(
        "**Типы блоков:**\n"
        "- 📈 `metric_card` — карточка метрики\n"
        "- 📉 `trend_analysis` — анализ тренда\n"
        "- 🔍 `anomaly_table` — таблица аномалий"
    )

# ---------------------------------------------------------------------------
# Главный экран
# ---------------------------------------------------------------------------

if not uploaded_file:
    st.title("SmartReport-MAS")
    st.info("Загрузите JSON-файл и введите запрос в боковой панели, затем нажмите кнопку.")
    st.stop()

if generate_btn:
    try:
        raw_data: dict = json.loads(uploaded_file.read().decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        st.error(f"Не удалось прочитать файл: {exc}")
        st.stop()

    with st.spinner("Агенты анализируют данные…"):
        try:
            report_title, blocks = run_pipeline(raw_data, user_prompt.strip())
        except Exception as exc:
            st.error(f"Ошибка выполнения пайплайна: {exc}")
            st.stop()

    st.title(report_title)
    st.divider()

    for block in blocks:
        with st.container():
            if isinstance(block, MetricCardStructure):
                render_metric_card(block)
            elif isinstance(block, TrendBlockStructure):
                render_trend_analysis(block, raw_data)
            elif isinstance(block, AnomalyBlockStructure):
                render_anomaly_table(block, raw_data)
            elif isinstance(block, BarChartBlockStructure):
                render_bar_chart(block, raw_data)
            elif isinstance(block, PieChartBlockStructure):
                render_pie_chart(block, raw_data)
            elif isinstance(block, ScatterPlotBlockStructure):
                render_scatter_plot(block, raw_data)
            elif isinstance(block, HistogramBlockStructure):
                render_histogram(block, raw_data)
            elif isinstance(block, KpiGridBlockStructure):
                render_kpi_grid(block, raw_data)
            elif isinstance(block, RankingTableBlockStructure):
                render_ranking_table(block, raw_data)
            elif isinstance(block, ErrorBlockStructure):
                render_error_block(block)
            else:
                st.warning(f"Неизвестный тип блока: {type(block).__name__}")
            st.divider()
