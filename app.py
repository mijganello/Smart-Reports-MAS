from __future__ import annotations

import json
import os

from dotenv import load_dotenv
import pandas as pd
import plotly.express as px
import streamlit as st

from log_collector import LogCollector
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

load_dotenv()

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

        st.dataframe(filtered.dropna(axis=1, how="all"), use_container_width=True)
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


def _fmt_kpi_value(v: float) -> str:
    """Форматирует число: убирает лишние нули после запятой."""
    if v == int(v):
        return f"{int(v):,}"
    s = f"{v:,.3f}".rstrip("0")
    return s if not s.endswith(".") else s[:-1]


def render_kpi_grid(data: KpiGridBlockStructure, source_data: dict) -> None:
    """Отображает сетку KPI-карточек."""
    st.subheader(data.title)
    kpi_items = _build_kpi_values(source_data, data.metric_keys, data.labels)
    if kpi_items:
        cols_per_row = 2
        for row_start in range(0, len(kpi_items), cols_per_row):
            chunk = kpi_items[row_start : row_start + cols_per_row]
            cols = st.columns(len(chunk))
            for col, (label, value) in zip(cols, chunk):
                col.markdown(
                    f"""<div style="
                        border:1px solid #2E4A6E;
                        border-radius:10px;
                        padding:18px 24px;
                        background:#0D1B2A;
                        text-align:center;
                        margin-bottom:10px;
                    ">
                        <div style="font-size:0.78rem;color:#7BAFC8;margin-bottom:8px;letter-spacing:0.03em;">{label}</div>
                        <div style="font-size:1.7rem;font-weight:700;color:#E4F2FF;">{_fmt_kpi_value(value)}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
    else:
        st.info("Не удалось извлечь метрики по указанным ключам.")
    st.caption(data.insight)


def render_ranking_table(data: RankingTableBlockStructure, source_data: dict) -> None:
    """Отображает ранжированную таблицу."""
    st.subheader(data.title)
    df = _build_ranking_df(source_data, data.data_key, data.sort_field, data.order, data.limit)
    if df is not None and not df.empty:
        st.dataframe(df.dropna(axis=1, how="all"), use_container_width=True)
    else:
        st.info(f"Ключ «{data.data_key}» не содержит данных для таблицы рейтинга.")
    st.caption(data.insight)


# ---------------------------------------------------------------------------
# Отображение логов агентов
# ---------------------------------------------------------------------------

_LEVEL_CSS: dict[str, str] = {
    "info":    "background:#1E3A5F;color:#90C8FF;",
    "success": "background:#1A3D2B;color:#69E0A0;",
    "warning": "background:#3D2D0A;color:#FFCC55;",
    "error":   "background:#3D0F0F;color:#FF7070;",
    "debug":   "background:#252525;color:#AAAAAA;",
    "llm":     "background:#2E1A47;color:#CC99FF;",
    "verify":  "background:#0E2D3D;color:#66C2EE;",
}

_SOURCE_PALETTE: dict[str, str] = {
    "Архитектор":  "#8E44AD",
    "Пайплайн":    "#2980B9",
    "Верификатор": "#16A085",
}


def _source_color(source: str) -> str:
    """Возвращает цвет для бейджа источника."""
    for key, color in _SOURCE_PALETTE.items():
        if key in source:
            return color
    return "#555"  # Генератор и прочие


def render_logs(logger: LogCollector) -> None:
    """Отображает красивый журнал взаимодействий агентов."""
    entries = logger.entries
    if not entries:
        st.info("Логи отсутствуют.")
        return

    # -------------------------------------------------------------------
    # Сводная статистика
    # -------------------------------------------------------------------
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Всего событий",   len(entries))
    c2.metric("Запросов к LLM",  logger.llm_call_count)
    c3.metric("Успешно",         logger.success_count)
    c4.metric("Предупреждений",  logger.warning_count)
    c5.metric("Ошибок",          logger.error_count)

    st.divider()

    # -------------------------------------------------------------------
    # Таймлайн записей
    # -------------------------------------------------------------------
    st.markdown(
        """
        <style>
        .log-row {
            display: flex;
            align-items: flex-start;
            gap: 8px;
            padding: 5px 8px;
            border-radius: 6px;
            margin-bottom: 4px;
            font-family: 'SF Mono', 'Fira Code', monospace;
            font-size: 13px;
            line-height: 1.5;
        }
        .log-time  { color: #888; min-width: 80px; flex-shrink: 0; }
        .log-badge { border-radius: 4px; padding: 1px 6px; font-size: 11px;
                     font-weight: 700; min-width: 52px; text-align: center;
                     flex-shrink: 0; }
        .log-src   { border-radius: 4px; padding: 1px 7px; font-size: 11px;
                     font-weight: 600; color: #fff; flex-shrink: 0; }
        .log-msg   { flex: 1; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    for entry in entries:
        row_css = _LEVEL_CSS.get(entry.level, _LEVEL_CSS["info"])
        src_color = _source_color(entry.source)

        row_html = (
            f'<div class="log-row" style="{row_css}">'
            f'  <span class="log-time">{entry.time_str}</span>'
            f'  <span class="log-badge" style="{row_css}">{entry.label}</span>'
            f'  <span class="log-src" style="background:{src_color};">{entry.source}</span>'
            f'  <span class="log-msg">{entry.message}</span>'
            f'</div>'
        )
        st.markdown(row_html, unsafe_allow_html=True)

        # Детали — разворачиваемый блок
        if entry.detail:
            with st.expander("🔎 детали", expanded=(entry.level == "error")):
                st.code(entry.detail, language="text")

    # -------------------------------------------------------------------
    # Сырой лог — кнопка копирования (встроена в st.code)
    # -------------------------------------------------------------------
    st.divider()
    with st.expander("📄 Сырой лог (копировать)", expanded=False):
        lines: list[str] = []
        for e in entries:
            lines.append(f"[{e.time_str}] [{e.label}] [{e.source}] {e.message}")
            if e.detail:
                for dl in e.detail.splitlines():
                    lines.append(f"    {dl}")
        st.code("\n".join(lines), language="text")


# ---------------------------------------------------------------------------
# Сайдбар
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("SmartReport-MAS")
    st.caption("Мультиагентный аналитический дашборд")
    st.divider()

    # -----------------------------------------------------------------------
    # Выбор режима LLM
    # -----------------------------------------------------------------------
    st.subheader("⚙️ Режим модели")
    llm_mode = st.radio(
        "Источник LLM",
        options=["ollama", "deepseek"],
        format_func=lambda m: "🖥️ Локальная (Ollama)" if m == "ollama" else "☁️ DeepSeek API",
        index=0,
        horizontal=True,
        help="Ollama — локальная модель llama3:8b. DeepSeek — облачный API (требует DEEPSEEK_API_KEY в .env).",
    )

    if llm_mode == "deepseek":
        deepseek_key_set = bool(os.environ.get("DEEPSEEK_API_KEY", "").strip())
        if deepseek_key_set:
            st.success("DEEPSEEK_API_KEY загружен из .env", icon="✅")
        else:
            st.warning(
                "DEEPSEEK_API_KEY не найден. Добавьте его в файл `.env`.",
                icon="⚠️",
            )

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

    agent_logger: LogCollector | None = None

    with st.spinner("Агенты анализируют данные…"):
        try:
            report_title, blocks, agent_logger = run_pipeline(
                raw_data, user_prompt.strip(), mode=llm_mode
            )
        except Exception as exc:
            st.error(f"Ошибка выполнения пайплайна: {exc}")
            st.stop()

    # Сохраняем логи в session_state, чтобы они пережили ререндер
    st.session_state["last_logs"] = agent_logger
    st.session_state["last_report_title"] = report_title
    st.session_state["last_blocks"] = blocks
    st.session_state["last_raw_data"] = raw_data

# Рендерим отчёт и логи из session_state
if "last_blocks" in st.session_state:
    report_title = st.session_state["last_report_title"]
    blocks       = st.session_state["last_blocks"]
    raw_data     = st.session_state["last_raw_data"]
    agent_logger = st.session_state.get("last_logs")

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

    # -------------------------------------------------------------------
    # Журнал агентов
    # -------------------------------------------------------------------
    if agent_logger:
        has_errors = agent_logger.error_count > 0
        with st.expander(
            f"📋 Журнал агентов — {len(agent_logger.entries)} событий"
            + (f"  ⚠️ {agent_logger.warning_count} предупр."  if agent_logger.warning_count else "")
            + (f"  ❌ {agent_logger.error_count} ошибок"      if agent_logger.error_count    else ""),
            expanded=has_errors,
        ):
            render_logs(agent_logger)
