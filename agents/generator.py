from __future__ import annotations

import json
from typing import NamedTuple, Type

from pydantic import BaseModel, ValidationError

from llm_client import LLMMode, chat as llm_chat
from log_collector import LogCollector

from schemas import (
    AnomalyBlockStructure,
    BarChartBlockStructure,
    BlockInstruction,
    HistogramBlockStructure,
    KpiGridBlockStructure,
    MetricCardStructure,
    PieChartBlockStructure,
    RankingTableBlockStructure,
    ScatterPlotBlockStructure,
    TrendBlockStructure,
)

# ---------------------------------------------------------------------------
# Кастомное исключение
# ---------------------------------------------------------------------------

class GeneratorValidationError(Exception):
    """Выбрасывается, когда ответ Ollama не соответствует целевой схеме блока."""


# ---------------------------------------------------------------------------
# Системные промпты для каждого типа блока
# ---------------------------------------------------------------------------

_METRIC_CARD_PROMPT = """\
Ты — ИИ-аналитик данных. Извлеки ОДНУ ключевую метрику из JSON-данных и верни СТРОГО JSON с 4 полями.

ОБЯЗАТЕЛЬНЫЙ ФОРМАТ ОТВЕТА (точно такая структура, никаких других полей):
{
  "metric_name": "Выручка за период",
  "value": 312480550.0,
  "is_positive_trend": true,
  "ai_interpretation": "Выручка превысила план на 4.3%, что свидетельствует о стабильном росте."
}

ПРАВИЛА — НАРУШЕНИЕ ЛЮБОГО = ОШИБКА:
1. Ответ содержит РОВНО 4 поля: metric_name, value, is_positive_trend, ai_interpretation.
2. НЕ добавляй поля key_value, data, items, list, array, metrics или любые другие.
3. value — ОДНО число (float), взятое буквально из данных. НЕ массив, НЕ null, НЕ 0.
4. is_positive_trend — булево: true если метрика хорошая (высокая выручка, низкий % ошибок).
5. ai_interpretation — строка не длиннее 180 символов, ТОЛЬКО на русском языке.
6. metric_name — краткое название на русском языке, не длиннее 50 символов.
"""

_TREND_ANALYSIS_PROMPT = """\
Ты — ИИ-аналитик данных. Выбери список данных для отображения тренда и верни СТРОГО JSON с 3 полями.

ОБЯЗАТЕЛЬНЫЙ ФОРМАТ ОТВЕТА (точно такая структура, никаких других полей):
{
  "title": "Динамика найма по месяцам",
  "metric_key": "hiring.monthly_hired",
  "triggers": [
    "В марте зафиксирован пик найма — 42 сотрудника.",
    "Среднемесячный найм составил 33 человека.",
    "Квартальный рост составил 18% по сравнению с предыдущим периодом."
  ]
}

ПРАВИЛА — НАРУШЕНИЕ ЛЮБОГО = ОШИБКА:
1. Ответ содержит РОВНО 3 поля: title, metric_key, triggers.
2. НЕ добавляй поля total_calls, average_response_time_ms, endpoints, incidents, anomaly_flags или любые другие.
3. НЕ возвращай исходные данные. Ответ — это ТОЛЬКО конфигурация блока.
4. metric_key — строка dot-notation, указывающая на СПИСОК (массив) в исходных данных.
   Примеры правильных ключей: "daily_stats", "hosts", "departments", "headcount_history".
5. triggers — список из 3–5 аналитических наблюдений на русском, каждое не длиннее 120 символов.
6. ЗАПРЕЩЕНЫ любые английские слова в title и triggers. Технические ключи JSON не копировать.
7. Числа из данных указывай точно, без округления.
"""

_ANOMALY_TABLE_PROMPT = """\
Ты — ИИ-аналитик данных. Найди аномальные записи в предоставленных JSON-данных \
и верни сводку в виде строгого JSON-объекта.

Схема вывода (без лишних ключей, без markdown):
{
  "title": "<краткий заголовок аномальной зоны на русском языке>",
  "anomaly_keys": ["<id или ключ аномальной записи 1>", "..."],
  "justification": "<объяснение на русском языке: почему эти записи классифицированы как аномалия>"
}

ПРАВИЛА:
- ЗАПРЕЩЕНО использовать любые английские слова или фразы. Если в данных есть английские строки — переведи их на русский.
- ЕСЛИ в данных есть поле "anomaly_flags" — ты ОБЯЗАН использовать его ключи как anomaly_keys. НЕ выбирай аномалии самостоятельно.
- anomaly_keys должны ссылаться на реальные идентификаторы или ключи из исходных данных.
- justification должен опираться ИСКЛЮЧИТЕЛЬНО на числа и факты, присутствующие в исходных данных. НЕ придумывай числа.
- Числа указывай в тех же единицах и форме, что в исходных данных (например: 0.042, а не 4.2%).
- ВСЕ текстовые поля (title, justification) заполняй ТОЛЬКО НА РУССКОМ ЯЗЫКЕ.
"""

_BAR_CHART_PROMPT = """\
Ты — ИИ-аналитик данных. Подготовь параметры для столбчатой диаграммы и верни СТРОГО JSON с 5 полями.

ОБЯЗАТЕЛЬНЫЙ ФОРМАТ ОТВЕТА — вариант A (данные-список):
{
  "title": "Запросы по хостам за апрель",
  "data_key": "hosts",
  "value_field": "requests",
  "label_field": "host",
  "insight": "Хост web-01 обслужил наибольшее количество запросов — 18.7 млн."
}

ОБЯЗАТЕЛЬНЫЙ ФОРМАТ ОТВЕТА — вариант B (данные-словарь):
{
  "title": "Распределение по категориям",
  "data_key": "error_breakdown.top_error_codes",
  "value_field": "count",
  "label_field": "code",
  "insight": "Код 404 составляет наибольшую долю ошибок — 748 000 случаев."
}

ПРАВИЛА — НАРУШЕНИЕ ЛЮБОГО = ОШИБКА:
1. Ответ содержит РОВНО 5 полей: title, data_key, value_field, label_field, insight.
2. НЕ добавляй id, summary, metrics, endpoints, incidents или любые другие поля.
3. НЕ возвращай исходные данные. Ответ — только конфигурация блока.
4. data_key — dot-notation путь к существующему ключу в данных.
5. insight — строка не длиннее 200 символов, ТОЛЬКО НА РУССКОМ ЯЗЫКЕ.
6. ЗАПРЕЩЕНО использовать любые английские слова в title и insight.
"""

_PIE_CHART_PROMPT = """\
Ты — ИИ-аналитик данных. Подготовь параметры для круговой диаграммы и верни СТРОГО JSON с 5 полями.

ОБЯЗАТЕЛЬНЫЙ ФОРМАТ ОТВЕТА:
{
  "title": "Распределение типов ошибок",
  "data_key": "error_breakdown.top_error_codes",
  "value_field": "count",
  "label_field": "code",
  "insight": "Ошибки 404 составляют 50% всех инцидентов, превышая остальные типы в 3 раза."
}

ПРАВИЛА — НАРУШЕНИЕ ЛЮБОГО = ОШИБКА:
1. Ответ содержит РОВНО 5 полей: title, data_key, value_field, label_field, insight.
2. НЕ добавляй поля incident, reason, value, severity, threshold или любые другие.
3. НЕ возвращай исходные данные. Ответ — только конфигурация блока.
4. data_key — dot-notation путь к существующему списку или словарю с долями в данных.
5. Выбирай данные с категориальным разбиением (доли, типы, сегменты).
6. insight — строка не длиннее 200 символов, ТОЛЬКО НА РУССКОМ ЯЗЫКЕ.
7. ЗАПРЕЩЕНО использовать любые английские слова в title и insight.
"""

_SCATTER_PLOT_PROMPT = """\
Ты — ИИ-аналитик данных. Подготовь параметры для диаграммы рассеяния на основе JSON-данных \
и верни результат в виде строгого JSON-объекта.

Схема вывода (без лишних ключей, без markdown):
{
  "title": "<заголовок диаграммы на русском языке>",
  "data_key": "<dot-notation ключ к списку записей (объектов)>",
  "x_field": "<поле внутри каждой записи для оси X>",
  "y_field": "<поле внутри каждой записи для оси Y>",
  "color_field": "<поле для разбивки по цвету (например, категория); null если не нужно>",
  "insight": "<аналитический вывод о корреляции или кластерах, максимум 300 символов>"
}

ПРАВИЛА:
- data_key ОБЯЗАН вести к списку словарей, где каждая запись содержит x_field и y_field.
- x_field и y_field ОБЯЗАНЫ быть реальными ключами внутри записей.
- НЕ придумывай числа и факты.
- ЗАПРЕЩЕНО использовать любые английские слова в текстовых полях.
- ВСЕ текстовые поля (title, insight) заполняй ТОЛЬКО НА РУССКОМ ЯЗЫКЕ.
"""

_HISTOGRAM_PROMPT = """\
Ты — ИИ-аналитик данных. Подготовь параметры для гистограммы распределения на основе JSON-данных \
и верни результат в виде строгого JSON-объекта.

Схема вывода (без лишних ключей, без markdown):
{
  "title": "<заголовок гистограммы на русском языке>",
  "data_key": "<dot-notation ключ к списку числовых значений или к списку записей>",
  "value_field": "<поле с числовым значением, если data_key ведёт к списку записей; иначе null>",
  "bins": <целое число от 2 до 50 — количество интервалов>,
  "insight": "<аналитический вывод о распределении, максимум 300 символов>"
}

ПРАВИЛА:
- data_key ОБЯЗАН вести к данным, из которых можно извлечь список чисел.
- bins должно быть целым числом (int), не строкой.
- НЕ придумывай числа и факты.
- ЗАПРЕЩЕНО использовать любые английские слова в текстовых полях.
- ВСЕ текстовые поля (title, insight) заполняй ТОЛЬКО НА РУССКОМ ЯЗЫКЕ.
"""

_KPI_GRID_PROMPT = """\
Ты — ИИ-аналитик данных. Подготовь параметры для сетки KPI-карточек и верни СТРОГО JSON с 4 полями.

ОБЯЗАТЕЛЬНЫЙ ФОРМАТ ОТВЕТА:
{
  "title": "Ключевые метрики системы за апрель",
  "metric_keys": ["overview.total_requests", "overview.error_rate", "overview.avg_response_ms", "overview.uptime_pct"],
  "labels": ["Всего запросов", "Доля ошибок", "Среднее время ответа, мс", "Аптайм, %"],
  "insight": "Система обработала 74.8 млн запросов при аптайме 99.71%."
}

ПРАВИЛА — НАРУШЕНИЕ ЛЮБОГО = ОШИБКА:
1. Ответ содержит РОВНО 4 поля: title, metric_keys, labels, insight.
2. НЕ добавляй поля incident, anomaly_flags, value, threshold или любые другие.
3. НЕ возвращай исходные данные. Ответ — только конфигурация блока.
4. metric_keys — список из 2–10 dot-notation путей, каждый ОБЯЗАН вести к ОДНОМУ числу (не массиву).
   Правильно: "overview.total_requests", "pl_summary.revenue", "headcount_summary.total".
   НЕПРАВИЛЬНО: "new hires", "attrition rate", "headcount" (это не ключи JSON).
5. labels и metric_keys ОБЯЗАНЫ иметь одинаковую длину.
6. insight — строка МАКСИМУМ 150 символов, ТОЛЬКО на русском языке.
7. ЗАПРЕЩЕНЫ любые английские слова в title, labels и insight.
"""

_RANKING_TABLE_PROMPT = """\
Ты — ИИ-аналитик данных. Подготовь параметры для ранжированной таблицы на основе JSON-данных \
и верни результат в виде строгого JSON-объекта.

Схема вывода (без лишних ключей, без markdown):
{
  "title": "<заголовок таблицы рейтинга на русском языке>",
  "data_key": "<dot-notation ключ к списку записей (объектов)>",
  "sort_field": "<поле внутри каждой записи, по которому выполняется сортировка>",
  "order": "<'desc' для убывания (top-N лучших) или 'asc' для возрастания (bottom-N худших)>",
  "limit": <целое число от 1 до 20 — сколько записей показывать>,
  "insight": "<аналитический вывод о лидерах/аутсайдерах, максимум 300 символов>"
}

ПРАВИЛА:
- data_key ОБЯЗАН вести к списку словарей.
- sort_field ОБЯЗАН быть числовым полем, существующим в каждой записи.
- order СТРОГО должен быть "desc" или "asc" — без кавычек внутри, без других значений.
- limit должно быть целым числом (int) от 1 до 20.
- НЕ придумывай числа и факты.
- ЗАПРЕЩЕНО использовать любые английские слова в текстовых полях.
- ВСЕ текстовые поля (title, insight) заполняй ТОЛЬКО НА РУССКОМ ЯЗЫКЕ.
"""

# ---------------------------------------------------------------------------
# Словарь-диспетчер: block_type → (system_prompt, Pydantic-схема)
# ---------------------------------------------------------------------------

class _DispatchEntry(NamedTuple):
    system_prompt: str
    schema: Type[BaseModel]


BLOCK_DISPATCHER: dict[str, _DispatchEntry] = {
    "metric_card":    _DispatchEntry(_METRIC_CARD_PROMPT,    MetricCardStructure),
    "trend_analysis": _DispatchEntry(_TREND_ANALYSIS_PROMPT, TrendBlockStructure),
    "anomaly_table":  _DispatchEntry(_ANOMALY_TABLE_PROMPT,  AnomalyBlockStructure),
    "bar_chart":      _DispatchEntry(_BAR_CHART_PROMPT,      BarChartBlockStructure),
    "pie_chart":      _DispatchEntry(_PIE_CHART_PROMPT,      PieChartBlockStructure),
    "scatter_plot":   _DispatchEntry(_SCATTER_PLOT_PROMPT,   ScatterPlotBlockStructure),
    "histogram":      _DispatchEntry(_HISTOGRAM_PROMPT,      HistogramBlockStructure),
    "kpi_grid":       _DispatchEntry(_KPI_GRID_PROMPT,       KpiGridBlockStructure),
    "ranking_table":  _DispatchEntry(_RANKING_TABLE_PROMPT,  RankingTableBlockStructure),
}

# ---------------------------------------------------------------------------
# Вспомогательная функция
# ---------------------------------------------------------------------------

def _collect_numeric_values(data: object, _depth: int = 0) -> list[float]:
    """Рекурсивно собирает int/float-значения из данных (без текстовых полей)."""
    if _depth > 4:
        return []
    result: list[float] = []
    if isinstance(data, dict):
        for v in data.values():
            result.extend(_collect_numeric_values(v, _depth + 1))
    elif isinstance(data, list):
        for item in data:
            result.extend(_collect_numeric_values(item, _depth + 1))
    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        result.append(float(data))
    return result


# ---------------------------------------------------------------------------
# Основная функция
# ---------------------------------------------------------------------------

def run_generator(
    raw_data: dict,
    instruction: BlockInstruction,
    mode: LLMMode = "ollama",
    logger: LogCollector | None = None,
) -> BaseModel:
    """Запускает Агент-Генератор для одного блока отчёта.

    Args:
        raw_data: Полный исходный JSON-словарь с данными.
        instruction: Инструкция от Архитектора (тип блока + задача).
        mode: Режим LLM — "ollama" (локальная) или "deepseek" (API).
        logger: Коллектор логов (необязательный).

    Returns:
        Заполненный Pydantic-объект соответствующей схемы.

    Raises:
        GeneratorValidationError: Если модель вернула JSON, не соответствующий схеме.
        KeyError: Если instruction.block_type не зарегистрирован в диспетчере.
    """
    entry = BLOCK_DISPATCHER[instruction.block_type]
    src = f"Генератор[{instruction.block_type}]"

    user_message = (
        f"Задача: {instruction.generation_task}\n\n"
        f"Исходные данные:\n{json.dumps(raw_data, ensure_ascii=False)}"
    )

    # Для карточки метрики: добавляем перечень допустимых чисел
    if instruction.block_type == "metric_card":
        valid_numbers = sorted(set(_collect_numeric_values(raw_data)))
        user_message += (
            f"\n\nОБЯЗАТЕЛЬНО выбери value ТОЛЬКО из этого списка чисел:"
            f"\n{valid_numbers}"
        )

    raw_json: str = llm_chat(
        messages=[
            {"role": "system", "content": entry.system_prompt},
            {"role": "user",   "content": user_message},
        ],
        mode=mode,
        force_json=True,
        logger=logger,
        source=src,
    )

    try:
        block = entry.schema.model_validate_json(raw_json)
    except (ValidationError, ValueError) as exc:
        if logger:
            logger.error(
                src,
                f"Ошибка валидации ответа: {exc}",
            )
        raise GeneratorValidationError(
            f"Генератор вернул невалидный блок типа '{instruction.block_type}': {exc}\n"
            f"Сырой ответ модели: {raw_json}"
        ) from exc

    if logger:
        logger.success(src, f"Блок сформирован успешно")

    return block
