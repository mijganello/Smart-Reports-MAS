from __future__ import annotations

import json

import ollama
from pydantic import ValidationError

from data_loader import get_json_skeleton
from schemas import ReportPlan

# ---------------------------------------------------------------------------
# Кастомное исключение
# ---------------------------------------------------------------------------

class ArchitectValidationError(Exception):
    """Выбрасывается, когда ответ Ollama не соответствует схеме ReportPlan."""


# ---------------------------------------------------------------------------
# Системный промпт
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
Ты — ИИ-Архитектор данных. Твоя единственная задача — проанализировать структуру \
JSON-набора данных и запрос пользователя, затем сформировать структурированный \
план отчёта в строгом формате JSON.

ПРАВИЛА:
1. Выводи ТОЛЬКО валидный JSON-объект — без markdown, без пояснений, без обратных кавычек.
2. JSON должен строго соответствовать этой схеме:
   {
     "report_title": "<краткий заголовок отчёта, отражающий запрос пользователя>",
     "blocks": [
       {
         "block_type": "<одно из: metric_card | trend_analysis | anomaly_table | bar_chart | pie_chart | scatter_plot | histogram | kpi_grid | ranking_table>",
         "generation_task": "<точная инструкция для Агента-Генератора: \
что найти/вычислить/проанализировать в исходных данных>"
       }
     ]
   }
3. Выбирай тип блока по смыслу запроса:
   - «Покажи проблемы» / «аномалии» / «issues»      → anomaly_table
   - «Дай сводку» / «summary» / «overview»           → metric_card или kpi_grid
   - «Тренд» / «динамика» / «trend» / «over time»    → trend_analysis
   - «Сравни категории» / «по отделам»               → bar_chart
   - «Состав» / «доли» / «структура»                 → pie_chart
   - «Корреляция» / «зависимость между»              → scatter_plot
   - «Распределение» / «диапазон значений»           → histogram
   - «Несколько ключевых метрик» / «основные KPI»    → kpi_grid
   - «Топ» / «рейтинг» / «лучшие/худшие»             → ranking_table
4. Включай от 2 до 6 блоков. При широком запросе чередуй типы.
5. Каждый generation_task должен быть самодостаточной инструкцией, ссылающейся \
on конкретные ключи из скелета данных — у Агента-Генератора нет другого контекста.
   - Для блоков типа anomaly_table: если в скелете присутствует ключ 'anomaly_flags', \
ОБЯЗАТЕЛЬНО укажи в generation_task «использовать ключи из поля anomaly_flags».
6. ВСЕ текстовые поля (report_title, generation_task) пиши ТОЛЬКО НА РУССКОМ ЯЗЫКЕ.
"""

# ---------------------------------------------------------------------------
# Основная функция
# ---------------------------------------------------------------------------

def run_architect(raw_data: dict, user_prompt: str) -> ReportPlan:
    """Запускает Агент-Архитектор.

    Args:
        raw_data: Исходный JSON-словарь с данными.
        user_prompt: Запрос пользователя на естественном языке.

    Returns:
        Валидный объект ReportPlan.

    Raises:
        ArchitectValidationError: Если модель вернула JSON, не соответствующий схеме.
    """
    skeleton = get_json_skeleton(raw_data)
    skeleton_text = json.dumps(skeleton, ensure_ascii=False, indent=2)

    user_message = (
        f"Скелет данных:\n{skeleton_text}\n\n"
        f"Запрос пользователя: {user_prompt}"
    )

    response = ollama.chat(
        model="llama3:8b",
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        format="json",
    )

    raw_json: str = response["message"]["content"]

    try:
        plan = ReportPlan.model_validate_json(raw_json)
    except (ValidationError, ValueError) as exc:
        raise ArchitectValidationError(
            f"Архитектор вернул невалидный план: {exc}\n"
            f"Сырой ответ модели: {raw_json}"
        ) from exc

    return plan
