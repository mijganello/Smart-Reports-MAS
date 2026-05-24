from __future__ import annotations

from pydantic import BaseModel

from agents.architect import run_architect
from agents.generator import GeneratorValidationError, run_generator
from agents.verifier import run_verifier
from data_loader import extract_all_numbers
from schemas import ReportPlan

_MAX_RETRIES = 3


class ErrorBlockStructure(BaseModel):
    """Заглушка, помещаемая в финальный список блоков вместо провалившегося блока.

    Фронтенд отображает её как предупреждение об ошибке верификации.
    """
    block_type: str = "error"
    error_message: str


def run_pipeline(
    raw_data: dict,
    user_prompt: str,
) -> tuple[str, list[BaseModel]]:
    """Оркестрирует полный цикл генерации отчёта.

    Шаги:
    1. Собрать эталонный сет чисел из исходных данных.
    2. Агент-Архитектор составляет план (ReportPlan).
    3. Для каждого блока плана:
       - До _MAX_RETRIES попыток вызвать Агент-Генератор.
       - Каждый результат проверяется Агентом-Верификатором.
       - При успехе блок добавляется в финальный список.
       - При исчерпании попыток добавляется ErrorBlockStructure.
    4. Возвращает (report_title, final_blocks).

    Args:
        raw_data: Исходный JSON-словарь с данными.
        user_prompt: Аналитический запрос пользователя.

    Returns:
        Кортеж (заголовок отчёта, список верифицированных блоков).
    """
    source_numbers: set[float] = extract_all_numbers(raw_data)

    plan: ReportPlan = run_architect(raw_data, user_prompt)

    final_blocks: list[BaseModel] = []

    for instruction in plan.blocks:
        last_error: str = "Неизвестная ошибка"

        for retry in range(_MAX_RETRIES):
            try:
                block = run_generator(raw_data, instruction)
            except (GeneratorValidationError, Exception) as exc:
                last_error = str(exc)
                continue

            verification = run_verifier(block, source_numbers)

            if verification.valid:
                final_blocks.append(block)
                break
            else:
                last_error = verification.error_message or last_error
        else:
            # Все попытки исчерпаны — кладём заглушку
            final_blocks.append(
                ErrorBlockStructure(
                    block_type="error",
                    error_message=(
                        f"Блок '{instruction.block_type}' не прошёл верификацию "
                        f"после {_MAX_RETRIES} попыток. Последняя ошибка: {last_error}"
                    ),
                )
            )

    return plan.report_title, final_blocks
