from __future__ import annotations

from pydantic import BaseModel

from agents.architect import run_architect
from agents.generator import GeneratorValidationError, run_generator
from agents.verifier import run_verifier
from data_loader import extract_all_numbers
from llm_client import LLMMode
from log_collector import LogCollector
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
    mode: LLMMode = "ollama",
) -> tuple[str, list[BaseModel], LogCollector]:
    """Оркестрирует полный цикл генерации отчёта.

    Шаги:
    1. Собрать эталонный сет чисел из исходных данных.
    2. Агент-Архитектор составляет план (ReportPlan).
    3. Для каждого блока плана:
       - До _MAX_RETRIES попыток вызвать Агент-Генератор.
       - Каждый результат проверяется Агентом-Верификатором.
       - При успехе блок добавляется в финальный список.
       - При исчерпании попыток добавляется ErrorBlockStructure.
    4. Возвращает (report_title, final_blocks, logger).

    Args:
        raw_data: Исходный JSON-словарь с данными.
        user_prompt: Аналитический запрос пользователя.
        mode: Режим LLM — "ollama" (локальная) или "deepseek" (API).

    Returns:
        Кортеж (заголовок отчёта, список верифицированных блоков, коллектор логов).
    """
    logger = LogCollector()
    source_numbers: set[float] = extract_all_numbers(raw_data)

    logger.info(
        "Пайплайн",
        f"Начало обработки запроса: «{user_prompt[:80]}»",
        detail=f"Режим LLM: {mode} | Эталонных чисел: {len(source_numbers)}",
    )

    plan: ReportPlan = run_architect(raw_data, user_prompt, mode=mode, logger=logger)

    logger.info("Пайплайн", f"План получен: {len(plan.blocks)} блоков к генерации")

    final_blocks: list[BaseModel] = []

    for instruction in plan.blocks:
        last_error: str = "Неизвестная ошибка"

        for retry in range(_MAX_RETRIES):
            if retry > 0 and logger:
                logger.warning(
                    "Пайплайн",
                    f"Повторная попытка {retry + 1}/{_MAX_RETRIES} для блока '{instruction.block_type}'",
                )
            try:
                block = run_generator(raw_data, instruction, mode=mode, logger=logger)
            except (GeneratorValidationError, Exception) as exc:
                last_error = str(exc)
                continue

            verification = run_verifier(block, source_numbers, logger=logger)

            if verification.valid:
                final_blocks.append(block)
                logger.success(
                    "Пайплайн",
                    f"Блок '{instruction.block_type}' принят верификацией",
                )
                break
            else:
                last_error = verification.error_message or last_error
        else:
            # Все попытки исчерпаны — кладём заглушку
            logger.error(
                "Пайплайн",
                f"Блок '{instruction.block_type}' не прошёл верификацию за {_MAX_RETRIES} попытки",
                detail=f"Последняя ошибка: {last_error}",
            )
            final_blocks.append(
                ErrorBlockStructure(
                    block_type="error",
                    error_message=(
                        f"Блок '{instruction.block_type}' не прошёл верификацию "
                        f"после {_MAX_RETRIES} попыток. Последняя ошибка: {last_error}"
                    ),
                )
            )

    errors = sum(1 for b in final_blocks if isinstance(b, ErrorBlockStructure))
    ok_blocks = len(final_blocks) - errors
    logger.info(
        "Пайплайн",
        f"Готово: успешно {ok_blocks}/{len(final_blocks)} блоков за {logger.elapsed_ms} мс",
    )

    return plan.report_title, final_blocks, logger
