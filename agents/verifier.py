from __future__ import annotations

import re

from pydantic import BaseModel, ValidationError

from log_collector import LogCollector
from schemas import VerificationResult

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"[-+]?\d*\.\d+|\d+")
_ROUNDING_TOLERANCE = 0.01

# Текстовые поля, которые могут содержать «встроенные» числа-галлюцинации
# insight намеренно исключён: это человекочитаемая аналитическая сводка,
# в которой числа могут быть округлены/сокращены (например, «312,5 млн»)
_TEXT_FIELDS_WITH_NUMBERS = ("ai_interpretation", "justification")

# Поля-конфиги (не факты из данных): пропускаем при числовой верификации
_CONFIG_NUMERIC_FIELDS = frozenset({"bins", "limit"})


# ---------------------------------------------------------------------------
# Вспомогательная функция
# ---------------------------------------------------------------------------

def extract_numbers_from_text(text: str) -> set[float]:
    """Извлекает все числа из строки с помощью регулярного выражения.

    Returns:
        Множество float — все числа, найденные в тексте.
    """
    return {float(m) for m in _NUMBER_RE.findall(text)}


# ---------------------------------------------------------------------------
# Основная функция
# ---------------------------------------------------------------------------

def run_verifier(
    block: BaseModel,
    source_numbers: set[float],
    logger: LogCollector | None = None,
) -> VerificationResult:
    """Верифицирует сгенерированный блок на отсутствие галлюцинаций.

    Алгоритм:
    1. Синтаксическая валидность через model_validate (повторная проверка).
    2. Сбор числовых значений из полей float/int блока.
    3. Сбор чисел из текстовых полей (ai_interpretation, justification).
    4. Для каждого числа — проверка наличия в source_numbers с допуском 0.01.
    5. Первое «чужое» число → VerificationResult(valid=False, ...).

    Args:
        block: Сгенерированный Pydantic-объект блока.
        source_numbers: Эталонное множество float из исходного JSON.

    Returns:
        VerificationResult с флагом valid и опциональным сообщением об ошибке.
    """
    block_type = type(block).__name__
    src = f"Верификатор[{block_type}]"

    # Шаг 1: синтаксическая валидность
    try:
        block.model_validate(block.model_dump())
    except ValidationError as exc:
        if logger:
            logger.error(src, f"Ошибка валидации структуры блока: {exc}")
        return VerificationResult(
            valid=False,
            error_message=f"Ошибка валидации структуры блока: {exc}",
        )

    block_numbers: set[float] = set()

    # Шаг 2: числовые поля блока (int / float, не bool)
    for field_name, field_info in type(block).model_fields.items():
        if field_name in _CONFIG_NUMERIC_FIELDS:
            continue
        value = getattr(block, field_name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            block_numbers.add(float(value))

    # Шаг 3: числа из текстовых полей
    for field_name in _TEXT_FIELDS_WITH_NUMBERS:
        value = getattr(block, field_name, None)
        if isinstance(value, str):
            block_numbers |= extract_numbers_from_text(value)

    # Шаг 4-5: проверка каждого числа по эталонному сету
    if logger:
        logger.verify(
            src,
            f"Проверка {len(block_numbers)} чисел на галлюцинации",
            detail=f"Числа блока: {sorted(block_numbers)}",
        )
    for number in block_numbers:
        is_known = any(
            abs(number - source) < _ROUNDING_TOLERANCE
            for source in source_numbers
        )
        # Разрешаем процентное представление: 4.0 соответствует 0.04 в источнике
        if not is_known and number >= 1.0:
            is_known = any(
                abs(number / 100.0 - source) < _ROUNDING_TOLERANCE
                for source in source_numbers
            )
        if not is_known:
            if logger:
                logger.warning(
                    src,
                    f"Галлюцинация: неизвестное число {number}",
                )
            return VerificationResult(
                valid=False,
                error_message=(
                    f"Фактологическая галлюцинация: обнаружено неизвестное число {number}"
                ),
            )

    if logger:
        logger.verify(src, "Верификация пройдена — галлюцинаций не обнаружено")
    return VerificationResult(valid=True, error_message=None)
