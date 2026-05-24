from __future__ import annotations

import json
import re
from pathlib import Path


def load_json(path: str) -> dict:
    """Загружает и парсит JSON-файл по указанному пути."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Невалидный JSON в файле '{path}': {exc}") from exc


def extract_all_numbers(data: dict | list) -> set[float]:
    """Рекурсивно собирает все числа из JSON-структуры.

    Извлекает числа как из числовых полей (int/float), так и из строк
    (например, "threshold 6.5"), чтобы избежать ложных срабатываний верификатора.
    Возвращает множество float — эталонный набор для проверки на галлюцинации.
    """
    numbers: set[float] = set()

    if isinstance(data, dict):
        for value in data.values():
            numbers |= extract_all_numbers(value)
    elif isinstance(data, list):
        for item in data:
            numbers |= extract_all_numbers(item)
    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        numbers.add(float(data))
    elif isinstance(data, str):
        for match in re.findall(r"[-+]?\d*\.\d+|\d+", data):
            numbers.add(float(match))

    return numbers


def get_json_skeleton(data: dict) -> dict:
    """Возвращает мета-структуру словаря верхнего уровня: ключи → тип значения.

    Для вложенных dict рекурсивно строит скелет.
    Для списков указывает тип первого элемента (или 'list[empty]').
    Позволяет Агенту-Архитектору понять схему данных без чтения всех значений.
    """
    skeleton: dict = {}

    for key, value in data.items():
        if isinstance(value, dict):
            skeleton[key] = get_json_skeleton(value)
        elif isinstance(value, list):
            if not value:
                skeleton[key] = "list[empty]"
            elif isinstance(value[0], dict):
                skeleton[key] = f"list[dict] ({len(value)} items, keys: {list(value[0].keys())})"
            else:
                skeleton[key] = f"list[{type(value[0]).__name__}] ({len(value)} items)"
        else:
            skeleton[key] = type(value).__name__

    return skeleton
