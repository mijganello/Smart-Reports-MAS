"""Модуль бенчмарка: сравнение наивного метода и мультиагентного пайплайна.

Использование из командной строки:
    python benchmark.py tests/fixtures/sales.json --prompt "дай общую сводку" --mode deepseek --runs 3
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import ollama
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

from data_loader import extract_all_numbers
from llm_client import LLMMode
from llm_client import chat as llm_chat
from pipeline import ErrorBlockStructure
from pipeline import run_pipeline

_ROUNDING_TOLERANCE = 0.01
_OLLAMA_MODEL = "llama3:8b"
_PREVIEW_LENGTH = 400
_DEFAULT_OUTPUT_FILE = Path("benchmark_results.json")

_NAIVE_SYSTEM_PROMPT = (
    "Ты — аналитик данных. Тебе предоставлены данные в формате JSON. "
    "Проанализируй их и подготовь краткий аналитический отчёт на русском языке."
)


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def _extract_numbers_from_text(text: str) -> set[float]:
    """Извлекает все числа из текстовой строки."""
    return {float(m) for m in re.findall(r"[-+]?\d*\.\d+|\d+", text)}


def _count_hallucinations(text: str, source_numbers: set[float]) -> list[float]:
    """Возвращает числа из text, отсутствующие в source_numbers (с допуском 0.01)."""
    hallucinations: list[float] = []
    for number in _extract_numbers_from_text(text):
        is_known = any(abs(number - s) < _ROUNDING_TOLERANCE for s in source_numbers)
        if not is_known:
            hallucinations.append(number)
    return hallucinations


def _pipeline_blocks_to_text(blocks: list[BaseModel]) -> str:
    """Сериализует список блоков в текстовую строку для подсчёта галлюцинаций."""
    if not blocks:
        return ""
    parts: list[str] = []
    for block in blocks:
        try:
            parts.append(block.model_dump_json())
        except Exception:
            parts.append(str(block))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Структуры данных
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    method: str
    run_index: int
    elapsed_sec: float
    hallucinated_numbers: list[float]
    hallucination_count: int
    structure_failures: int
    output_text_length: int
    raw_output_preview: str


@dataclass
class BenchmarkReport:
    raw_data_keys: list[str]
    user_prompt: str
    n_runs: int
    source_numbers_count: int
    naive_runs: list[RunResult] = field(default_factory=list)
    pipeline_runs: list[RunResult] = field(default_factory=list)
    naive_avg_time_sec: float = 0.0
    pipeline_avg_time_sec: float = 0.0
    naive_avg_hallucinations: float = 0.0
    pipeline_avg_hallucinations: float = 0.0
    naive_avg_failures: float = 0.0
    pipeline_avg_failures: float = 0.0
    speedup_ratio: float = 0.0


# ---------------------------------------------------------------------------
# Сохранение
# ---------------------------------------------------------------------------

def _save_results(report: BenchmarkReport, path: Path | str) -> None:
    """Добавляет результаты бенчмарка в JSON-файл (список записей)."""
    path = Path(path)
    try:
        existing: list[Any] = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(existing, list):
            existing = []
    except Exception:
        existing = []
    existing.append(asdict(report))
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Методы
# ---------------------------------------------------------------------------

def run_naive_method(data: dict, user_prompt: str, llm_mode: LLMMode = "ollama") -> str:
    """Прямой запрос к LLM без агентов.

    При llm_mode="ollama" использует локальный Ollama (llama3:8b).
    При llm_mode="deepseek" использует DeepSeek API через llm_client.
    """
    messages = [
        {"role": "system", "content": _NAIVE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{user_prompt}\n\nДанные:\n{json.dumps(data, ensure_ascii=False)}"
            ),
        },
    ]
    if llm_mode == "deepseek":
        return llm_chat(messages, mode="deepseek", force_json=False)
    # ollama (default — совместимость с тестами)
    response = ollama.chat(model=_OLLAMA_MODEL, messages=messages)
    return response["message"]["content"]


def run_benchmark(
    raw_data: dict,
    user_prompt: str,
    n_runs: int = 3,
    output_file: Path | str = _DEFAULT_OUTPUT_FILE,
    llm_mode: LLMMode = "ollama",
) -> BenchmarkReport:
    """Прогоняет n_runs итераций naive + pipeline и сохраняет результаты.

    Args:
        raw_data: Исходные данные для анализа.
        user_prompt: Запрос пользователя.
        n_runs: Количество прогонов каждого метода.
        output_file: Файл для сохранения результатов (дополняется).
        llm_mode: "ollama" или "deepseek" — применяется к обоим методам.

    Returns:
        BenchmarkReport со всеми метриками.
    """
    source_numbers = extract_all_numbers(raw_data)
    report = BenchmarkReport(
        raw_data_keys=list(raw_data.keys()),
        user_prompt=user_prompt,
        n_runs=n_runs,
        source_numbers_count=len(source_numbers),
    )

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"Benchmark | запрос: «{user_prompt}» | {n_runs} прогонов | mode={llm_mode}")
    print(f"Эталонных чисел: {len(source_numbers)}")
    print(sep)

    # --- Naive прогоны ---
    for i in range(n_runs):
        print(f"\n[Naive {i + 1}/{n_runs}] ", end="", flush=True)
        t0 = time.perf_counter()
        failures = 0
        output_text = ""
        try:
            output_text = run_naive_method(raw_data, user_prompt, llm_mode=llm_mode)
        except Exception as exc:
            output_text = f"ОШИБКА: {exc}"
            failures = 1
        elapsed = time.perf_counter() - t0
        hallucinations = _count_hallucinations(output_text, source_numbers)
        report.naive_runs.append(RunResult(
            method="naive",
            run_index=i,
            elapsed_sec=round(elapsed, 3),
            hallucinated_numbers=hallucinations,
            hallucination_count=len(hallucinations),
            structure_failures=failures,
            output_text_length=len(output_text),
            raw_output_preview=output_text[:_PREVIEW_LENGTH],
        ))
        print(f"{elapsed:.1f}с | галлюцинаций: {len(hallucinations)}")

    # --- Pipeline прогоны ---
    for i in range(n_runs):
        print(f"\n[Pipeline {i + 1}/{n_runs}] ", end="", flush=True)
        t0 = time.perf_counter()
        failures = 0
        output_text = ""
        try:
            pipeline_result = run_pipeline(raw_data, user_prompt, mode=llm_mode)
            blocks = pipeline_result[1]
            output_text = _pipeline_blocks_to_text(blocks)
            failures = sum(1 for b in blocks if isinstance(b, ErrorBlockStructure))
        except Exception as exc:
            output_text = f"ОШИБКА: {exc}"
            failures = 1
        elapsed = time.perf_counter() - t0
        hallucinations = _count_hallucinations(output_text, source_numbers)
        report.pipeline_runs.append(RunResult(
            method="pipeline",
            run_index=i,
            elapsed_sec=round(elapsed, 3),
            hallucinated_numbers=hallucinations,
            hallucination_count=len(hallucinations),
            structure_failures=failures,
            output_text_length=len(output_text),
            raw_output_preview=output_text[:_PREVIEW_LENGTH],
        ))
        print(f"{elapsed:.1f}с | галлюцинаций: {len(hallucinations)} | ошибок: {failures}")

    # --- Агрегаты ---
    def _avg(runs: list[RunResult], attr: str) -> float:
        if not runs:
            return 0.0
        return round(sum(getattr(r, attr) for r in runs) / len(runs), 3)

    report.naive_avg_time_sec = _avg(report.naive_runs, "elapsed_sec")
    report.pipeline_avg_time_sec = _avg(report.pipeline_runs, "elapsed_sec")
    report.naive_avg_hallucinations = _avg(report.naive_runs, "hallucination_count")
    report.pipeline_avg_hallucinations = _avg(report.pipeline_runs, "hallucination_count")
    report.naive_avg_failures = _avg(report.naive_runs, "structure_failures")
    report.pipeline_avg_failures = _avg(report.pipeline_runs, "structure_failures")
    if report.pipeline_avg_time_sec > 0:
        report.speedup_ratio = round(
            report.naive_avg_time_sec / report.pipeline_avg_time_sec, 3
        )

    _save_results(report, output_file)

    print(f"\n{sep}")
    print("ИТОГ:")
    print(
        f"  Naive:    {report.naive_avg_time_sec:.1f}с  |  "
        f"галлюцинаций: {report.naive_avg_hallucinations:.1f}  |  "
        f"ошибок: {report.naive_avg_failures:.1f}"
    )
    print(
        f"  Pipeline: {report.pipeline_avg_time_sec:.1f}с  |  "
        f"галлюцинаций: {report.pipeline_avg_hallucinations:.1f}  |  "
        f"ошибок: {report.pipeline_avg_failures:.1f}"
    )
    print(f"  Speedup ratio: {report.speedup_ratio}")
    print(sep)

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    from data_loader import load_json

    parser = argparse.ArgumentParser(description="Benchmark: Naive vs Pipeline")
    parser.add_argument("data_file", help="Путь к JSON-файлу с данными")
    parser.add_argument("--prompt", default="дай общую сводку", help="Запрос пользователя")
    parser.add_argument("--runs", type=int, default=3, help="Количество прогонов")
    parser.add_argument("--mode", choices=["ollama", "deepseek"], default="ollama")
    parser.add_argument("--output", default="benchmark_results.json")
    args = parser.parse_args()

    data = load_json(args.data_file)
    run_benchmark(
        data,
        args.prompt,
        n_runs=args.runs,
        output_file=args.output,
        llm_mode=args.mode,
    )
