from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

# ---------------------------------------------------------------------------
# Типы и метаданные уровней
# ---------------------------------------------------------------------------

LogLevel = Literal["info", "success", "warning", "error", "debug", "llm", "verify"]

_LEVEL_META: dict[str, tuple[str, str, str]] = {
    # level  → (icon, hex-color, label)
    "info":    ("ℹ️",  "#4A90D9", "INFO"),
    "success": ("✅",  "#27AE60", "OK"),
    "warning": ("⚠️",  "#E67E22", "WARN"),
    "error":   ("❌",  "#E74C3C", "ERROR"),
    "debug":   ("🔍",  "#7F8C8D", "DEBUG"),
    "llm":     ("🤖",  "#8E44AD", "LLM"),
    "verify":  ("🔎",  "#2980B9", "VERIFY"),
}

# ---------------------------------------------------------------------------
# Запись лога
# ---------------------------------------------------------------------------

@dataclass
class LogEntry:
    timestamp: datetime
    level: LogLevel
    source: str
    message: str
    detail: str | None = None

    @property
    def icon(self) -> str:
        return _LEVEL_META.get(self.level, ("ℹ️", "#000", "INFO"))[0]

    @property
    def color(self) -> str:
        return _LEVEL_META.get(self.level, ("ℹ️", "#4A90D9", "INFO"))[1]

    @property
    def label(self) -> str:
        return _LEVEL_META.get(self.level, ("ℹ️", "#4A90D9", "INFO"))[2]

    @property
    def time_str(self) -> str:
        return self.timestamp.strftime("%H:%M:%S.%f")[:-3]


# ---------------------------------------------------------------------------
# Коллектор
# ---------------------------------------------------------------------------

class LogCollector:
    """Накапливает структурированные записи логов в памяти."""

    def __init__(self) -> None:
        self._start: datetime = datetime.now()
        self.entries: list[LogEntry] = []

    # -----------------------------------------------------------------------
    # Методы записи
    # -----------------------------------------------------------------------

    def _add(
        self,
        level: LogLevel,
        source: str,
        message: str,
        detail: str | None = None,
    ) -> None:
        self.entries.append(
            LogEntry(
                timestamp=datetime.now(),
                level=level,
                source=source,
                message=message,
                detail=detail,
            )
        )

    def info(self, source: str, message: str, detail: str | None = None) -> None:
        self._add("info", source, message, detail)

    def success(self, source: str, message: str, detail: str | None = None) -> None:
        self._add("success", source, message, detail)

    def warning(self, source: str, message: str, detail: str | None = None) -> None:
        self._add("warning", source, message, detail)

    def error(self, source: str, message: str, detail: str | None = None) -> None:
        self._add("error", source, message, detail)

    def debug(self, source: str, message: str, detail: str | None = None) -> None:
        self._add("debug", source, message, detail)

    def llm(self, source: str, message: str, detail: str | None = None) -> None:
        self._add("llm", source, message, detail)

    def verify(self, source: str, message: str, detail: str | None = None) -> None:
        self._add("verify", source, message, detail)

    # -----------------------------------------------------------------------
    # Агрегаты
    # -----------------------------------------------------------------------

    @property
    def llm_call_count(self) -> int:
        return sum(1 for e in self.entries if e.level == "llm")

    @property
    def error_count(self) -> int:
        return sum(1 for e in self.entries if e.level == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for e in self.entries if e.level == "warning")

    @property
    def success_count(self) -> int:
        return sum(1 for e in self.entries if e.level == "success")

    @property
    def elapsed_ms(self) -> int:
        delta = datetime.now() - self._start
        return int(delta.total_seconds() * 1000)
