"""Глушит служебные сообщения библиотек, которые не влияют на работу бота.

Почему модуль нужен отдельно: ultralytics пишет про `half` не через `warnings.warn`,
а через **логирование** (`LOGGER.warning(...)`). Поэтому `warnings.filterwarnings`
на него не действует — в консоли оставалось:

    WARNING 'half' is deprecated and will be removed in the future. Use 'quantize' instead.

Здесь закрыты оба канала: и `warnings`, и `logging`.
"""
from __future__ import annotations

import logging
import re
import warnings

_HALF_PATTERNS = (
    r".*'half' is deprecated.*",
    r".*half is deprecated.*",
    r".*Half precision.*",
    r".*Use 'quantize' instead.*",
)
_LOG_RE = re.compile(r"half.*deprecated|deprecated.*half|use 'quantize'", re.IGNORECASE)


class DropHalfDeprecated(logging.Filter):
    """Выбрасывает записи лога про устаревший `half`, остальное пропускает."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 — криво отформатированное сообщение не наше дело
            return True
        return not _LOG_RE.search(message)


_applied = False


def apply() -> None:
    """Поставить фильтры (можно вызывать сколько угодно раз — повтор безопасен)."""
    global _applied

    for pattern in _HALF_PATTERNS:
        warnings.filterwarnings("ignore", message=pattern)
    warnings.filterwarnings("ignore", category=FutureWarning, module="ultralytics.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="torch.*")

    if _applied:
        return
    _applied = True
    drop = DropHalfDeprecated()
    for name in ("", "ultralytics", "ultralytics.utils", "torch", "PIL"):
        logger = logging.getLogger(name)
        logger.addFilter(drop)
