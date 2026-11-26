"""Автоперезапуск бота после критических ошибок.

Задача: падение распознавания, драйвера окна или OpenCV не должно требовать ручного
вмешательства и не должно обнулять сессию. Ловим всё, кроме Ctrl+C и явного выхода
(SystemExit), и перезапускаем main() с растущей паузой.

Модуль намеренно без зависимостей (никаких cv2/ctypes), чтобы его можно было
тестировать на любой машине.
"""
from __future__ import annotations

import time

RESTART_MAX = 3          # сколько раз перезапускать после критической ошибки
RESTART_DELAY = 5.0      # пауза перед первым перезапуском, секунд
_RESTART_DELAY_MAX = 60.0


def run_supervised(main, logger=None, max_restarts=RESTART_MAX,
                   delay=RESTART_DELAY, sleep=time.sleep, out=print):
    """Запустить main() и перезапускать его при критических ошибках.

    Возвращает код выхода: 0 — обычное завершение, 130 — Ctrl+C,
    1 — перезапуски закончились.
    """
    attempt = 0
    while True:
        try:
            return main()
        except KeyboardInterrupt:
            if logger:
                logger.info("Остановлено пользователем (Ctrl+C)")
            return 130
        except SystemExit:
            raise
        except BaseException as exc:  # noqa: BLE001 — критическая ошибка ловится здесь
            attempt += 1
            if logger:
                logger.exception("Критическая ошибка: %s", exc)
            if attempt > max_restarts:
                if logger:
                    logger.error("Перезапусков было %s — останавливаюсь. Причина: %s",
                                 max_restarts, exc)
                return 1
            pause = min(delay * attempt, _RESTART_DELAY_MAX)
            out(f"\n[!] Критическая ошибка: {exc}")
            out(f"[!] Перезапуск {attempt}/{max_restarts} через {pause:.0f} с...")
            try:
                sleep(pause)
            except KeyboardInterrupt:
                return 130
