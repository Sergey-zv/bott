"""Ограничение срока сборки: N дней с первого запуска, время берётся из сети.

Идея: сборка, собранная «на 1 день» или «на 7 дней», при первом запуске у покупателя
запоминает момент активации. Дальше при каждом запуске берёт текущее время из сети
(заголовок Date у нескольких сайтов), сравнивает и, если срок вышел, блокирует бота.

Защита от перевода часов назад — «водяной знак»: последнее увиденное время только растёт.
Плюс требуем периодический выход в сеть: если сети нет дольше OFFLINE_LIMIT_HOURS,
сборка просит подключиться (иначе можно было бы жить без интернета бесконечно).

Это НЕ полноценная защита от взлома (её без сервера не бывает): человек с архивом и
головой всё равно найдёт что править. Задача модуля — честный срок для честного
покупателя и минимум поводов для спора.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Эти значения перезаписывает make_timed_build.py при сборке.
# В исходниках DAYS = 0 — значит ограничения нет, бот работает как обычно.
# ---------------------------------------------------------------------------
BUILD_DAYS = 0          # срок в днях (можно дробное: 0.5 = 12 часов)
BUILD_MINUTES = 0       # срок в минутах; если задан — он важнее BUILD_DAYS
BUILD_ID = "source"
BUILD_HMAC_KEY = ""
SELF_DESTRUCT = "stop"          # "stop" | "wipe"
OFFLINE_LIMIT_HOURS = 48        # сколько можно работать без единого выхода в сеть

ROOT = Path(__file__).resolve().parent
# Состояние дублируется в три места: в папке сборки и в двух пользовательских папках.
# Так «распаковал заново в другую папку» не сбрасывает срок: копия в профиле остаётся.
STATE_DIRS = [
    ROOT / "license",
    Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ArchBot",
    Path(os.environ.get("APPDATA", Path.home())) / "ArchBot",
]
STATE_NAME = "timelock.json"

TIME_SOURCES = (
    "https://www.google.com",
    "https://www.cloudflare.com",
    "https://ya.ru",
    "https://mail.ru",
)
NET_TIMEOUT = 6.0


# ---------------------------------------------------------------------------
# время
# ---------------------------------------------------------------------------
def now_local() -> datetime:
    return datetime.now(timezone.utc)


def now_network() -> datetime | None:
    """Текущее время из сети: берём заголовок Date любого доступного сайта."""
    for url in TIME_SOURCES:
        try:
            request = urllib.request.Request(url, method="HEAD",
                                             headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=NET_TIMEOUT) as response:
                header = response.headers.get("Date")
            if header:
                return datetime.strptime(header, "%a, %d %b %Y %H:%M:%S %Z").replace(
                    tzinfo=timezone.utc)
        except Exception:  # noqa: BLE001 — нет сети/сайт недоступен, пробуем следующий
            continue
    return None


# ---------------------------------------------------------------------------
# состояние
# ---------------------------------------------------------------------------
def total_minutes() -> float:
    """Срок сборки в минутах. 0 — ограничения нет."""
    if BUILD_MINUTES > 0:
        return float(BUILD_MINUTES)
    return float(BUILD_DAYS) * 1440.0


def human_left(minutes: float) -> str:
    """«осталось» по-человечески: дни, часы или минуты."""
    minutes = max(minutes, 0.0)
    if minutes >= 2880:            # 2 дня и больше
        return f"{minutes / 1440:.1f} дн."
    if minutes >= 60:              # от часа
        return f"{int(minutes // 60)} ч {int(minutes % 60)} мин"
    return f"{int(round(minutes))} мин"


def _sign(payload: str) -> str:
    if not BUILD_HMAC_KEY:
        return ""
    return hmac.new(BUILD_HMAC_KEY.encode(), payload.encode(), hashlib.sha256).hexdigest()


def _payload(data: dict) -> str:
    return json.dumps({k: data[k] for k in sorted(data) if k != "sig"}, sort_keys=True)


def _read_state(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if BUILD_HMAC_KEY and not hmac.compare_digest(data.get("sig", ""), _sign(_payload(data))):
        return None  # файл правили руками — считаем, что состояния нет
    return data


def _write_state(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(data)
    data["sig"] = _sign(_payload(data))
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_state() -> dict | None:
    """Берём самую «позднюю» копию: состояние дублируется в двух местах."""
    best = None
    for directory in STATE_DIRS:
        data = _read_state(directory / STATE_NAME)
        if data is None:
            continue
        if best is None or data.get("last_seen", 0) > best.get("last_seen", 0):
            best = data
    return best


def save_state(data: dict) -> None:
    for directory in STATE_DIRS:
        try:
            _write_state(directory / STATE_NAME, data)
        except Exception:  # noqa: BLE001 — нет прав на запись, но вторая копия есть
            continue


# ---------------------------------------------------------------------------
# основная проверка
# ---------------------------------------------------------------------------
class Status:
    def __init__(self, state: str, message: str = "", days_left: float = 0.0) -> None:
        self.state = state          # ok | expired | needs_net | disabled
        self.message = message
        self.days_left = days_left

    @property
    def ok(self) -> bool:
        return self.state in ("ok", "disabled")

    def __repr__(self) -> str:  # удобно в тестах
        return f"Status({self.state!r}, left={self.days_left:.2f})"


_UNSET = object()


def check(net_time=_UNSET, local_time: datetime | None = None) -> Status:
    """Проверить срок.

    net_time: не передан  — взять время из сети;
              datetime    — использовать это время (тесты);
              None        — сети нет (тесты).
    """
    if total_minutes() <= 0:
        return Status("disabled")

    local = local_time or now_local()
    net = now_network() if net_time is _UNSET else net_time
    current = max(net, local) if net else local

    state = load_state()
    if state is None:
        # первый запуск = активация
        state = {
            "build_id": BUILD_ID,
            "minutes": total_minutes(),
            "days": BUILD_DAYS,
            "first_seen": current.isoformat(),
            "last_seen": current.timestamp(),
            "last_net": current.timestamp() if net else 0.0,
            "runs": 0,
        }
        save_state(state)
        return Status("ok", f"Срок пошёл с этого запуска: "
                            f"{human_left(total_minutes())}", total_minutes() / 1440)

    first_seen = datetime.fromisoformat(state["first_seen"])
    last_seen = float(state.get("last_seen", 0))
    last_net = float(state.get("last_net", 0))

    # перевод часов назад: текущее время не может быть меньше уже виденного
    # (допуск 5 минут — на рассинхрон часов, а не на «отмотать полчаса»)
    if current.timestamp() < last_seen - 300:
        current = datetime.fromtimestamp(last_seen, tz=timezone.utc)

    if net:
        last_net = max(last_net, current.timestamp())
    elif last_net and (current.timestamp() - last_net) > OFFLINE_LIMIT_HOURS * 3600:
        return Status("needs_net",
                      f"Нет связи с интернетом больше {OFFLINE_LIMIT_HOURS} ч. "
                      "Подключитесь к сети и запустите снова.")

    limit = float(state.get("minutes") or total_minutes())
    deadline = first_seen + timedelta(minutes=limit)
    left = (deadline - current).total_seconds() / 86400
    state.update({"last_seen": max(last_seen, current.timestamp()),
                  "last_net": last_net, "runs": int(state.get("runs", 0)) + 1})
    save_state(state)

    if left <= 0:
        return Status("expired", "Срок сборки истёк.", max(left, 0.0))
    note = "время из сети" if net else "время локальное (сети нет)"
    return Status("ok", f"Осталось {human_left(left * 1440)} ({note}).", left)


def peek(net_time=_UNSET, local_time: datetime | None = None) -> Status:
    """Показать срок БЕЗ активации — для проверки сборки перед отправкой.

    В отличие от check() ничего не записывает: если сборка ещё не запускалась,
    срок не начнёт идти от этой проверки.
    """
    if total_minutes() <= 0:
        return Status("disabled", "ограничения срока нет")

    local = local_time or now_local()
    net = now_network() if net_time is _UNSET else net_time
    current = max(net, local) if net else local

    state = load_state()
    if state is None:
        return Status("ok", f"ещё не активирована: срок {human_left(total_minutes())} "
                            "начнётся при первом запуске", total_minutes() / 1440)

    first_seen = datetime.fromisoformat(state["first_seen"])
    limit = float(state.get("minutes") or total_minutes())
    deadline = first_seen + timedelta(minutes=limit)
    left = (deadline - current).total_seconds() / 86400
    if left <= 0:
        return Status("expired", "Срок сборки истёк.", 0.0)
    note = "время из сети" if net else "время локальное (сети нет)"
    return Status("ok", f"Осталось {human_left(left * 1440)} ({note}).", left)


# ---------------------------------------------------------------------------
# что делать при истечении
# ---------------------------------------------------------------------------
def _wipe_build() -> list[str]:
    """Сделать папку нерабочей: удалить код и веса. Конфиг и отчёты не трогаем."""
    removed: list[str] = []
    for pattern in ("*.py", "*.pyc", "models/*.pt"):
        for path in ROOT.glob(pattern):
            try:
                path.unlink()
                removed.append(path.name)
            except OSError:
                continue
    marker = ROOT / "СРОК_ИСТЁК.txt"
    try:
        marker.write_text(
            "Срок этой сборки истёк. Код и модели удалены.\n"
            "Для продления обратитесь к продавцу.\n", encoding="utf-8")
    except OSError:
        pass
    return removed


def enforce_or_exit() -> None:
    """Вызывается в самом начале работы бота."""
    if total_minutes() <= 0:
        return
    sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None
    try:
        status = check()
    except Exception:  # noqa: BLE001 — модуль не должен ломать бота сам по себе
        print("[срок] не удалось проверить срок сборки — продолжаю работу")
        return

    if status.state == "ok":
        print(f"[срок] сборка {BUILD_ID}: {status.message}")
        return

    print()
    print("=" * 60)
    print(f"  {status.message}")
    print("=" * 60)
    if status.state == "expired" and SELF_DESTRUCT == "wipe":
        removed = _wipe_build()
        print(f"  Удалено файлов: {len(removed)}")
    print("  Для продления доступа напишите продавцу.")
    print()
    try:
        input("  Нажмите Enter, чтобы закрыть...")
    except Exception:  # noqa: BLE001
        pass
    sys.exit(2)


if __name__ == "__main__":
    # ручной запуск: показать состояние срока
    st = peek()
    print(f"сборка: {BUILD_ID}, срок: {human_left(total_minutes()) or 'без ограничения'}, "
          f"режим: {SELF_DESTRUCT}")
    print(f"состояние: {st.state} — {st.message}")
    for directory in STATE_DIRS:
        print(f"  состояние: {directory / STATE_NAME} "
              f"({'есть' if (directory / STATE_NAME).exists() else 'нет'})")
