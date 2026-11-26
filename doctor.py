"""Диагностика окружения ArchBot. Покупатель запускает ЭТО ПЕРВЫМ делом.

    python doctor.py              # полная проверка (нужна запущенная игра)
    python doctor.py --offline    # без игры/моделей: проверить только сборку и пакеты

Проверяет 12 типовых причин «у меня не работает»:
  Windows, версия Python, пакеты (torch/CUDA), наличие весов и ассетов, config.json,
  окно игры по заголовку, режим 16:9, чёрный кадр захвата (fullscreen), скорость модели,
  распознавание мира/компаса на живом кадре, exit-guard, гейт evaluate.py, права администратора.

В конце пишет doctor-report.txt — его и нужно прислать продавцу вместо переписки на 30 сообщений.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent

FAIL, WARN, PASS, INFO = "FAIL", "WARN", "PASS", "INFO"
_results: list[tuple[str, str, str, str]] = []


def add(level: str, name: str, detail: str = "", hint: str = "") -> None:
    _results.append((level, name, detail, hint))
    mark = {FAIL: "[!]", WARN: "[~]", PASS: "[+]", INFO: "[i]"}[level]
    print(f"{mark} {name}" + (f": {detail}" if detail else ""))
    if hint:
        print(f"      → {hint}")


def section(title: str) -> None:
    print(f"\n--- {title} " + "-" * max(0, 56 - len(title)))


def _import(name: str):
    try:
        module = __import__(name)
        return module, getattr(module, "__version__", "?")
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


# --------------------------------------------------------------------------- checks
def check_interpreter() -> None:
    """Самая частая причина «ничего не работает»: диагностика запущена не тем Python."""
    if getattr(sys, "frozen", False):
        add(PASS, "Интерпретатор", "скомпилированная сборка (Python на ПК не нужен)")
        return
    exe = Path(sys.executable)
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
    if in_venv:
        add(PASS, "Интерпретатор", f"{exe} (виртуальное окружение)")
    elif venv_python.is_file():
        add(FAIL, "Интерпретатор", f"{exe} — системный Python, а рядом есть .venv",
            f"запусти через окружение проекта: {venv_python} doctor.py")
    else:
        add(WARN, "Интерпретатор", f"{exe} — системный Python",
            "если ставил зависимости в .venv, запускай: .venv\\Scripts\\python.exe doctor.py")


def check_platform() -> None:
    section("Система")
    check_interpreter()
    if platform.system() != "Windows":
        add(FAIL, "Операционная система", f"{platform.system()} {platform.release()}",
            "бот работает только на Windows: он шлёт ввод через user32.SendInput")
        return
    add(PASS, "Операционная система", f"{platform.platform()}")
    version = sys.version_info
    level = PASS if version >= (3, 10) else FAIL
    add(level, "Python", f"{version.major}.{version.minor}.{version.micro}" +
        (" (скомпилированная сборка)" if getattr(sys, "frozen", False) else ""),
        "" if level == PASS else "нужен Python 3.10+ (в проекте используется синтаксис X | None)")


def check_packages() -> None:
    section("Пакеты")
    for name, required in (("cv2", True), ("numpy", True), ("mss", True), ("torch", True),
                           ("ultralytics", True), ("cryptography", False)):
        module, version = _import(name)
        if module is None:
            add(FAIL if required else WARN, f"пакет {name}", version,
                "pip install -r requirements-cuda.txt" if name != "cryptography" else "pip install cryptography")
        else:
            add(PASS, f"пакет {name}", str(version))
    torch, _ = _import("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info(0)
                add(PASS, "CUDA", f"{torch.cuda.get_device_name(0)}, свободно {free / 2**30:.1f} ГБ из {total / 2**30:.1f} ГБ")
                if free < 0.4 * 2**30:
                    add(WARN, "Мало свободной видеопамяти", f"{free / 2**30:.2f} ГБ",
                        "закрой браузер/другие игры перед запуском, иначе распознавание будет медленным")
            else:
                add(WARN, "CUDA не найдена", "распознавание пойдёт на процессоре",
                    "бота можно запускать, но реакции будут медленнее; для CPU поставь imgsz 640 в config.json")
        except Exception as exc:  # noqa: BLE001
            add(WARN, "Проверка CUDA", str(exc))


def load_config() -> dict | None:
    path = ROOT / "config.json"
    if not path.is_file():
        add(FAIL, "config.json", "нет файла", "распакуй архив целиком, не по одному файлу")
        return None
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        add(FAIL, "config.json", f"не читается: {exc}", "файл повреждён, распакуй архив заново")
        return None
    add(PASS, "config.json", f"окно «{config.get('window_title')}», imgsz {config.get('yolo', {}).get('imgsz')}")
    if not config.get("allow_control") or not config.get("calibration_confirmed"):
        add(WARN, "Разрешение на управление", "allow_control/calibration_confirmed выключены",
            "основной запуск будет заблокирован: включи оба поля в config.json")
    return config


def check_files(config: dict | None) -> None:
    section("Файлы сборки")
    expected = [
        "models/turtles.pt", "models/exit_guard.pt", "models/marker_contrast.npz",
        "models/marker_contrast.json", "assets/manifest.json", "assets/compass-center.png",
        "bot.py", "annotations.json",
    ]
    if config:
        weights = Path(config.get("yolo", {}).get("weights", "models/turtles.pt"))
        expected.append(str(weights).replace("\\", "/"))
    missing = [name for name in dict.fromkeys(expected) if not (ROOT / name).is_file()]
    if missing:
        add(FAIL, "Файлы", "нет: " + ", ".join(missing), "распакуй архив полностью, сохранив папки models/ и assets/")
    else:
        add(PASS, "Файлы", f"{len(set(expected))} ключевых файлов на месте")
    dataset = ROOT / "dataset" / "images"
    if dataset.is_dir():
        count = sum(1 for _ in dataset.rglob("*.jpg"))
        add(PASS, "dataset/images", f"{count} кадров (нужны для шага «Проверка/калибровка»)")
    else:
        add(WARN, "dataset/images", "нет каталога",
            "шаг [1] и запуск --control не заработают: папка нужна гейту evaluate.py")


def check_gate() -> None:
    section("Гейт evaluate.py")
    report = ROOT / "diagnostics" / "report.json"
    if not report.is_file():
        add(WARN, "diagnostics/report.json", "не найден",
            "запусти пункт [1] в меню app.py (или python evaluate.py) перед первым боевым запуском")
        return
    try:
        data = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        add(FAIL, "report.json", f"не читается: {exc}", "удали diagnostics/ и прогони evaluate.py заново")
        return
    try:
        from evaluate import fingerprint
        from bot import control_gate  # noqa: F401  (проверяем только импорт)

        same = data.get("fingerprint") == fingerprint()
        if same and data.get("passed"):
            add(PASS, "Проверка распознавания", "пройдена, отпечаток совпадает")
        elif same:
            add(WARN, "Проверка распознавания", "не пройдена (passed=false)",
                "бот запустится только с --allow-bootstrap; посмотри diagnostics/report.json")
        else:
            add(WARN, "Отпечаток не совпадает", "файлы/конфиг менялись после проверки",
                "прогони пункт [1] в меню заново — это одна кнопка")
    except Exception as exc:  # noqa: BLE001
        add(WARN, "Проверка гейта", f"{type(exc).__name__}: {exc}", "запусти пункт [1] в меню app.py")


def check_window_and_capture(config: dict) -> object | None:
    section("Окно игры и захват кадра")
    try:
        import numpy as np
        from windows_io import GameWindow, dpi_aware
    except Exception as exc:  # noqa: BLE001
        add(FAIL, "Модуль ввода", f"{type(exc).__name__}: {exc}", "это не Windows-сборка или повреждён windows_io.py")
        return None
    dpi_aware()
    title = str(config.get("window_title", "ArcheAge Chronicles"))
    try:
        window = GameWindow(title)
    except Exception as exc:  # noqa: BLE001
        add(FAIL, "Окно игры", f"не найдено (искали «{title}»)",
            "запусти игру и не сворачивай её; если заголовок окна другой — впиши его в config.json → window_title")
        return None
    try:
        bounds = window.bounds()
    except Exception as exc:  # noqa: BLE001
        add(FAIL, "Размер окна", str(exc), "разверни окно игры (не сворачивай)")
        return None
    add(PASS, "Окно игры", f"{bounds['width']}x{bounds['height']} @ {bounds['left']},{bounds['top']}")
    ratio = bounds["width"] / max(1, bounds["height"])
    if abs(ratio - 16 / 9) > 0.025:
        add(FAIL, "Соотношение сторон", f"{ratio:.2f} вместо 1.78",
            "поставь оконный/безрамочный режим 16:9 (1920x1080 или 1600x900) — шаблоны рассчитаны на 1280x720")
    else:
        add(PASS, "Соотношение сторон", f"{ratio:.3f} (16:9)")
    try:
        import mss

        with mss.mss() as capture:
            frame = np.array(capture.grab(bounds))[:, :, :3]
        mean = float(frame.mean())
        if mean < 8:
            add(FAIL, "Захват кадра", f"чёрный кадр (средняя яркость {mean:.1f})",
                "игра в полноэкранном режиме (fullscreen exclusive) — переключи на «оконный без рамки»")
        else:
            add(PASS, "Захват кадра", f"{frame.shape[1]}x{frame.shape[0]}, яркость {mean:.0f}")
        return frame
    except Exception as exc:  # noqa: BLE001
        add(FAIL, "Захват кадра", f"{type(exc).__name__}: {exc}", "проверь, что игра не перекрыта и не свёрнута")
        return None


def check_models(config: dict, frame) -> None:
    section("Распознавание (живой кадр)")
    if frame is None:
        add(WARN, "Модели", "пропущено: нет кадра", "запусти доктор при видимой игре")
        return
    try:
        from vision import Vision
    except Exception as exc:  # noqa: BLE001
        add(FAIL, "Импорт Vision", f"{type(exc).__name__}: {exc}", "переустанови архив сборки")
        return
    try:
        started = time.perf_counter()
        vision = Vision(config)
        load_ms = (time.perf_counter() - started) * 1000
        add(PASS, "Загрузка моделей", f"{load_ms:.0f} мс")
    except Exception as exc:  # noqa: BLE001
        add(FAIL, "Загрузка моделей", f"{type(exc).__name__}: {exc}",
            "проверь models/*.pt (не переименовывай) и что установлен ultralytics")
        return
    try:
        vision.warmup()
        stamped = []
        for _ in range(2):
            begin = time.perf_counter()
            obs, _image = vision.observe(frame)
            stamped.append((time.perf_counter() - begin) * 1000)
        latency = min(stamped)
        level = PASS if latency < 350 else WARN if latency < 700 else FAIL
        add(level, "Скорость кадра", f"{latency:.0f} мс",
            "" if level == PASS else
            "медленно для игры: включи CUDA-сборку torch или поставь в config.json yolo.imgsz 640")
        add(PASS if obs.world_visible else FAIL, "Игровой мир распознан",
            f"world={obs.world_visible} compass={obs.compass_visible} HP={obs.health_state} "
            f"черепах={len(obs.turtles)} exit_close={obs.exit_close}",
            "" if obs.world_visible else
            "не видно игровой мир/компас: закрой меню, отойди от края экрана, масштаб интерфейса 100%")
        if obs.turtles:
            add(INFO, "Цели на кадре", f"{len(obs.turtles)}, лучший скор {max(t.score for t in obs.turtles):.2f}")
        else:
            add(INFO, "Цели на кадре", "черепах не видно — это нормально, если в кадре нет черепах")
        guard = getattr(vision, "exit_guard", None)
        if guard is None:
            add(WARN, "exit-guard", "выключен в config.json", "бот не будет отходить от выхода с пляжа")
        elif not getattr(guard, "available", False):
            add(WARN, "exit-guard", "модель не загрузилась", "проверь models/exit_guard.pt")
        else:
            add(PASS, "exit-guard", "модель загружена")
    except Exception as exc:  # noqa: BLE001
        add(FAIL, "Обработка кадра", f"{type(exc).__name__}: {exc}", traceback.format_exc(limit=2))


def check_admin() -> None:
    if platform.system() != "Windows":
        return
    section("Права")
    try:
        import ctypes

        elevated = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001
        return
    if elevated:
        add(PASS, "Запуск от администратора", "да")
    else:
        add(INFO, "Запуск от администратора", "нет",
            "если игру запускаешь от админа, бота тоже запускай от админа — иначе Windows блокирует ввод")


def write_report() -> Path:
    lines = [f"ArchBot doctor — {time.strftime('%d.%m.%Y %H:%M:%S')}",
             f"host={platform.node()} os={platform.platform()}",
             f"root={ROOT}", ""]
    for level, name, detail, hint in _results:
        lines.append(f"{level}\t{name}\t{detail}" + (f"\thint: {hint}" if hint else ""))
    fails = sum(1 for entry in _results if entry[0] == FAIL)
    warns = sum(1 for entry in _results if entry[0] == WARN)
    lines.append("")
    lines.append(f"ИТОГО: FAIL={fails} WARN={warns} PASS={sum(1 for e in _results if e[0] == PASS)}")
    text = "\n".join(lines)
    target = ROOT / "doctor-report.txt"
    try:
        target.write_text(text, encoding="utf-8")
    except OSError:
        target = Path.home() / "doctor-report.txt"
        target.write_text(text, encoding="utf-8")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка окружения ArchBot")
    parser.add_argument("--offline", action="store_true", help="без игры: только сборка и пакеты")
    args = parser.parse_args()

    print("=" * 62)
    print("  ArchBot — диагностика окружения")
    print("=" * 62)
    check_platform()
    check_packages()
    config = load_config()
    check_files(config)
    check_gate()
    if args.offline:
        add(INFO, "Проверка игры", "пропущена (--offline)")
    elif config is not None and platform.system() == "Windows":
        frame = check_window_and_capture(config)
        check_models(config, frame)
        check_admin()
    elif config is not None:
        add(WARN, "Проверка игры", "пропущена: не Windows", "запусти доктор на том ПК, где стоит игра")

    report = write_report()
    fails = sum(1 for entry in _results if entry[0] == FAIL)
    warns = sum(1 for entry in _results if entry[0] == WARN)
    print("\n" + "=" * 62)
    print(f"  Итого: критичных проблем {fails}, предупреждений {warns}")
    print(f"  Отчёт сохранён: {report}")
    if fails:
        print("  Пришли этот файл продавцу — по нему сразу видно, что чинить.")
    else:
        print("  Всё критичное в порядке. Не забудь пункт [1] в меню app.py перед первым запуском.")
    print("=" * 62)
    return fails


if __name__ == "__main__":
    raise SystemExit(main())
