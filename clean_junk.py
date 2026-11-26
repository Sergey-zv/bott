"""Уборка мусора в папке проекта. Бот ничего из этого не использует.

    .venv\\Scripts\\python.exe clean_junk.py            # отчёт: что где лежит и что можно убрать
    .venv\\Scripts\\python.exe clean_junk.py --apply    # перенести мусор в _junk_ГГГГММДД\\
    .venv\\Scripts\\python.exe clean_junk.py --apply --delete   # удалить навсегда

Что считается мусором (JUNK): кэши, бэкапы моих правок, уже применённые патчи, временные
скрипты. Всё это либо пересоздаётся само, либо уже не нужно.

Что НЕ трогается никогда (KEEP): код бота, данные игры, веса, кадры, конфиги, диагностика.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# мусор: (шаблон, описание)
JUNK_FILES = {
    "doctor-report.txt": "отчёт диагностики (делается заново doctor.py)",
    "config.json.bak-timings": "бэкап от clean_seller.py --fix-config",
    "config_menu_timing.json": "тестовый конфиг из фикса таймингов",
    "_build_frames.py": "разовый скрипт, в .gitignore",
    "_sweep_live.py": "разовый скрипт, в .gitignore",
    "fixes.patch": "патч, уже применён в код",
    "fix_2026-11-18.patch": "патч, уже применён в код",
}
JUNK_GLOBS = ["*.patch", "*.bak-*", "*.pyc", "*.log"]
JUNK_DIRS = {
    "__pycache__": "кэш Python",
    ".ultralytics": "кэш настроек ultralytics",
}

# никогда не удаляем
KEEP_FILES = {
    "bot.py", "controller.py", "vision.py", "targeting.py", "screen_state.py",
    "exit_guard.py", "yolo_detector.py", "marker_detector.py", "marker_association.py",
    "marker_model.py", "windows_io.py", "trial_mode.py", "replay_recording.py",
    "evaluate.py", "dataset.py", "detection_metrics.py", "record_frames.py",
    "exit_dataset.py", "prepare_assets.py", "evaluate_marker.py",
    "train_yolo.py", "train_exit_guard.py", "train_marker.py", "doctor.py",
    "config.json", "config.example.json", "annotations.json", "annotations.example.json",
    "exit_annotations.json", "marker_annotations.json",
    "check.cmd", "check.py", "clean_seller.py", "clean_seller.cmd", "clean_junk.py",
    "speed_fix.py", "speed_fix.cmd", "requirements.txt", "requirements-cuda.txt",
    "README.md", "farm.cmd", "trial.cmd", "observe.cmd", "record.cmd", "evaluate.cmd",
    "retrain.cmd", "retrain_exit.cmd", "train.cmd", "trial_pack.cmd",
}
KEEP_DIRS = {
    "models", "assets", "dataset", "exit_data", "diagnostics", "recordings",
    "training", ".venv", ".git",
}


def human(size: int) -> str:
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if size < 1024 or unit == "ГБ":
            return f"{size:.0f} {unit}" if unit == "Б" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} ГБ"


def dir_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            pass
    return total


def find_junk() -> tuple[list[Path], list[Path]]:
    files: list[Path] = []
    for name in JUNK_FILES:
        path = ROOT / name
        if path.is_file() and name not in KEEP_FILES:
            files.append(path)
    for pattern in JUNK_GLOBS:
        for path in ROOT.glob(pattern):
            if path.is_file() and path not in files and path.name not in KEEP_FILES:
                files.append(path)
    dirs: list[Path] = []
    for name in JUNK_DIRS:
        path = ROOT / name
        if path.is_dir():
            dirs.append(path)
    for path in ROOT.rglob("__pycache__"):
        if path.is_dir() and path not in dirs:
            dirs.append(path)
    return files, dirs


def report() -> None:
    print("=" * 62)
    print("  Где лежит место в папке проекта")
    print("=" * 62)
    rows = []
    for item in sorted(ROOT.iterdir()):
        if item.name.startswith("_junk_") or item.name.startswith("_removed_"):
            continue
        try:
            size = dir_size(item) if item.is_dir() else item.stat().st_size
        except OSError:
            continue
        rows.append((size, item))
    for size, item in sorted(rows, reverse=True):
        if size < 200 * 1024:
            continue
        kind = "папка" if item.is_dir() else "файл "
        mark = "  (не трогаем)" if (item.is_dir() and item.name in KEEP_DIRS) else ""
        print(f"  {kind} {item.name:<28} {human(size):>9}{mark}")
    print()
    print("  Справка: 588 МБ из Проводника — это в основном .venv (около 300 МБ),")
    print("  models + dataset + exit_data (веса и кадры) и .git (история).")
    print("  Всё это боту нужно или полезно, кроме training\\ и recordings\\:")
    print("    training\\   — результаты обучения, нужны только для переобучения")
    print("    recordings\\ — записи сессий, нужны только для replay/разбора багов")
    print()


def apply(files: list[Path], dirs: list[Path], delete: bool) -> None:
    if not files and not dirs:
        print("  Мусора не найдено — папка уже чистая.")
        return
    print("=" * 62)
    print("  Убираю мусор")
    print("=" * 62)
    total = 0
    target = ROOT / f"_junk_{time.strftime('%Y%m%d')}"
    for path in files:
        try:
            total += path.stat().st_size
        except OSError:
            pass
    for path in dirs:
        total += dir_size(path)

    if delete:
        for path in files:
            path.unlink(missing_ok=True)
            print(f"  [-] удалён   {path.name}")
        for path in dirs:
            shutil.rmtree(path, ignore_errors=True)
            print(f"  [-] удалена  {path.relative_to(ROOT)}\\")
    else:
        target.mkdir(exist_ok=True)
        for path in files:
            shutil.move(str(path), str(target / path.name))
            print(f"  [>] перенесён {path.name} -> {target.name}\\")
        for path in dirs:
            dest = target / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(dest))
            print(f"  [>] перенесена {path.relative_to(ROOT)}\\ -> {target.name}\\")
        print()
        print(f"  [i] всё лежит в {target.name}\\ — можно удалить эту папку целиком,")
        print("      когда убедишься, что бот работает.")
    print()
    print(f"  Освобождено: {human(total)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Уборка мусора в папке ArchBot")
    parser.add_argument("--apply", action="store_true", help="выполнить (по умолчанию отчёт)")
    parser.add_argument("--delete", action="store_true", help="удалить навсегда")
    args = parser.parse_args()

    print(f"[i] папка проекта: {ROOT}")
    print()
    report()
    files, dirs = find_junk()
    print("=" * 62)
    print("  Мусор, который можно убрать")
    print("=" * 62)
    if not files and not dirs:
        print("  не найдено")
    for path in files:
        print(f"  файл  {path.name:<26} {JUNK_FILES.get(path.name, 'бэкап/патч')}")
    for path in dirs:
        print(f"  папка {str(path.relative_to(ROOT)):<26} {JUNK_DIRS.get(path.name, 'кэш')}")
    print()
    if not args.apply:
        print("  Это отчёт. Чтобы убрать:")
        print("      .venv\\Scripts\\python.exe clean_junk.py --apply")
        print("  (мусор перенесётся в папку _junk_ГГГГММДД, а не удалится)")
        print()
        return 0
    apply(files, dirs, args.delete)
    print()
    print("  Дальше:  check.cmd")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
