"""Убрать из проекта всё, что связано с лицензиями, ключами, кодами и сборкой.

Бот сам по себе ничего из этого не использует: bot.py, controller.py, vision.py
не импортируют ни license_client, ни app.py. Поэтому достаточно убрать файлы.

По умолчанию НИЧЕГО НЕ УДАЛЯЕТ — только показывает план.

    .venv\\Scripts\\python.exe clean_seller.py
    .venv\\Scripts\\python.exe clean_seller.py --apply          (перенести в папку)
    .venv\\Scripts\\python.exe clean_seller.py --apply --delete (удалить навсегда)
    .venv\\Scripts\\python.exe clean_seller.py --fix-config     (вернуть тайминги в config.json)

Что считается «лицензиями и сборкой» — списки FILES и DIRS ниже.
Что НИКОГДА не трогается — списки KEEP_FILES и KEEP_DIRS ниже.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# файлы продавца/лицензий/сборки — убираем
FILES = {
    "app.py": "меню с проверкой лицензии",
    "license_client.py": "проверка ключей",
    "issue_license.py": "выпуск ключей и партий кодов",
    "make_build.py": "сборка дистрибутива",
    "make_portable.py": "портативная сборка с Python внутри",
    "protect_build.py": "сборка в .pyc + гейт лицензии",
    "build_nuitka.cmd": "компиляция в .exe",
    "restore_check.py": "проверка сборки покупателя",
    "seller_private.key": "ПРИВАТНЫЙ КЛЮЧ подписи (секрет!)",
    "issued.csv": "журнал выдач",
    "README_SELLER.md": "документ продавца",
    "GUIDE_BUILD_AND_SELL.md": "документ продавца",
    "ПОЛНАЯ_ИНСТРУКЦИЯ.md": "инструкция по продаже",
    "ДЛЯ_ПОКУПАТЕЛЯ.txt": "инструкция покупателю",
}

DIRS = {
    "keys": "выпущенные персональные ключи",
    "batches": "партии кодов для FunPay",
    "dist": "собранные дистрибутивы",
    "runtime": "портативный Python (только в dist, но на всякий случай)",
    "seller_kit": "распакованный комплект продавца",
    "_removed_licenses_build": "предыдущая уборка",
}

# это код бота и его данные — не трогаем НИКОГДА
KEEP_FILES = [
    "bot.py", "controller.py", "vision.py", "targeting.py", "screen_state.py",
    "exit_guard.py", "yolo_detector.py", "marker_detector.py",
    "marker_association.py", "marker_model.py", "windows_io.py", "trial_mode.py",
    "replay_recording.py", "evaluate.py", "dataset.py", "detection_metrics.py",
    "record_frames.py", "exit_dataset.py", "prepare_assets.py", "evaluate_marker.py",
    "train_yolo.py", "train_exit_guard.py", "train_marker.py",
    "config.json", "annotations.json", "exit_annotations.json",
    "check.cmd", "check.py", "farm.cmd", "trial.cmd", "observe.cmd", "record.cmd",
    "evaluate.cmd", "retrain.cmd", "retrain_exit.cmd", "speed_fix.py", "speed_fix.cmd",
    "requirements.txt", "requirements-cuda.txt", "README.md",
]
KEEP_DIRS = [
    "models", "assets", "dataset", "exit_data", "diagnostics", "recordings",
    "training", ".venv", ".git",
]

TIMINGS = {
    "menu_timeout": 12.0,
    "knife_slot_settle_seconds": 2.5,
    "knife_open_retry_seconds": 3.5,
    "knife_open_max_retries": 1,
    "world_evidence_min_score": 0.55,
    "unknown_hard_timeout": 45.0,
}


def plan() -> tuple[list[Path], list[Path]]:
    files = [ROOT / name for name in FILES if (ROOT / name).is_file()]
    dirs = [ROOT / name for name in DIRS
            if (ROOT / name).is_dir() and not name.startswith("_removed_licenses_build")]
    return files, dirs


def show(files: list[Path], dirs: list[Path]) -> None:
    print()
    print("=" * 60)
    print("  Что будет убрано из проекта")
    print("=" * 60)
    if not files and not dirs:
        print("[i] Нечего убирать — проект уже чистый.")
    for path in files:
        print(f"  файл  {path.name:<26} {FILES.get(path.name, '')}")
    for path in dirs:
        count = sum(1 for _ in path.rglob("*"))
        print(f"  папка {path.name:<26} {DIRS.get(path.name, '')} ({count} объектов)")
    print()
    print("  НЕ трогается:")
    print("    код бота:   bot.py controller.py vision.py targeting.py screen_state.py")
    print("                exit_guard.py yolo_detector.py marker_*.py windows_io.py")
    print("                trial_mode.py evaluate.py dataset.py detection_metrics.py")
    print("    данные:     config.json annotations.json models\\ assets\\ dataset\\")
    print("                exit_data\\ diagnostics\\ .venv\\")
    print("    запуск:     farm.cmd trial.cmd observe.cmd record.cmd evaluate.cmd check.cmd")
    print()


def apply(files: list[Path], dirs: list[Path], delete: bool) -> None:
    if not files and not dirs:
        return
    if delete:
        for path in files:
            path.unlink()
            print(f"[-] удалён  {path.name}")
        for path in dirs:
            shutil.rmtree(path)
            print(f"[-] удалена {path.name}\\")
        return
    target = ROOT / f"_removed_licenses_build_{time.strftime('%Y%m%d')}"
    target.mkdir(exist_ok=True)
    for path in files + dirs:
        if path.name.startswith("_removed_licenses_build"):
            continue
        shutil.move(str(path), str(target / path.name))
        print(f"[>] перенесено: {path.name}  ->  {target.name}\\")
    print()
    print(f"[i] всё лежит в {target.name}\\ — проверь, что бот работает, потом удали папку.")
    print("    Если понадобится вернуть — просто перенеси файлы обратно.")


def fix_config() -> int:
    path = ROOT / "config.json"
    if not path.exists():
        print("[!] config.json не найден. Возьми config.example.json из чистого архива.")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    added = {}
    for key, value in TIMINGS.items():
        if key not in data:
            data[key] = value
            added[key] = value
    if not added:
        print("[=] все тайминги уже на месте, config.json не менялся")
        return 0
    backup = ROOT / "config.json.bak-timings"
    shutil.copy2(path, backup)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[+] добавлено в config.json: {added}")
    print(f"[i] бэкап: {backup.name}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Убрать лицензии/сборку, оставить чистого бота")
    parser.add_argument("--apply", action="store_true", help="выполнить (по умолчанию только план)")
    parser.add_argument("--delete", action="store_true", help="удалить навсегда вместо переноса")
    parser.add_argument("--fix-config", action="store_true", help="вернуть тайминги в config.json")
    args = parser.parse_args()

    print(f"[i] папка проекта: {ROOT}")
    if args.fix_config:
        return fix_config()

    files, dirs = plan()
    show(files, dirs)
    if not args.apply:
        print("  Это был план. Чтобы выполнить:")
        print("      .venv\\Scripts\\python.exe clean_seller.py --apply")
        print("  (файлы перенесутся в папку _removed_licenses_build_ГГГГММДД, а не удалятся)")
        print()
        return 0
    apply(files, dirs, args.delete)
    print()
    print("[i] дальше проверь бота:")
    print("      check.cmd      (тесты + калибровка)")
    print("      farm.cmd       (в игре)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
