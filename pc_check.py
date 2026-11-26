"""Проверка ПК: потянет ли бот. Ничего не запускает в игре и ничего не меняет.

Полезно перед продажей — покупатель запускает и присылает вывод, и сразу видно:
видеокарта, будет ли GPU или CPU, сколько миллисекунд занимает кадр.

    .venv\\Scripts\\python.exe pc_check.py

Читает только: систему, torch, config.json, models\turtles.pt.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import quiet_warnings

quiet_warnings.apply()

ROOT = Path(__file__).resolve().parent
LINE = "=" * 60


def head(text: str) -> None:
    print()
    print(LINE)
    print("  " + text)
    print(LINE)


def run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                             encoding="utf-8", errors="replace")
        return (out.stdout or "").strip()
    except Exception:
        return ""


def system_info() -> None:
    head("Система")
    print(f"  Windows : {platform.platform()}")
    print(f"  Python  : {sys.version.split()[0]}  ({sys.executable})")
    print(f"  Ядра CPU: {os.cpu_count()}")

    if os.name == "nt":
        cpu = run(["wmic", "cpu", "get", "name"]).splitlines()
        if len(cpu) > 1:
            print(f"  Процессор: {cpu[1].strip()}")
        mem = run(["wmic", "ComputerSystem", "get", "TotalPhysicalMemory"]).splitlines()
        if len(mem) > 1 and mem[1].strip().isdigit():
            print(f"  ОЗУ     : {int(mem[1].strip()) / 1024 ** 3:.1f} ГБ")
        gpu = [l.strip() for l in run(["wmic", "path", "win32_VideoController",
                                       "get", "name"]).splitlines()[1:] if l.strip()]
        for name in gpu:
            print(f"  Видеокарта: {name}")


def torch_info() -> str:
    head("torch / видеокарта для бота")
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(f"  [!] torch не установлен ({exc.__class__.__name__}).")
        print("      Поставь зависимости:  pip install -r requirements.txt")
        print("      (для NVIDIA:  pip install -r requirements-cuda.txt)")
        return ""
    print(f"  torch   : {torch.__version__}")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        print(f"  CUDA    : да — {name}, свободно {free / 1024 ** 3:.1f} ГБ "
              f"из {total / 1024 ** 3:.1f} ГБ")
        print("  Режим   : GPU (CUDA) + FP16")
        return "gpu"
    print("  CUDA    : нет")
    print("  Режим   : CPU. Бот работает и так, но кадр будет медленнее.")
    print("            Для AMD это нормально: torch CUDA поддерживает только NVIDIA.")
    return "cpu"


def measure_frame() -> None:
    head("Скорость кадра (детектор, без игры)")
    cfg_path = ROOT / "config.json"
    if not cfg_path.exists():
        cfg_path = ROOT / "config.example.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        print("  [!] не смог прочитать config.json")
        return
    yolo = cfg.get("yolo") or {}
    weights = Path(str(yolo.get("weights", "models/turtles.pt")))
    if not weights.is_absolute():
        weights = ROOT / weights
    if not weights.is_file():
        print(f"  [!] нет весов: {weights} — пропускаю замер")
        return
    try:
        import numpy as np
        from ultralytics import YOLO
    except Exception as exc:  # noqa: BLE001
        print(f"  [!] нет ultralytics/numpy ({exc.__class__.__name__}) — пропускаю замер")
        return

    imgsz = int(yolo.get("imgsz", 640))
    device = yolo.get("device", "auto")
    try:
        import torch
        if device == "auto":
            device = "0" if torch.cuda.is_available() else "cpu"
        half = bool(yolo.get("half", True)) and str(device) != "cpu"
    except Exception:
        device, half = "cpu", False

    print(f"  веса: {weights.name}, imgsz={imgsz}, device={device}, half={half}")
    print("  загружаю модель (первый раз это 5-20 секунд)...")
    model = YOLO(str(weights), task="detect")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(2):  # прогрев
        model.predict(source=frame, imgsz=imgsz, device=device, half=half,
                      verbose=False, save=False)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        model.predict(source=frame, imgsz=imgsz, device=device, half=half,
                      verbose=False, save=False)
        times.append((time.perf_counter() - start) * 1000)
    avg = sum(times) / len(times)
    print(f"  среднее время детекции: {avg:.0f} мс  (мин {min(times):.0f}, макс {max(times):.0f})")
    print()
    if avg < 120:
        print("  [+] Отлично. Полный кадр бота будет ~150-300 мс — норма.")
    elif avg < 250:
        print("  [+] Приемлемо. Полный кадр ~300-500 мс: работает, но меню ножа")
        print("      лучше открывать с таймингами menu_timeout 12 и retries 1.")
    else:
        print("  [!] Медленно. Полный кадр будет ~600+ мс: бот будет подтормаживать.")
        print("      Что помогает: imgsz 512, закрыть лишние программы, включить GPU.")


def verdict(mode: str) -> None:
    head("Итог")
    if mode == "gpu":
        print("  [+] Видеокарта NVIDIA — будет GPU-режим. Ставь requirements-cuda.txt.")
        print("      На 6 ГБ VRAM поставь в config.json: imgsz 640, max_det 16, half true")
        print("      (это делает speed_fix.cmd) и снизь графику в игре.")
    elif mode == "cpu":
        print("  [+] Будет CPU-режим. Бот работает, но кадр медленнее.")
        print("      Рекомендуется в config.json:")
        print('          "yolo": { "device": "cpu", "imgsz": 640, "half": false, "max_det": 16 }')
        print('          "exit_guard": { "device": "cpu", "imgsz": 640 }')
        print("      Тайминги оставь увеличенные: menu_timeout 12, retries 1,")
        print("      knife_open_retry_seconds 3.5, knife_slot_settle_seconds 2.5.")
    else:
        print("  [?] torch не найден — сначала поставь зависимости, потом запусти снова.")
    print()


def main() -> int:
    print(LINE)
    print("  ArchBot — проверка ПК (ничего не запускает и не меняет)")
    print(LINE)
    system_info()
    mode = torch_info()
    measure_frame()
    verdict(mode)
    print("  Пришли этот вывод продавцу — по нему сразу видно, что настроить.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
