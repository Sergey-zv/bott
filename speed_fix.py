"""Экономия видеопамяти и ускорение детектора.

Зачем: игра падала с «Out of video memory», а кадр обрабатывался 700-1500 мс.
Что делает (только если ключа нет или значение больше целевого):
  * yolo.imgsz      960 -> 640   (активаций в ~2.2 раза меньше)
  * yolo.max_det    32  -> 16    (меньше кандидатов — меньше буферов)
  * yolo.half       -> true      (FP16: вдвое меньше памяти, быстрее; на CPU игнорируется)
  * exit_guard.imgsz/device не трогает
  * делает резервную копию config.json.bak-imgsz
  * печатает, что было и что стало

Запуск:  .venv\\Scripts\\python.exe speed_fix.py
Откат:   copy /y config.json.bak-imgsz config.json
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CFG = ROOT / "config.json"
BACKUP = ROOT / "config.json.bak-imgsz"
TARGET = 640
MAX_DET = 16


def main() -> int:
    if not CFG.exists():
        print(f"[!] нет {CFG.name} — сначала запусти check.cmd (он создаст эталонный)")
        return 1
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    yolo = cfg.get("yolo") or {}
    changes = {}
    if int(yolo.get("imgsz", TARGET)) > TARGET:
        changes["imgsz"] = (yolo.get("imgsz"), TARGET)
        yolo["imgsz"] = TARGET
    if int(yolo.get("max_det", MAX_DET)) > MAX_DET:
        changes["max_det"] = (yolo.get("max_det"), MAX_DET)
        yolo["max_det"] = MAX_DET
    if yolo.get("half") is not True:
        changes["half"] = (yolo.get("half", "не задан"), True)
        yolo["half"] = True
    if not changes:
        print("[=] imgsz и max_det уже маленькие, half включён — ничего не меняю")
        return 0
    shutil.copy2(CFG, BACKUP)
    cfg["yolo"] = yolo
    CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key, (before, after) in changes.items():
        print(f"[+] yolo.{key}: {before} -> {after}")
    print(f"[i] резервная копия: {BACKUP.name}")
    print("[i] откат:  copy /y config.json.bak-imgsz config.json")
    print("[i] проверь качество:  .venv\\Scripts\\python.exe evaluate.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
