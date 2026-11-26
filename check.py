"""Проверка бота: тесты -> калибровка. Запускается из check.cmd.

Ведёт себя как раньше: сначала все тесты, потом evaluate.py. Ничего не блокирует
и не требует ставить пакеты — только подсказывает, если тесты упали из-за них.

Ничего не перезаписывает: config.json и annotations.json создаются только если их
вообще нет (из эталонных *.example.json).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LINE = "=" * 60

try:  # чтобы наши строки и вывод тестов не перемешивались в консоли
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


def head(text: str) -> None:
    print()
    print(LINE)
    print("  " + text)
    print(LINE)


def bootstrap_file(name: str, example: str) -> None:
    target, src = ROOT / name, ROOT / example
    if target.exists() or not src.exists():
        return
    shutil.copy2(src, target)
    print(f"[i] {name} не было — создал из {example} (эталон, твои настройки не тронуты)")


def warn_missing_data() -> None:
    if not (ROOT / "models").is_dir():
        print("[!] нет папки models\\ — evaluate не загрузит веса (config.json -> yolo.weights)")
    if not (ROOT / "assets").is_dir():
        print("[!] нет папки assets\\ — не распознаются компас, нож, промпты")
    if not (ROOT / "dataset").is_dir():
        print("[!] нет папки dataset\\ — evaluate нечего проверять (нужны dataset\\images)")


def child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run(script_args: list[str], live: bool = True) -> tuple[int, str]:
    """Запустить python-скрипт, показывая его вывод по мере появления."""
    proc = subprocess.Popen(
        [sys.executable, *script_args], cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=child_env(), bufsize=1,
    )
    chunks: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        if live:
            print(line, end="")
        chunks.append(line)
    proc.wait()
    out = "".join(chunks)
    if not live:
        print(out.rstrip())
    return proc.returncode, out


def missing_modules(output: str) -> list[str]:
    return sorted(set(re.findall(r"No module named '([^'.]+)", output)))


def run_tests() -> tuple[bool, str]:
    head("ТЕСТЫ")
    print("[i] тестов около 250, обычно 30-90 секунд — это нормально")
    print()
    code, out = run(["-m", "unittest", "discover", "-v"])
    summary = [l for l in out.splitlines() if l.startswith(("Ran ", "OK", "FAILED"))]
    if summary:
        print()
        print("--- итог ---")
        for line in summary[-3:]:
            print(line)
    if code == 0:
        print("[+] Все тесты зелёные.")
        return True, out
    return False, out


def dependency_hint(out: str) -> None:
    mods = missing_modules(out)
    if not mods:
        return
    print()
    print(f"[!] Не хватает пакетов: {', '.join(mods)}")
    print(f"    {sys.executable} -m pip install -r requirements.txt")
    print("    (для NVIDIA: pip install -r requirements-cuda.txt)")


def run_evaluate() -> int:
    head("КАЛИБРОВКА (evaluate.py)")
    code, out = run(["evaluate.py"])
    print()
    if code == 0:
        print("[+] evaluate.py завершился без ошибок.")
    else:
        print(f"[!] evaluate.py вернул код {code} — смотри вывод выше.")
        dependency_hint(out)
    return code


def fingerprint_hint() -> None:
    path = ROOT / "diagnostics" / "report.json"
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    fp = data.get("fingerprint") or data.get("fingerprint_short")
    if fp:
        print(f"[i] отпечаток калибровки: {fp}")


def main() -> int:
    print(LINE)
    print("  ArchBot — проверка перед игрой")
    print(LINE)
    print(f"[i] папка проекта: {ROOT}")
    print(f"[i] Python: {sys.version.split()[0]} ({sys.executable})")
    print()

    bootstrap_file("config.json", "config.example.json")
    bootstrap_file("annotations.json", "annotations.example.json")
    warn_missing_data()

    ok, out = run_tests()
    if not ok:
        dependency_hint(out)
        print()
        print("[i] evaluate.py не запускаю, пока тесты красные.")
        print("    Пришли мне последние 30 строк вывода — разберу.")
        return 1

    code = run_evaluate()
    fingerprint_hint()
    return code


if __name__ == "__main__":
    with __import__("contextlib").suppress(KeyboardInterrupt):
        sys.exit(main())
