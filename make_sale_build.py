"""Одна команда: готовая сборка для продажи.

Что получается:
  * работает БЕЗ установленного Python (внутри папки свой Python);
  * уже откалибрована (покупателю не нужно ничего запускать перед боем);
  * модули скомпилированы в .pyc (исходников не видно);
  * ограничение срока: время берётся из сети, от первого запуска;
  * zip рядом с папкой.

    .venv\\Scripts\\python.exe make_sale_build.py --days 1
    .venv\\Scripts\\python.exe make_sale_build.py --days 7 --cuda
    .venv\\Scripts\\python.exe make_sale_build.py --minutes 30 --no-dataset

Что нужно от тебя:
  * интернет (скачать embeddable Python ~11 МБ и пакеты);
  * свободно ~3 ГБ на диске (CPU) или ~7 ГБ (--cuda);
  * в папке проекта должны быть models\\, assets\\, dataset\\, config.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import make_timed_build as base

ROOT = Path(__file__).resolve().parent
PY_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
PY_TAG = f"{sys.version_info.major}{sys.version_info.minor}"
PY_URL = (f"https://www.python.org/ftp/python/{PY_VERSION}/"
          f"python-{PY_VERSION}-embed-amd64.zip")
PY_VERSION_USED = PY_VERSION

RUNTIME_RUN = r"""@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d "%~dp0"
if not exist "runtime\python\python.exe" goto nopy
"runtime\python\python.exe" bot.py --menu --control --allow-bootstrap
if not "%ERRORLEVEL%"=="0" pause
exit /b 0
:nopy
echo [!] runtime\python\python.exe not found - folder was not extracted fully.
pause
exit /b 1
"""

RUNTIME_EVAL = r"""@echo off
setlocal
set PYTHONUTF8=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d "%~dp0"
if not exist "runtime\python\python.exe" goto nopy
"runtime\python\python.exe" evaluate.py
pause
exit /b 0
:nopy
echo [!] runtime\python\python.exe not found - folder was not extracted fully.
pause
exit /b 1
"""

RUNTIME_DIAG = r"""@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
if exist "runtime\python\python.exe" goto run
set "PY=python"
goto call
:run
set "PY=runtime\python\python.exe"
:call
%PY% doctor.py
if exist doctor-report.txt start "" notepad doctor-report.txt
pause
"""

RUNTIME_TRIAL = r"""@echo off
setlocal
set PYTHONUTF8=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d "%~dp0"
if not exist "runtime\python\python.exe" goto nopy
"runtime\python\python.exe" bot.py --trial --trial-harvests 3 --trial-seconds 120
pause
exit /b 0
:nopy
echo [!] runtime\python\python.exe not found - folder was not extracted fully.
pause
exit /b 1
"""

RUNTIME_SROK = r"""@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist "runtime\python\python.exe" goto nopy
"runtime\python\python.exe" -c "import timelock; s=timelock.peek(); print('build:', timelock.BUILD_ID); print('state:', s.state); print(s.message)"
pause
exit /b 0
:nopy
echo [!] runtime\python\python.exe not found
pause
exit /b 1
"""

RUNTIME_PROVERKA = r"""@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist "runtime\python\python.exe" goto nopy
"runtime\python\python.exe" -c "import sys,platform;print('windows',platform.platform());print('python',sys.version.split()[0]);import numpy;print('numpy',numpy.__version__);import cv2;print('opencv',cv2.__version__);import mss;print('mss','ok');import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available());import ultralytics;print('ultralytics',ultralytics.__version__)" > proverka.txt 2>&1
type proverka.txt
echo.
echo Rezultat sokhranen v proverka.txt - prishlite etot fajl, esli chto-to ne rabotaet.
pause
exit /b 0
:nopy
echo [!] runtime\python\python.exe not found - raspakujte arhiv polnostyu.
pause
exit /b 1
"""


CMD_FILES = {
    "ArchBot.cmd": RUNTIME_RUN,
    "evaluate.cmd": RUNTIME_EVAL,
    "srok.cmd": RUNTIME_SROK,
    "proverka.cmd": RUNTIME_PROVERKA,
}

# Покупателю это не нужно: диагностика и пробный режим — инструменты продавца.
REMOVED_FILES = ("Diagnostika.cmd", "trial.cmd", "doctor.py", "doctor-report.txt",
                 "README.md", "pc_check.py")


def step(text: str) -> None:
    print()
    print("=" * 62)
    print("  " + text)
    print("=" * 62)


MIRRORS = (
    "https://www.python.org/ftp/python/{v}/python-{v}-embed-amd64.zip",
    "https://cdn.npmmirror.com/binaries/python/{v}/python-{v}-embed-amd64.zip",
    "https://mirrors.huaweicloud.com/python/{v}/python-{v}-embed-amd64.zip",
)
DOWNLOAD_TRIES = 3


def download_once(url: str, target: Path) -> bool:
    print(f"    {url}")
    partial = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=45) as response, partial.open("wb") as out:
            while True:
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except Exception as error:  # noqa: BLE001 — сеть бывает любой
        print(f"    не вышло: {type(error).__name__}: {error}")
        partial.unlink(missing_ok=True)
        return False
    if not zipfile.is_zipfile(partial) or partial.stat().st_size < 5 * 1024 * 1024:
        print("    файл скачался битым (маленький или не zip)")
        partial.unlink(missing_ok=True)
        return False
    partial.replace(target)
    print(f"[+] скачано: {target.stat().st_size / 1024 ** 2:.1f} МБ")
    return True


def available_versions(minor_prefix: str) -> list[str]:
    """Какие версии Python есть на python.org (для отката на соседний патч)."""
    try:
        with urllib.request.urlopen("https://www.python.org/ftp/python/", timeout=30) as response:
            page = response.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return []
    found = set()
    for match in re.finditer(r'href="(\d+\.\d+\.\d+)/"', page):
        version = match.group(1)
        if version.startswith(minor_prefix + "."):
            found.add(version)
    return sorted(found, key=lambda v: tuple(int(part) for part in v.split(".")), reverse=True)


def download_python(target: Path) -> Path | None:
    """Качаем embeddable Python: несколько зеркал и повторов, сеть бывает медленной."""
    if target.is_file():
        if zipfile.is_zipfile(target) and target.stat().st_size > 5 * 1024 * 1024:
            print(f"[i] уже скачано: {target.name} ({target.stat().st_size / 1024 ** 2:.1f} МБ)")
            return target
        print(f"[i] прежний {target.name} битый — качаю заново")
        target.unlink(missing_ok=True)

    target.parent.mkdir(parents=True, exist_ok=True)
    minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    print(f"[i] качаю embeddable Python {PY_VERSION} (~11 МБ)")
    for url_template in MIRRORS:
        url = url_template.format(v=PY_VERSION)
        for attempt in range(1, DOWNLOAD_TRIES + 1):
            print(f"[i] попытка {attempt}/{DOWNLOAD_TRIES}:")
            if download_once(url, target):
                return target
            time.sleep(2)

    # точного патча может не быть в природе (или зеркало его не отдаёт) — пробуем соседние
    print(f"[i] {PY_VERSION} не отдаётся, смотрю, какие есть версии {minor}.x ...")
    others = [v for v in available_versions(minor) if v != PY_VERSION][:4]
    for version in others:
        print(f"[i] пробую Python {version} (совместим: тот же {minor})")
        for url_template in MIRRORS[:2]:
            url = url_template.format(v=version)
            if download_once(url, target):
                global PY_VERSION_USED
                PY_VERSION_USED = version
                return target
    return None


def explain_manual_download(target: Path) -> None:
    print()
    print("=" * 62)
    print("  Python скачать автоматически не удалось (сеть/прокси)")
    print("=" * 62)
    print("Что сделать руками — 2 минуты:")
    print("  1) открой в браузере ссылку:")
    print(f"     https://www.python.org/ftp/python/{PY_VERSION}/"
          f"python-{PY_VERSION}-embed-amd64.zip")
    print("  2) сохрани файл в папку бота (рядом с make_sale_build.py), имя оставь как есть:")
    print(f"     {target}")
    print("  3) запусти сборку с указанием файла:")
    print(f"     .venv\\Scripts\\python.exe make_sale_build.py --minutes 60 "
          f"--python-zip \"{target.name}\"")
    print()
    print("Если скачал другой версией (например 3.13.7) — она должна совпадать с твоим")
    print("Python по major.minor. Текущий: " + PY_VERSION)


MSVC_DLLS = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll",
             "msvcp140_1.dll", "msvcp140_2.dll", "vcomp140.dll")


def pth_content(py_tag: str) -> str:
    """Содержимое pythonXY._pth для embeddable Python.

    Важно: пути в ._pth считаются от папки python.exe, а не от текущего каталога.
      "."  -> runtime/python
      ".." -> корень сборки, где лежат bot.py, evaluate.py, timelock.pyc и остальные модули
    Без ".." бот падал с «No module named 'timelock'» (пакеты импортировались,
    а свои модули — нет).
    """
    return f"python{py_tag}.zip\n.\n..\nLib\\site-packages\nimport site\n"


SITECUSTOMIZE = """# Добавляет корень сборки в sys.path.
# Нужно на случай, если pythonXY._pth не сработал как ожидалось: без этого был
# "ModuleNotFoundError: No module named 'timelock'" при запуске evaluate.py.
import sys
from pathlib import Path

_root = Path(sys.executable).resolve().parents[2]   # runtime\\python\\python.exe -> сборка
if _root.is_dir() and str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
"""


def install_sitecustomize(runtime: Path) -> Path:
    target = runtime / "Lib" / "site-packages" / "sitecustomize.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(SITECUSTOMIZE, encoding="utf-8")  # в комментариях кириллица
    print("[+] страховка sitecustomize.py установлена (корень сборки в sys.path)")
    return target


def copy_msvc_runtime(runtime: Path) -> int:
    """Кладём рядом с python.exe системные DLL C++ — их требует torch и opencv.

    На чистой Windows их часто нет (или старых версий), и покупатель получает
    «DLL load failed while importing torch». Проще положить файлы в сборку.
    """
    roots = [Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32",
             Path(sys.base_prefix), Path(sys.base_prefix) / "DLLs"]
    copied = 0
    for name in MSVC_DLLS:
        target = runtime / name
        if target.is_file():
            copied += 1
            continue
        for root in roots:
            candidate = root / name
            if candidate.is_file():
                try:
                    shutil.copy2(candidate, target)
                    copied += 1
                except OSError:
                    pass
                break
    return copied


def install_packages(build: Path, runtime: Path, use_cuda: bool) -> None:
    site_packages = runtime / "Lib" / "site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)
    pip = [sys.executable, "-m", "pip", "install", "--target", str(site_packages),
           "--no-warn-script-location", "--disable-pip-version-check", "--upgrade",
           "--retries", "10", "--timeout", "120"]

    requirements = build / ("requirements-cuda.txt" if use_cuda else "requirements.txt")
    if not requirements.is_file():
        requirements = build / "requirements.txt"
    lines = [line for line in requirements.read_text(encoding="utf-8").splitlines()]
    torch_lines = [l for l in lines if l.strip().lower().startswith(("torch", "torchvision"))]
    rest = [l for l in lines if l not in torch_lines]
    rest_file = build / "_requirements_rest.txt"
    rest_file.write_text("\n".join(rest) + "\n", encoding="utf-8")

    if not use_cuda and torch_lines:
        # CPU-сборка: torch берём с официального CPU-индекса — он в 5 раз меньше
        print("[i] ставлю torch CPU (download.pytorch.org/whl/cpu, ~200 МБ)...")
        command = pip + ["torch", "torchvision",
                         "--index-url", "https://download.pytorch.org/whl/cpu"]
        if subprocess.run(command, cwd=build).returncode != 0:
            raise SystemExit("[!] не удалось поставить torch CPU — проверь интернет/место на диске")

    print(f"[i] ставлю остальные пакеты по {requirements.name} (3-20 минут)...")
    if subprocess.run(pip + ["-r", str(rest_file)], cwd=build).returncode != 0:
        raise SystemExit("[!] pip не смог поставить пакеты — смотри вывод выше")
    if use_cuda and torch_lines:
        print("[i] ставлю torch с CUDA (это самая долгая часть, ~2.5 ГБ)...")
        if subprocess.run(pip + ["-r", str(requirements)], cwd=build).returncode != 0:
            raise SystemExit("[!] не удалось поставить torch с CUDA")
    rest_file.unlink(missing_ok=True)


def install_runtime(build: Path, python_zip: Path | None, use_cuda: bool,
                    cache_dir: Path | None = None) -> Path:
    runtime = build / "runtime" / "python"
    if runtime.is_dir():
        shutil.rmtree(runtime)
    runtime.mkdir(parents=True)

    # кэш скачанного Python держим отдельно от dist\, чтобы он не путался с тем,
    # что отправляем покупателю
    cache_root = cache_dir or (build.parent / ".build_cache")
    cache_root.mkdir(parents=True, exist_ok=True)
    cached = cache_root / f"python-{PY_VERSION}-embed-amd64.zip"
    if python_zip:
        source_zip = python_zip
        if not source_zip.is_file():
            raise SystemExit(f"[!] нет файла {source_zip} — проверь путь в --python-zip")
        if not zipfile.is_zipfile(source_zip):
            raise SystemExit(f"[!] {source_zip.name} — это не zip-архив Python")
    else:
        source_zip = download_python(cached)
        if source_zip is None:
            explain_manual_download(cached)
            raise SystemExit(1)
    with zipfile.ZipFile(source_zip) as zf:
        zf.extractall(runtime)
    print(f"[+] Python {PY_VERSION_USED} распакован в runtime\\python")

    # разрешаем пакеты и site-packages
    pth = next(runtime.glob("python*._pth"), None)
    if pth is None:
        raise SystemExit("[!] в архиве нет python*._pth — это не embeddable-сборка Python")
    pth.write_text(pth_content(PY_TAG), encoding="ascii")
    print("[+] python*._pth настроен (папка сборки + Lib\\site-packages + import site)")

    copied = copy_msvc_runtime(runtime)
    print(f"[+] DLL рантайма C++ скопировано: {copied} из {len(MSVC_DLLS)}"
          f"{'' if copied else ' (не критично, но лучше проверить на чистой машине)'}")

    install_packages(build, runtime, use_cuda)
    install_sitecustomize(runtime)
    return runtime


# Переменные, которые у покупателя ТОЖЕ есть: профиль, temp, системный диск.
# Их нельзя выкидывать — иначе библиотеки вроде ultralytics не найдут домашнюю папку
# (Path.home() падает с «Could not determine home directory»), хотя на его машине всё есть.
CLEAN_ENV_KEEP = ("SystemRoot", "SystemDrive", "windir", "TEMP", "TMP",
                  "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
                  "PROGRAMDATA", "COMSPEC", "PATHEXT", "USERNAME", "USERDOMAIN",
                  "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS")


def clean_env() -> dict:
    """Окружение «как у покупателя»: без твоих PYTHONPATH и с минимумом PATH."""
    env = {name: os.environ[name] for name in CLEAN_ENV_KEEP if name in os.environ}
    env.setdefault("SystemRoot", "C:\\Windows")
    env.setdefault("windir", env["SystemRoot"])
    root = env["SystemRoot"]
    env.setdefault("TEMP", env.get("TMP", "."))
    env.setdefault("TMP", env.get("TEMP", "."))
    env["PATH"] = root + "\\System32;" + root      # в PATH — только системное
    env["PYTHONUTF8"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def run_python(runtime: Path, build: Path, code: str, env: dict | None = None):
    result = subprocess.run([str(runtime / "python.exe"), "-c", code], cwd=build,
                            capture_output=True,
                            env=env if env is not None else clean_env())
    result.stdout = decode_console(result.stdout or b"")
    result.stderr = decode_console(result.stderr or b"")
    return result


def verify_runtime(runtime: Path, build: Path) -> None:
    """Проверяем импорты так, как это сделает бот на чужой машине."""
    checks = (
        ("numpy", "import numpy; print('numpy', numpy.__version__)"),
        ("opencv", "import cv2; print('opencv', cv2.__version__)"),
        ("mss", "import mss; print('mss ok')"),
        ("torch", "import torch; print('torch', torch.__version__, "
                  "'cuda', torch.cuda.is_available())"),
        ("ultralytics", "import ultralytics; print('ultralytics', ultralytics.__version__)"),
    )
    for name, code in checks:
        result = run_python(runtime, build, code)
        if result.returncode == 0:
            print(f"    [+] {name}: {result.stdout.strip()}")
            continue
        error = (result.stderr or result.stdout or "").strip()
        print(f"    [!!] {name} не импортируется:\n{error[-600:]}")
        if "DLL load failed" in error or "The specified module could not be found" in error:
            raise SystemExit(
                "[!] не хватает DLL рантайма C++.\n"
                f"    положи в {runtime} файлы vcruntime140.dll, vcruntime140_1.dll, "
                "msvcp140.dll (можно взять из C:\\Windows\\System32) и повтори сборку")
        if "Could not determine home directory" in error:
            raise SystemExit(
                "[!] в проверочном окружении нет USERPROFILE — это ошибка сборщика, "
                "а не твоей системы. Напиши мне, поправлю clean_env")
        raise SystemExit(
            f"[!] пакет {name} не импортируется — пришли этот вывод целиком.\n"
            "    Частая причина: пакеты ставились другим питоном, чем runtime")
    print("[+] проверка в чистом окружении пройдена: все пакеты импортируются")

    # вторая проверка: видят ли встроенный Python и НАШИ модули из папки сборки (кости + цветы + меню)
    result = run_python(
        runtime, build,
        "import timelock, vision, controller, bot_profiles, flower_vision, flower_controller; print('imports ok')",
    )
    if result.returncode != 0:
        error = (result.stderr or result.stdout or "").strip()
        raise SystemExit(
            "[!] встроенный Python не видит модули бота (timelock/vision/controller/flowers):\n"
            f"{error[-600:]}\n"
            "    это лечится содержимым pythonXY._pth — в нём должна быть строка '..'\n"
            "    проверь версию make_sale_build.py")
    print("[+] модули всех ботов (кости + цветы + меню) импортируются из папки сборки: ok")


def decode_console(raw: bytes) -> str:
    """Вывод дочернего Python: UTF-8, иначе cp866/cp1251, иначе как есть.

    Без этого в консоли появляется «[????] ?????? AB2026…: ???? ?????»
    вместо строчки про срок.
    """
    for codec in ("utf-8", "cp866", "cp1251"):
        try:
            return raw.decode(codec)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def calibrate(runtime: Path, build: Path) -> Path:
    print("[i] калибрую сборку (evaluate.py) — 1-3 минуты на GPU, до 20 на CPU...")
    result = subprocess.run([str(runtime / "python.exe"), "evaluate.py"], cwd=build,
                            capture_output=True, env=child_env())
    stdout = decode_console(result.stdout or b"")
    stderr = decode_console(result.stderr or b"")
    tail = "\n".join(stdout.strip().splitlines()[-6:])
    print(tail)
    report = build / "diagnostics" / "report.json"
    if result.returncode != 0 or not report.is_file():
        if "ModuleNotFoundError" in stderr:
            print("[!] встроенный Python не видит модуль бота — проверь, что в")
            print("    runtime\\python\\pythonXY._pth есть строка '..' и файл")
            print("    runtime\\python\\Lib\\site-packages\\sitecustomize.py существует.")
        print("[!] калибровка не прошла. Что бывает:")
        print("    * нет dataset\\images или кадры не совпадают с annotations.json")
        print("    * порог не пройден (passed=false) — тогда сборка запустится только в trial")
        if "ModuleNotFoundError" in stderr:
            lost = stderr.split("No module named")[-1].strip().strip("'\"") .split("'")[0]
            print(f"    [!] сборка не положила модуль {lost}.py — он есть в проекте,")
            print("        но не попал в список. Проверь, что make_timed_build.py свежий:")
            print("        в нём должен быть copy_missing_modules().")
        print(f"    подробнее: {stderr[-800:] if stderr else 'см. вывод выше'}")
        raise SystemExit(1)
    data = json.loads(report.read_text(encoding="utf-8"))
    print(f"[+] отпечаток: {data.get('fingerprint', '')[:16]}..., "
          f"passed={data.get('passed')}, ui_passed={data.get('ui_passed')}")
    clear_license(build)
    return report


def clear_license(build: Path) -> None:
    """Убираем состояние срока: иначе 60 минут начнутся ещё на твоей машине."""
    removed = []
    for name in ("license",):
        folder = build / name
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(name)
    for junk in build.glob("license*/"):
        shutil.rmtree(junk, ignore_errors=True)
        removed.append(junk.name)
    print(f"[+] состояние срока очищено ({', '.join(removed) if removed else 'нечего чистить'})")


ARTIFACT_DIRS = ("__pycache__", ".ultralytics", "license", ".pytest_cache")
ARTIFACT_FILES = ("proverka.txt", "doctor-report.txt", "_requirements_rest.txt",
                  "СРОК_ИСТЁК.txt")


def clean_artifacts(build: Path) -> list[str]:
    """Убираем мусор, который остаётся после калибровки и проверок.

    __pycache__ и .ultralytics — следы запуска на машине продавца (в .ultralytics
    могут остаться пути вида C:/Users/Andromeda/...), лишний вес и лишние вопросы.
    """
    removed: list[str] = []
    for name in ARTIFACT_DIRS:
        for folder in build.rglob(name):
            if folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)
                removed.append(str(folder.relative_to(build)))
    for pattern in ARTIFACT_FILES + ("*.log", "*.part", "*.bak-*"):
        for file in build.rglob(pattern):
            if file.is_file():
                file.unlink(missing_ok=True)
                removed.append(str(file.relative_to(build)))
    labels = [name for name in removed if name not in ("license",)]
    if labels:
        print(f"[+] убран мусор: {', '.join(sorted(set(labels))[:8])}"
              f"{' ...' if len(set(labels)) > 8 else ''}")
    return removed


def missing_modules(build: Path, source: Path) -> list[str]:
    """Модули, которые сборка импортирует, но забыла положить.

    Ловит «ModuleNotFoundError: No module named 'quiet_warnings'» ДО отправки.
    """
    present = {p.stem for p in build.glob("*.py")} | {p.stem for p in build.glob("*.pyc")}
    missing: list[str] = []
    for path in sorted(build.glob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for name in base.local_imports(text):
            if name in present:
                continue
            if (source / f"{name}.py").is_file():
                missing.append(f"{path.name} -> {name}")
    return missing


def final_checks(build: Path, portable: bool, source: Path | None = None) -> None:
    print()
    print("Проверка сборки перед отправкой:")
    ok = True

    def check(text: str, condition: bool) -> None:
        nonlocal ok
        print(f"  [{'ok' if condition else '!!'}] {text}")
        ok = ok and condition

    check("нет папки license (срок ещё не начался)", not (build / "license").exists())
    check("нет __pycache__ и .ultralytics", not any(
        (build / name).exists() for name in ("__pycache__", ".ultralytics")))
    check("есть diagnostics\\report.json (калибровка внутри)",
          (build / "diagnostics" / "report.json").is_file())
    check("нет controller.py / vision.py / flower_*.py (код скомпилирован)",
          not any((build / n).exists() for n in (
              "controller.py", "vision.py", "bot_profiles.py", "flower_vision.py", "flower_controller.py")))
    check("есть *.pyc", any(build.glob("*.pyc")))
    check("есть models\\", (build / "models").is_dir())
    check("есть assets\\flowers\\manifest.json (шаблоны сборщика цветов)",
          (build / "assets" / "flowers" / "manifest.json").is_file())
    if (build / "models" / "flowers.pt").is_file():
        print("  [ok] есть models\\flowers.pt (YOLO сборщика цветов вшита)")
    else:
        print("  [i] models\\flowers.pt нет — сборщик цветов будет работать в гибридном режиме")
    check("в ArchBot.cmd включено меню всех ботов (--menu)",
          (build / "ArchBot.cmd").is_file()
          and "--menu" in (build / "ArchBot.cmd").read_text(encoding="ascii", errors="ignore"))
    check("есть dataset\\images\\", (build / "dataset" / "images").is_dir())
    if portable:
        check("есть runtime\\python\\python.exe",
              (build / "runtime" / "python" / "python.exe").is_file())
        check("есть proverka.cmd", (build / "proverka.cmd").is_file())
    check("нет Diagnostika.cmd / trial.cmd", not any(
        (build / name).exists() for name in ("Diagnostika.cmd", "trial.cmd")))
    check("есть КАК_ЗАПУСТИТЬ.txt", (build / "КАК_ЗАПУСТИТЬ.txt").is_file())
    check("есть HOW_TO_RUN.txt", (build / "HOW_TO_RUN.txt").is_file())

    def instruction(name: str) -> str:
        path = build / name
        return path.read_text(encoding="utf-8-sig") if path.is_file() else ""

    cyrillic = [ch for ch in instruction("HOW_TO_RUN.txt") if "\u0400" <= ch <= "\u04ff"]
    check("HOW_TO_RUN.txt без кириллицы", not cyrillic)
    check("КАК_ЗАПУСТИТЬ.txt без английского блока",
          "ENGLISH VERSION" not in instruction("КАК_ЗАПУСТИТЬ.txt"))
    check("в инструкции нет trial/Diagnostika", "trial.cmd" not in
          (build / "КАК_ЗАПУСТИТЬ.txt").read_text(encoding="utf-8-sig"))
    if source is not None:
        lost = missing_modules(build, source)
        check("все модули бота на месте" + (f" (нет: {', '.join(lost)})" if lost else ""),
              not lost)
    if not ok:
        print("  ВНИМАНИЕ: не все пункты пройдены — не отправляй, пока не разберёшься.")


def compile_in_build(build: Path, name: str) -> Path:
    """Скомпилировать файл сборки ТЕМ питоном, который лежит внутри неё.

    Важно: .pyc должен быть создан той же версией Python, что и runtime,
    иначе покупатель получит «bad magic number».
    """
    runtime_python = build / "runtime" / "python" / "python.exe"
    exe = str(runtime_python) if runtime_python.is_file() else sys.executable
    source = build / name
    code = (f"import py_compile; py_compile.compile({name!r}, cfile={name!r}.replace('.py', '.pyc'),"
            " doraise=True, optimize=2)")
    result = subprocess.run([exe, "-c", code], cwd=build, capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise SystemExit(f"[!] не удалось скомпилировать {name}:\n"
                         f"{result.stdout}\n{result.stderr}")
    source.unlink(missing_ok=True)
    return build / name.replace(".py", ".pyc")


def clone_build(template: Path, target: Path, total: int, build_id: str, key: str,
                self_destruct: str, source: Path) -> Path:
    """Новая сборка из готовой: меняются только срок, build_id и ключ подписи.

    Пакеты, runtime и калибровка (diagnostics\\report.json) переносятся как есть —
    поэтому это 2-4 минуты вместо 40. Отпечаток калибровки от этого не зависит:
    timelock в него не входит.
    """
    needed = ("runtime/python/python.exe", "diagnostics/report.json", "models")
    missing = [name for name in needed if not (template / name).exists()]
    if missing:
        raise SystemExit(f"[!] в {template} нет: {', '.join(missing)}\n"
                         "    --clone работает только с готовой портативной сборкой")
    step(f"клонирую {template.name} -> {target.name}")
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(template, target)
    print("[+] файлы скопированы")

    shutil.copy2(source / "timelock.py", target / "timelock.py")
    base.patch_timelock(target, total, build_id, key, self_destruct)
    archive = compile_in_build(target, "timelock.py")
    print(f"[+] {archive.name} собран заново под {build_id}")

    check = subprocess.run([str(target / "runtime" / "python" / "python.exe"), "-c",
                            "import timelock; print(timelock.BUILD_ID, timelock.BUILD_MINUTES)"],
                           cwd=target, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
    if check.returncode != 0:
        raise SystemExit(f"[!] новый timelock.pyc не импортируется:\n{check.stderr[-500:]}")
    print(f"[+] проверка: {check.stdout.strip()}")

    base.write_docs(target, total, build_id, self_destruct)
    rewrite_cmd(target)
    remove_seller_only_files(target)
    write_kak_zapustit(target, total)
    clear_license(target)
    clean_artifacts(target)
    final_checks(target, portable=True, source=source)
    return target


def build_zip(folder: Path) -> Path:
    """Обёртка над zip_dir: единая точка для тестов и для --zip-only."""
    return base.zip_dir(folder)


KAK_ZAPUSTIT = """ArchBot — как запустить
==================================================

1. Распакуйте архив целиком в папку без русских букв (например C:\\ArchBot)
   или запустите install.cmd — он установит бота в папку пользователя
   и создаст ярлык на рабочем столе.

2. Срок доступа — {limit}. Отсчёт начинается с первого запуска ArchBot.cmd
   и сверяется по интернету: перевод часов назад не помогает.

3. Настройки игры: режим «Оконный без рамки» 16:9, яркость 67,
   угол обзора 100, расстояние камеры 80.
   Масштаб интерфейса Windows — 100%.

4. Проверка распознавания уже сделана при сборке: запускать ничего не нужно.
   Если вы меняли разрешение, яркость или видеокарту — запустите evaluate.cmd
   (на NVIDIA 1-3 минуты, на процессоре 5-20 минут) и дождитесь DONE.

5. ЗАПУСК: ArchBot.cmd (двойной клик). Окно не закрывайте.
   Откроется меню выбора бота:
     1. Кости           — фарм черепах
     2. Лесоруб         — рубка деревьев (скоро)
     3. Сборщик цветов  — сбор цветов
     0. Выход
   Выберите нужный режим (1 или 3), зайдите в игру и нажмите F8.

6. Клавиши:
     F8  — старт / продолжить (в окне игры)
     F9  — пауза (нажать дважды — вернуться в меню выбора бота)
     F10 — сразу выйти в меню выбора бота (отпускает клавиши)

7. Если что-то не работает — запустите proverka.cmd и пришлите
   файл proverka.txt продавцу.

Когда срок закончится, бот сам штатно завершится и отпустит клавиши.
Продление — у продавца.
"""


KAK_ZAPUSTIT_EN = """ArchBot - how to run
==================================================

1. Extract the whole archive into a folder without Cyrillic characters
   (for example C:\\ArchBot), or run install.cmd - it installs the bot into
   your user folder and creates a shortcut on the desktop.

2. Access period: {limit}. The countdown starts on the first launch of
   ArchBot.cmd and is verified over the internet: moving the system clock
   back does not help.

3. Game settings: Windowed Fullscreen 16:9, brightness 67,
   camera FOV 100, camera distance 80.
   Windows display scaling must be 100%.

4. The recognition check is ALREADY DONE in this build - nothing to run.
   If you changed the resolution, brightness or your graphics card,
   run evaluate.cmd (1-3 minutes on NVIDIA, 5-20 minutes on CPU)
   and wait for DONE.

5. START: double-click ArchBot.cmd. Do not close the window.
   A bot selection menu will open:
     1. Bones    - turtle farming
     2. Lumber   - tree chopping (coming soon)
     3. Flowers  - flower gathering
     0. Exit
   Pick a mode (1 or 3), switch to the game window and press F8.

6. Keys:
     F8  - start / resume (in the game window)
     F9  - pause (press twice to return to the bot menu)
     F10 - return to the bot menu immediately (releases all keys)

7. If something does not work, run proverka.cmd and send the file
   proverka.txt to the seller.

When the period is over the bot shuts down cleanly and releases all keys.
Renewal - contact the seller.
"""


def _write_windows_text(path: Path, text: str) -> None:
    """UTF-8 с BOM и переводы строк CRLF — «Блокнот» откроет как надо."""
    body = text.rstrip("\n").replace("\r\n", "\n").replace("\n", "\r\n")
    path.write_text(body + "\r\n", encoding="utf-8-sig")


def write_kak_zapustit(build: Path, total: int) -> Path:
    """Две отдельные инструкции: русская и английская.

    КАК_ЗАПУСТИТЬ.txt  — только русский текст.
    HOW_TO_RUN.txt     — только английский текст.
    Оба в UTF-8 с BOM, иначе «Блокнот» покажет кракозябры.
    """
    _write_windows_text(build / "КАК_ЗАПУСТИТЬ.txt",
                        KAK_ZAPUSTIT.format(limit=base.human(total)))
    _write_windows_text(build / "HOW_TO_RUN.txt",
                        KAK_ZAPUSTIT_EN.format(limit=_human_en(total)))
    return build / "КАК_ЗАПУСТИТЬ.txt"


def _human_en(minutes: float) -> str:
    """«1 ч 0 мин» -> «1 h 0 min» для англоязычной инструкции."""
    minutes = max(minutes, 0)
    if minutes >= 2880:
        return f"{minutes / 1440:.1f} days"
    if minutes >= 60:
        return f"{int(minutes // 60)} h {int(minutes % 60)} min"
    return f"{int(round(minutes))} min"


def remove_seller_only_files(build: Path) -> list[str]:
    """Убрать диагностику и пробный запуск: покупателю они не нужны."""
    removed = []
    for name in REMOVED_FILES:
        for path in build.glob(name):
            if path.is_file():
                path.unlink(missing_ok=True)
                removed.append(name)
    if removed:
        print(f"[+] убрано из сборки (только для продавца): {', '.join(removed)}")
    return removed


def rewrite_cmd(build: Path) -> None:
    for name, text in CMD_FILES.items():
        (build / name).write_bytes(text.replace("\n", "\r\n").encode("ascii"))
    print(f"[+] .cmd-файлы переписаны на встроенный Python: {', '.join(CMD_FILES)}")


def self_check() -> None:
    """Ловим ошибки в самом сборщике до того, как он начнёт 20 минут качать пакеты."""
    required = ("RUNTIME_RUN", "RUNTIME_EVAL", "RUNTIME_SROK", "RUNTIME_PROVERKA",
                "CMD_FILES", "REMOVED_FILES", "KAK_ZAPUSTIT", "KAK_ZAPUSTIT_EN",
                "MSVC_DLLS", "MIRRORS", "PY_VERSION", "PY_TAG")
    missing = [name for name in required if name not in globals()]
    if missing:
        raise SystemExit(f"[!] в make_sale_build.py не хватает: {', '.join(missing)}\n"
                         "    скачай свежий bot_clean_2026-11-18_flat.zip и распакуй с заменой")
    result = subprocess.run([sys.executable, "-m", "pip", "--version"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("[!] у этого Python нет pip (или он сломан):\n"
                         f"    {sys.executable}\n"
                         "    попробуй: .venv\\Scripts\\python.exe -m ensurepip --upgrade")
    print(f"[+] самопроверка сборщика пройдена (pip: {result.stdout.strip()[:40]}...)")


def main() -> int:
    self_check()
    parser = argparse.ArgumentParser(description="Готовая сборка для продажи (без Python, с калибровкой)")
    limit = parser.add_mutually_exclusive_group(required=False)
    limit.add_argument("--days", type=float)
    limit.add_argument("--hours", type=float)
    limit.add_argument("--minutes", type=float)
    parser.add_argument("--cuda", action="store_true", help="сборка с CUDA (torch ~2.5 ГБ)")
    parser.add_argument("--with-policy", action="store_true",
                        help="включить обученную политику (models/policy.npz) по умолчанию у покупателя")
    parser.add_argument("--self-destruct", choices=("stop", "wipe"), default="stop")
    parser.add_argument("--no-dataset", action="store_true", help="не включать dataset\\images")
    parser.add_argument("--no-portable", action="store_true", help="без встроенного Python (для отладки)")
    parser.add_argument("--no-pyc", action="store_true", help="оставить .py (по умолчанию .pyc)")
    parser.add_argument("--no-zip", action="store_true")
    parser.add_argument("--python-zip", default="", help="свой python-embed-amd64.zip")
    parser.add_argument("--clone", default="", metavar="ПАПКА",
                        help="новая сборка из уже готовой (свой build_id и срок), без пересборки пакетов")
    parser.add_argument("--zip-only", default="", metavar="ПАПКА",
                        help="только запаковать готовую папку сборки, без пересборки")
    parser.add_argument("--out", default="")
    parser.add_argument("--source", default=str(ROOT))
    args = parser.parse_args()

    source = Path(args.source).resolve()

    if args.zip_only:
        folder = Path(args.zip_only)
        if not folder.is_absolute():
            folder = (source / folder).resolve()
        if not folder.is_dir():
            print(f"[!] нет папки {folder}")
            return 1
        old = folder.with_suffix(".zip")
        if old.is_file():
            old.unlink()
            print(f"[i] старый архив удалён: {old.name}")
        try:
            archive = build_zip(folder)
        except RuntimeError as error:
            print(f"[!] {error}")
            return 1
        print(f"[+] готово: {archive}  ({archive.stat().st_size / 1024 ** 2:.0f} МБ)")
        return 0
    if args.minutes:
        total = int(round(args.minutes))
    elif args.hours:
        total = int(round(args.hours * 60))
    elif args.days:
        total = int(round(args.days * 1440))
    else:
        print("[!] укажи срок сборки: --minutes 60 (или --hours 2, --days 1)")
        return 1
    if not args.zip_only and total < 1:
        print("[!] срок меньше минуты")
        return 1

    if args.clone:
        template = Path(args.clone)
        if not template.is_absolute():
            template = (source / args.clone).resolve()
        if not template.is_dir():
            print(f"[!] нет папки {template}")
            return 1
        build_id = f"AB{time.strftime('%Y%m%d')}-{total}m-{os.urandom(3).hex()}"
        key = os.urandom(24).hex()
        target = Path(args.out).resolve() if args.out else source / "dist" / f"ArchBot-{total}m"
        clone_build(template, target, total, build_id, key, args.self_destruct, source)
        if not args.no_zip:
            archive = build_zip(target)
            print(f"[+] архив: {archive}  ({archive.stat().st_size / 1024 ** 2:.0f} МБ)")
        print()
        what = target.name if args.no_zip else f"{target.name}.zip"
        print(f"Готово: {build_id}. Покупателю отправляй только {what}")
        return 0

    if not args.no_portable and sys.platform != "win32":
        print("[!] портативную сборку можно делать только на Windows "
              "(для отладки структуры есть --no-portable)")
        return 1

    needed_gb = 0 if args.no_portable else (8 if args.cuda else 3)
    free_gb = shutil.disk_usage(str(source)).free / 1024 ** 3
    if needed_gb and free_gb < needed_gb:
        print(f"[!] на диске {free_gb:.1f} ГБ, а нужно минимум {needed_gb} ГБ "
              f"({'CUDA' if args.cuda else 'CPU'}) — почисти место или укажи --out на другой диск")
        return 1

    for name in ("bot.py", "timelock.py", "evaluate.py", "config.json"):
        if not (source / name).is_file():
            print(f"[!] в {source} нет {name} — сборка невозможна")
            return 1

    step("1/6 копирую файлы бота")
    build_id = f"AB{time.strftime('%Y%m%d')}-{total}m-{os.urandom(3).hex()}"
    target = Path(args.out).resolve() if args.out else source / "dist" / f"ArchBot-{total}m"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    copied = base.copy_runtime(target, want_dataset=not args.no_dataset, source=source)
    print(f"[+] файлов: {len(copied)}")

    # Настройка обученной политики в копии сборки покупателя
    target_cfg_path = target / "config.json"
    has_policy = (target / "models" / "policy.npz").is_file()
    if target_cfg_path.is_file():
        t_cfg = json.loads(target_cfg_path.read_text(encoding="utf-8"))
        pol_cfg = t_cfg.setdefault("policy", {})
        if args.with_policy:
            if not has_policy:
                print("[!] запрошен --with-policy, но нет models\\policy.npz (сначала обучи через teach.cmd / train_policy.cmd)")
                return 1
            pol_cfg["enabled"] = True
            target_cfg_path.write_text(json.dumps(t_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print("[+] обученная политика ВКЛЮЧЕНА по умолчанию у покупателя (models\\policy.npz)")
        elif has_policy:
            state_str = "ВКЛЮЧЕНА" if pol_cfg.get("enabled") else "лежит в models\\policy.npz, но выключена (добавь --with-policy чтобы включить)"
            print(f"[i] нейрополитика: {state_str}")

    step("2/6 вписываю срок и проверку при старте")
    base.patch_timelock(target, total, build_id, os.urandom(24).hex(), args.self_destruct)
    base.patch_guard(target, ["bot.py", "evaluate.py"])
    base.write_docs(target, total, build_id, args.self_destruct)
    rewrite_cmd(target)
    remove_seller_only_files(target)
    write_kak_zapustit(target, total)
    print(f"[+] build_id: {build_id}, срок: {base.human(total)}")

    runtime = None
    if args.no_portable:
        print("[i] --no-portable: встроенный Python не ставится (сборка запустится только там, где есть Python)")
    else:
        step("3/6 встроенный Python (без него у покупателя ничего не запустится)")
        python_zip = Path(args.python_zip) if args.python_zip else None
        if python_zip is not None and not python_zip.is_absolute():
            python_zip = (source / python_zip).resolve()
        runtime = install_runtime(target, python_zip, args.cuda,
                                  cache_dir=source / ".build_cache")
        verify_runtime(runtime, target)

    if not args.no_pyc:
        step("4/6 компилирую модули в .pyc")
        count, failed = base.compile_modules(target)
        print(f"[+] скомпилировано: {count}")
        for line in failed:
            print(f"[!] {line}")
    else:
        print("[i] .pyc не делаю (--no-pyc)")

    if runtime is not None:
        step("5/6 калибрую сборку (отпечаток считается по файлам, папка не важна)")
        calibrate(runtime, target)
    else:
        print("[i] калибровка пропущена (нет портативного Python)")

    clean_artifacts(target)
    final_checks(target, portable=not args.no_portable,
                 source=Path(args.source).resolve())

    step("6/6 размер и архив")
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 1024 ** 2
    print(f"[+] папка: {target}  ({size / 1024:.2f} ГБ)")
    if not args.no_zip:
        need = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 1024 ** 3
        free = shutil.disk_usage(str(target)).free / 1024 ** 3
        if free < need * 0.9:
            print(f"[!] для архива нужно ~{need * 0.9:.1f} ГБ, свободно {free:.1f} ГБ")
            print("    можно не архивировать: --no-zip, или --out на другой диск")
            return 1
        archive = build_zip(target)
        print(f"[+] архив: {archive}  ({archive.stat().st_size / 1024 ** 2:.0f} МБ)")

    print()
    print("Что проверить перед отправкой покупателю:")
    print(f"  {target}\\srok.cmd       — срок и остаток")
    print(f"  {target}\\ArchBot.cmd    — боевой запуск (калибровка уже внутри)")
    print(f"  {target}\\proverka.cmd   — отчёт о версиях (пришли его, если не работает)")
    print()
    print()
    print("Покупателю отправляй ТОЛЬКО файл:")
    print(f"  {target.with_suffix('.zip')}")
    print(f"  папку {target.name}\\ — не отправляй (это её содержимое),")
    print("  python-*-embed-amd64.zip — не отправляй (это внутренний кэш сборщика).")
    print()
    print("Не запускай ArchBot.cmd у себя перед отправкой — иначе срок начнётся у тебя.")
    print("Если проверял — удали license\\ и пересобери архив.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("\n[!] остановлено пользователем")
        sys.exit(130)
    except Exception:  # noqa: BLE001 — хотим понятное сообщение, а не простыню
        import traceback
        print()
        print("=" * 62)
        print("  Сборка упала с ошибкой — пришли этот вывод целиком")
        print("=" * 62)
        traceback.print_exc()
        print()
        print("Что уже сделано: " + str(Path("dist")))
        print("Можно просто запустить команду ещё раз — скачанное не пропадёт.")
        sys.exit(1)
