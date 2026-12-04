"""Собрать сборку бота с ограничением срока: 1 день, 7 дней или сколько скажешь.

    .venv\\Scripts\\python.exe make_timed_build.py --days 1
    .venv\\Scripts\\python.exe make_timed_build.py --days 7 --self-destruct wipe
    .venv\\Scripts\\python.exe make_timed_build.py --days 7 --out dist\\ArchBot-7d

Что делает:
  1. копирует рабочие файлы бота в dist\\ArchBot-<N>d (как make_build.py);
  2. вписывает в timelock.py этой копии: BUILD_DAYS, BUILD_ID, BUILD_HMAC_KEY;
  3. вставляет вызов timelock.enforce_or_exit() в начало bot.py и evaluate.py;
  4. кладёт install.cmd, Diagnostika.cmd, КАК_ЗАПУСТИТЬ.txt и СРОК.txt;
  5. пакует dist\\ArchBot-<N>d.zip.

Срок считается С МОМЕНТА ПЕРВОГО ЗАПУСКА у покупателя, время берётся из сети.
В исходниках ограничения нет — оно появляется только в собранной папке.
"""
from __future__ import annotations

import argparse
import json
import py_compile
import re
import shutil
import secrets
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# что попадает к покупателю (как в make_build.py, но без тестов и тренеровок)
RUNTIME_FILES = [
    "bot.py", "bot_profiles.py", "controller.py", "vision.py", "targeting.py", "screen_state.py",
    "flower_vision.py", "flower_controller.py",
    "exit_guard.py", "yolo_detector.py", "marker_detector.py", "marker_association.py",
    "marker_model.py", "windows_io.py", "trial_mode.py", "replay_recording.py",
    "evaluate.py", "dataset.py", "detection_metrics.py",
    "quiet_warnings.py", "supervisor.py",
    "human_monitor.py", "demo_schema.py", "teach.py",
    "policy_model.py", "policy_controller.py",
    "config.json", "annotations.json", "exit_annotations.json", "marker_annotations.json",
    "requirements.txt", "timelock.py", "pc_check.py", "README.md",
]
RUNTIME_DIRS = ["models", "assets", "dataset"]
SKIP_MODELS = ("marker_svm", "turtles-2026", "policy.pt")

GUARD = (
    "# --- ограничение срока сборки (вставлено make_timed_build.py) ---\n"
    "import timelock as _timelock\n"
    "_timelock.enforce_or_exit()\n"
    "# ---------------------------------------------------------------\n"
)

INSTALL_CMD = r"""@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
echo.
echo Installing ArchBot to your user folder...
set "TARGET=%LOCALAPPDATA%\ArchBot"
if not exist "%TARGET%" mkdir "%TARGET%"
robocopy "%~dp0." "%TARGET%" /E /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto fail
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\ArchBot.lnk'); $s.TargetPath='%TARGET%\ArchBot.cmd'; $s.WorkingDirectory='%TARGET%'; $s.Save()" >nul 2>nul
echo.
echo Done. Shortcut ArchBot created on your Desktop.
echo Folder: %TARGET%
echo.
pause
exit /b 0
:fail
echo Copy failed. Right click install.cmd - Run as administrator.
pause
exit /b 1
"""

DIAG_CMD = r"""@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=python"
:run
%PY% doctor.py
if exist doctor-report.txt start "" notepad doctor-report.txt
pause
"""

SROK_CMD = r"""@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=python"
:run
%PY% -c "import timelock; s=timelock.check(); print('build:', timelock.BUILD_ID); print('state:', s.state); print(s.message)"
pause
"""

EVAL_CMD = r"""@echo off
setlocal
set PYTHONUTF8=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=python"
:run
echo Checking recognition quality. On a GPU it takes 1-3 min, on a CPU 5-20 min.
echo Do not close this window.
%PY% evaluate.py
echo.
if exist diagnostics\report.json (echo DONE. Now you can start ArchBot.cmd) else (echo FAILED - send this window text to the seller)
pause
"""

TRIAL_CMD = r"""@echo off
setlocal
set PYTHONUTF8=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=python"
:run
%PY% bot.py --trial --trial-harvests 3 --trial-seconds 120
pause
"""

RUN_CMD = r"""@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=python"
:run
%PY% bot.py --menu --control --allow-bootstrap
if not "%ERRORLEVEL%"=="0" pause
"""


_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+([A-Za-z_]\w*)\s+import|import\s+([A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*))",
    re.MULTILINE)


def local_imports(text: str) -> set[str]:
    """Имена модулей, которые файл импортирует (верхний уровень)."""
    names: set[str] = set()
    for match in _IMPORT_RE.finditer(text):
        if match.group(1):
            names.add(match.group(1))
        elif match.group(2):
            for part in match.group(2).split(","):
                name = part.strip().split(".")[0]
                if name:
                    names.add(name)
    return names


def copy_missing_modules(target: Path, source: Path) -> list[str]:
    """Докопировать свои модули, которые импортируются, но не попали в список.

    Защита от «ModuleNotFoundError: No module named X» у покупателя:
    добавил новый .py в проект, забыл вписать в RUNTIME_FILES — он всё равно поедет.
    """
    added: list[str] = []
    queue = sorted(target.glob("*.py"))
    seen: set[str] = set()
    while queue:
        path = queue.pop(0)
        key = path.name
        if key in seen:
            continue
        seen.add(key)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for name in local_imports(text):
            if name in seen or (target / f"{name}.py").exists() \
                    or (target / f"{name}.pyc").exists():
                continue
            src = source / f"{name}.py"
            if not src.is_file():
                continue          # не наш модуль (mss, numpy, ultralytics...)
            shutil.copy2(src, target / f"{name}.py")
            added.append(f"{name}.py")
            seen.add(name)
            queue.append(target / f"{name}.py")
    return added


def copy_runtime(target: Path, want_dataset: bool, source: Path) -> list[str]:
    copied: list[str] = []
    for name in RUNTIME_FILES:
        src = source / name
        if src.is_file():
            shutil.copy2(src, target / name)
            copied.append(name)
    for name in RUNTIME_DIRS:
        src = source / name
        if not src.is_dir():
            continue
        if name == "dataset" and not want_dataset:
            continue
        dst = target / name
        for item in src.rglob("*"):
            if item.is_dir():
                continue
            if name == "models" and (item.name.startswith(SKIP_MODELS) or ".bak-" in item.name):
                continue
            relative = item.relative_to(src)
            (dst / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dst / relative)
            copied.append(f"{name}/{relative}")
    extra = copy_missing_modules(target, source)
    for name in extra:
        if name not in copied:
            copied.append(name)
    return copied


def human(minutes: int) -> str:
    if minutes >= 2880:
        return f"{minutes / 1440:.1f} дн."
    if minutes >= 60:
        return f"{minutes // 60} ч {minutes % 60} мин"
    return f"{minutes} мин"


def patch_timelock(target: Path, total_minutes: int, build_id: str, key: str, mode: str) -> None:
    path = target / "timelock.py"
    text = path.read_text(encoding="utf-8")
    text = text.replace("BUILD_MINUTES = 0", f"BUILD_MINUTES = {total_minutes}", 1)
    text = text.replace("BUILD_DAYS = 0",
                        f"BUILD_DAYS = {round(total_minutes / 1440, 4)}", 1)
    text = text.replace('BUILD_ID = "source"', f'BUILD_ID = "{build_id}"', 1)
    text = text.replace('BUILD_HMAC_KEY = ""', f'BUILD_HMAC_KEY = "{key}"', 1)
    text = text.replace('SELF_DESTRUCT = "stop"', f'SELF_DESTRUCT = "{mode}"', 1)
    path.write_text(text, encoding="utf-8")


def patch_guard(target: Path, names: list[str]) -> list[str]:
    patched = []
    for name in names:
        path = target / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if "timelock.enforce_or_exit" in text or "_timelock.enforce_or_exit" in text:
            continue
        lines = text.splitlines(keepends=True)
        # вставляем после первого блока docstring/комментариев и from __future__
        index = 0
        if lines and lines[0].lstrip().startswith('"""'):
            if lines[0].count('"""') >= 2:
                index = 1
            else:
                for i in range(1, len(lines)):
                    if '"""' in lines[i]:
                        index = i + 1
                        break
        while index < len(lines) and (lines[index].startswith("from __future__")
                                      or lines[index].strip().startswith("#")
                                      or not lines[index].strip()):
            index += 1
        lines.insert(index, GUARD)
        path.write_text("".join(lines), encoding="utf-8")
        patched.append(name)
    return patched


def write_docs(target: Path, total_minutes: int, build_id: str, mode: str) -> None:
    for text, name in ((INSTALL_CMD, "install.cmd"), (DIAG_CMD, "Diagnostika.cmd"),
                      (EVAL_CMD, "evaluate.cmd"), (SROK_CMD, "srok.cmd"),
                      (TRIAL_CMD, "trial.cmd"),
                      (RUN_CMD, "ArchBot.cmd")):
        if not text.isascii():
            raise SystemExit(f"[!] {name} должен быть только ASCII (cmd.exe ломает русский текст)")
        (target / name).write_bytes(text.replace("\n", "\r\n").encode("ascii"))
    (target / "СРОК.txt").write_text(
        f"Сборка: {build_id}\n"
        f"Срок: {human(total_minutes)} с момента первого запуска\n"
        f"Время сверяется по интернету (заголовок Date у google/cloudflare/ya/mail).\n"
        f"После окончания срока бот не запускается.\n"
        f"Режим окончания: {mode}\n",
        encoding="utf-8")
    (target / "КАК_ЗАПУСТИТЬ.txt").write_text(
        "ArchBot — как запустить\n"
        "==================================================\n\n"
        f"1. Распакуйте архив целиком в папку без русских букв (например C:\\ArchBot)\n"
        "   или запустите install.cmd — он установит бота в папку пользователя\n"
        "   и создаст ярлык на рабочем столе.\n\n"
        f"2. Срок доступа — {human(total_minutes)}. Он начинается с ПЕРВОГО запуска и сверяется\n"
        "   по интернету. Перевод часов назад не помогает.\n"
        "   Если интернета нет дольше 48 часов, бот попросит подключиться.\n\n"
        "3. Запустите Diagnostika.cmd — покажет, что не так с настройками.\n"
        "   Нужен режим «Оконный без рамки» 16:9 и масштаб интерфейса 100%.\n\n"
        "4. ПРОВЕРКА РАСПОЗНАВАНИЯ (обязательно, один раз)\n"
        "   Запустите evaluate.cmd. Окно не закрывайте.\n"
        "   На видеокарте NVIDIA это 1-3 минуты, на процессоре 5-20 минут.\n"
        "   В конце должно быть DONE. Если FAILED — пришлите текст окна продавцу.\n\n"
        "5. ЗАПУСК: ArchBot.cmd. Откроется меню выбора бота:\n"
        "     1. Кости           — фарм черепах\n"
        "     2. Лесоруб         — рубка деревьев (скоро)\n"
        "     3. Сборщик цветов  — сбор цветов\n"
        "     0. Выход\n"
        "   Без шага 4 боевой режим не стартует — это защита от неверных настроек экрана.\n\n"
        "   Быстрый тест без шага 4: trial.cmd (до 3 разделок, до 2 минут).\n\n"
        "6. Клавиши: F8 старт/продолжить, F9 пауза (нажать дважды — возврат в меню),\n"
        "   F10 — сразу вернуться в меню выбора бота (отпускает клавиши).\n\n"
        "Когда срок закончится, бот сам штатно завершится и отпустит клавиши.\n"
        "Продление — у продавца.\n",
        encoding="utf-8")


# эти файлы остаются как .py: с них начинается запуск и в них вставлена проверка срока
KEEP_SOURCE = {"bot.py", "evaluate.py", "pc_check.py"}


def compile_modules(target: Path) -> tuple[int, list[str]]:
    """Скомпилировать модули в .pyc и удалить .py. Исходники бота покупатель не увидит.

    Важно: .pyc привязан к версии Python. Собирай и раздавай одну и ту же версию
    (в портативной сборке runtime должен быть той же версии, что и .venv).
    """
    count, failed = 0, []
    for path in sorted(target.glob("*.py")):
        if path.name in KEEP_SOURCE:
            continue
        try:
            py_compile.compile(str(path), cfile=str(path.with_suffix(".pyc")),
                               doraise=True, optimize=2)
            path.unlink()
            count += 1
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{path.name}: {exc}")
    return count, failed


def zip_dir(target: Path, compresslevel: int = 1, progress: bool = True) -> Path:
    """Запаковать папку сборки в zip.

    compresslevel=1, а не 9: внутри 1+ ГБ уже сжатых DLL и .pyc, девятый уровень
    экономит 3-5% размера, но работает в 10 раз дольше (люди принимают это за
    зависание и закрывают окно — получается архив 0 КБ).
    """
    archive = target.with_suffix(".zip")
    items = [item for item in target.rglob("*") if item.is_file()]
    total = len(items)
    if progress:
        print(f"[i] архивирую {total} файлов в {archive.name} (1-3 минуты, не закрывай окно)")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=compresslevel) as zf:
        for index, item in enumerate(items, start=1):
            zf.write(item, item.relative_to(target.parent))
            if progress and index % 500 == 0:
                print(f"    {index}/{total} файлов...")
    size = archive.stat().st_size
    with zipfile.ZipFile(archive) as check:
        inside = check.namelist()
    if not inside:
        raise RuntimeError("архив пустой — в папке сборки нет файлов (или окно закрыли раньше)")
    if progress:
        print(f"[+] архив готов: {len(inside)} файлов, {size / 1024 ** 2:.0f} МБ")
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description="Сборка бота с ограничением срока")
    limit = parser.add_mutually_exclusive_group(required=True)
    limit.add_argument("--days", type=float, help="срок в днях (1, 7, 0.5 ...)")
    limit.add_argument("--hours", type=float, help="срок в часах (1, 12 ...)")
    limit.add_argument("--minutes", type=float, help="срок в минутах (5, 30 ...)")
    parser.add_argument("--out", default="", help="папка сборки (по умолчанию dist\\ArchBot-<N>d)")
    parser.add_argument("--self-destruct", choices=("stop", "wipe"), default="stop",
                        help="stop — просто не запускается; wipe — удалить код и модели")
    parser.add_argument("--no-dataset", action="store_true", help="не копировать dataset\\images")
    parser.add_argument("--no-zip", action="store_true", help="не паковать zip")
    parser.add_argument("--pyc", action="store_true",
                        help="отдать модули скомпилированными (.pyc вместо .py)")
    parser.add_argument("--source", default=str(ROOT), help="папка с исходниками бота")
    args = parser.parse_args()

    if args.minutes:
        total_minutes = int(round(args.minutes))
    elif args.hours:
        total_minutes = int(round(args.hours * 60))
    else:
        total_minutes = int(round(args.days * 1440))
    if total_minutes < 1:
        print("[!] срок должен быть не меньше одной минуты")
        return 1
    if total_minutes > 3650 * 1440:
        print("[!] срок больше 10 лет — проверь аргументы")
        return 1
    days = total_minutes / 1440
    source = Path(args.source).resolve()
    for name in ("bot.py", "timelock.py"):
        if not (source / name).is_file():
            print(f"[!] в {source} нет {name} — положи timelock.py в папку проекта")
            return 1

    build_id = f"AB{time.strftime('%Y%m%d')}-{total_minutes}m-{secrets.token_hex(3)}"
    target = Path(args.out) if args.out else source / "dist" / f"ArchBot-{total_minutes}m"
    target = target.resolve()
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    copied = copy_runtime(target, want_dataset=not args.no_dataset, source=source)

    key = secrets.token_hex(24)
    patch_timelock(target, total_minutes, build_id, key, args.self_destruct)
    patched = patch_guard(target, ["bot.py", "evaluate.py"])
    write_docs(target, total_minutes, build_id, args.self_destruct)
    if args.pyc:
        count, failed = compile_modules(target)
        print(f"  модулей скомпилировано в .pyc: {count}")
        for line in failed:
            print(f"  [!] не удалось скомпилировать {line}")

    size_mb = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 1024 ** 2
    print(f"Сборка: {build_id}")
    print(f"  срок: {human(total_minutes)} с первого запуска, режим окончания: {args.self_destruct}")
    print(f"  файлов скопировано: {len(copied)}")
    print(f"  проверка срока вставлена в: {', '.join(patched) or 'ничего'}")
    print(f"  папка: {target}  ({size_mb:.1f} МБ)")

    if not args.no_zip:
        archive = zip_dir(target)
        print(f"  архив: {archive}  ({archive.stat().st_size / 1024 ** 2:.1f} МБ)")

    print()
    print("Проверка перед продажей:")
    print(f"  {target}\\Diagnostika.cmd")
    print(f"  {target}\\evaluate.cmd    (проверка распознавания, шаг [1])")
    print(f"  {target}\\trial.cmd        (быстрый тест без калибровки)")
    print(f"  {target}\\ArchBot.cmd      (первый запуск = старт срока)")
    print(f"  python \"{target}\\timelock.py\"   — показать, сколько осталось")
    return 0


if __name__ == "__main__":
    sys.exit(main())
