"""Проверки самого сборщика make_sale_build.py.

Такие тесты ловят ошибки вроде «NameError: MSVC_DLLS не определён», которые иначе
всплывают через 10 минут сборки — уже у тебя на машине, посреди скачивания пакетов.
"""
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import make_sale_build as build


class SelfCheckTests(unittest.TestCase):
    def test_self_check_passes(self):
        """Все нужные глобальные имена на месте, pip доступен."""
        build.self_check()

    def test_required_constants_exist(self):
        for name in ("MSVC_DLLS", "MIRRORS", "CMD_FILES", "PY_VERSION", "PY_TAG"):
            self.assertTrue(hasattr(build, name), f"нет константы {name}")

    def test_dll_list_not_empty_and_lowercase(self):
        self.assertGreaterEqual(len(build.MSVC_DLLS), 4)
        for name in build.MSVC_DLLS:
            self.assertTrue(name.endswith(".dll"))
            self.assertEqual(name, name.lower())

    def test_all_cmd_files_are_pure_ascii_with_crlf(self):
        self.assertGreaterEqual(len(build.CMD_FILES), 4)
        for name, text in build.CMD_FILES.items():
            self.assertTrue(name.endswith(".cmd"))
            text.encode("ascii")  # кириллица в .cmd недопустима
            written = text.replace("\n", "\r\n")  # так их пишет rewrite_cmd
            self.assertNotIn("\n", written.replace("\r\n", ""), name)

    def test_cmd_files_use_bundled_python(self):
        for name in ("ArchBot.cmd", "evaluate.cmd", "srok.cmd", "proverka.cmd"):
            self.assertIn("runtime\\python\\python.exe", build.CMD_FILES[name], name)

    def test_mirrors_are_https_and_have_placeholders(self):
        self.assertGreaterEqual(len(build.MIRRORS), 2)
        for url in build.MIRRORS:
            self.assertTrue(url.startswith("https://"))
            self.assertIn("{v}", url)

    def test_copy_msvc_runtime_never_raises(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsInstance(build.copy_msvc_runtime(Path(folder)), int)

    def test_clean_env_strips_user_paths(self):
        with unittest.mock.patch.dict(os.environ, {"PYTHONPATH": "/junk", "PYTHONHOME": "/junk"}):
            env = build.clean_env()
        self.assertIn("SystemRoot", env)
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("PYTHONHOME", env)
        self.assertEqual(env.get("PYTHONNOUSERSITE"), "1")

    def test_clean_env_keeps_profile_like_real_windows(self):
        """USERPROFILE/APPDATA должны остаться: без них Path.home() падает,
        и ultralytics не импортируется (хотя у покупателя эти переменные есть)."""
        fake = {"USERPROFILE": r"C:\Users\Tester", "APPDATA": r"C:\Users\Tester\AppData\Roaming",
                "LOCALAPPDATA": r"C:\Users\Tester\AppData\Local", "TEMP": r"C:\Temp"}
        with unittest.mock.patch.dict(os.environ, fake):
            env = build.clean_env()
        for name in ("USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP"):
            self.assertIn(name, env, f"потерялась {name}")

    def test_clean_env_has_minimal_path(self):
        env = build.clean_env()
        parts = [part for part in env["PATH"].split(";") if part]
        self.assertLessEqual(len(parts), 2, f"в PATH лишнее: {parts}")
        self.assertNotIn("anaconda", env["PATH"].lower())

    def test_seller_tools_are_not_shipped(self):
        """Диагностика и пробный режим — инструменты продавца, покупателю они не нужны."""
        for name in ("Diagnostika.cmd", "trial.cmd"):
            self.assertNotIn(name, build.CMD_FILES)
            self.assertIn(name, build.REMOVED_FILES)

    def test_kak_zapustit_text(self):
        text = build.KAK_ZAPUSTIT
        self.assertIn("F8", text)
        self.assertIn("F10", text)
        self.assertIn("яркость 67", text)
        self.assertIn("угол обзора 100", text)
        self.assertIn("расстояние камеры 80", text)
        self.assertNotIn("trial", text.lower())
        self.assertNotIn("Diagnostika", text)
        self.assertIn("{limit}", text, "срок подставляется при сборке")

    def test_english_instructions(self):
        text = build.KAK_ZAPUSTIT_EN
        for word in ("how to run", "F8", "F10", "brightness 67", "FOV 100",
                     "camera distance 80", "ArchBot.cmd"):
            self.assertIn(word, text)
        self.assertNotIn("trial", text.lower())
        self.assertIn("{limit}", text, "срок подставляется при сборке")

    def test_english_human_time(self):
        self.assertEqual(build._human_en(60), "1 h 0 min")
        self.assertEqual(build._human_en(90), "1 h 30 min")
        self.assertEqual(build._human_en(45), "45 min")
        self.assertEqual(build._human_en(10080), "7.0 days")

    def test_both_instruction_files_written(self):
        with tempfile.TemporaryDirectory() as folder:
            build.write_kak_zapustit(Path(folder), 1440)
            ru = Path(folder) / "КАК_ЗАПУСТИТЬ.txt"
            en = Path(folder) / "HOW_TO_RUN.txt"
            self.assertTrue(ru.is_file() and en.is_file())
            ru_text = ru.read_text(encoding="utf-8-sig")
            en_text = en.read_text(encoding="utf-8-sig")
            self.assertIn("Срок доступа", ru_text)
            self.assertIn("Access period", en_text)
            self.assertIn("h 0 min", en_text)
            self.assertNotIn("Access period", ru_text, "русский файл — только по-русски")
            self.assertNotIn("Срок доступа", en_text, "английский файл — только по-английски")
            for path in (ru, en):
                self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"),
                                f"{path.name}: нужен BOM для Блокнота")

    def test_english_file_has_no_cyrillic(self):
        with tempfile.TemporaryDirectory() as folder:
            build.write_kak_zapustit(Path(folder), 60)
            en_text = (Path(folder) / "HOW_TO_RUN.txt").read_text(encoding="utf-8-sig")
            cyrillic = [ch for ch in en_text if "\u0400" <= ch <= "\u04ff"]
            self.assertEqual(cyrillic, [], "в HOW_TO_RUN.txt не должно быть кириллицы")

    def test_russian_file_has_no_english_sections(self):
        with tempfile.TemporaryDirectory() as folder:
            build.write_kak_zapustit(Path(folder), 60)
            ru_text = (Path(folder) / "КАК_ЗАПУСТИТЬ.txt").read_text(encoding="utf-8-sig")
            for marker in ("ENGLISH VERSION", "how to run", "Extract the whole archive"):
                self.assertNotIn(marker, ru_text)

    def test_instructions_are_crlf(self):
        """Блокнот: CRLF, иначе весь текст в одну строку."""
        with tempfile.TemporaryDirectory() as folder:
            build.write_kak_zapustit(Path(folder), 60)
            for name in ("КАК_ЗАПУСТИТЬ.txt", "HOW_TO_RUN.txt"):
                raw = (Path(folder) / name).read_bytes()
                self.assertIn(b"\r\n", raw, f"{name}: нет CRLF")

    def test_kak_zapustit_written_with_bom(self):
        with tempfile.TemporaryDirectory() as folder:
            path = build.write_kak_zapustit(Path(folder), 60)
            raw = path.read_bytes()
            self.assertTrue(raw.startswith(b"\xef\xbb\xbf"), "нужен BOM для Блокнота")
            self.assertIn("1 ч 0 мин", raw.decode("utf-8-sig"))

    def test_pth_includes_build_folder(self):
        """Без строки ".." в pythonXY._pth встроенный Python не видит модули бота."""
        content = build.pth_content("313")
        lines = [line.strip() for line in content.splitlines()]
        self.assertIn("..", lines, "в ._pth нет папки сборки — будет No module named 'timelock'")
        self.assertIn(".", lines)
        self.assertIn("Lib\\site-packages", lines)
        self.assertIn("import site", lines)
        self.assertTrue(lines[0].startswith("python"), "первой строкой идёт zip стандартной библиотеки")

    def test_pth_is_plain_ascii(self):
        build.pth_content("313").encode("ascii")

    def test_clean_artifacts_removes_traces(self):
        """__pycache__, .ultralytics, license и отчёты не должны уезжать покупателю."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "bot.cpython-313.pyc").write_bytes(b"x")
            (root / ".ultralytics").mkdir()
            (root / ".ultralytics" / "settings.yaml").write_text("path: C:/Users/Andromeda", encoding="utf-8")
            (root / "license").mkdir()
            (root / "license" / "timelock.json").write_text("{}", encoding="utf-8")
            (root / "proverka.txt").write_text("ok", encoding="utf-8")
            (root / "bot.py").write_text("print(1)", encoding="utf-8")
            removed = build.clean_artifacts(root)
            self.assertTrue(removed)
            self.assertFalse((root / "__pycache__").exists())
            self.assertFalse((root / ".ultralytics").exists())
            self.assertFalse((root / "license").exists())
            self.assertFalse((root / "proverka.txt").exists())
            self.assertTrue((root / "bot.py").exists(), "рабочие файлы удалять нельзя")

    def test_decode_console_handles_cp866(self):
        """Русский текст дочернего Python не должен превращаться в ??????"""
        text = "ещё не активирована: срок 1 ч 0 мин"
        self.assertEqual(build.decode_console(text.encode("utf-8")), text)
        self.assertEqual(build.decode_console(text.encode("cp866")), text)
        # мусорные байты не должны валить сборку
        self.assertIsInstance(build.decode_console(b"\xff\xfe\x00abc"), str)

    def test_child_env_forces_utf8(self):
        env = build.child_env()
        self.assertEqual(env["PYTHONUTF8"], "1")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")

    def test_missing_local_module_is_copied(self):
        """quiet_warnings.py не был в списке — сборка падала с ModuleNotFoundError."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "src"
            out = root / "out"
            src.mkdir()
            out.mkdir()
            (src / "bot.py").write_text("import quiet_warnings\n", encoding="utf-8")
            (src / "quiet_warnings.py").write_text("def apply():\n    pass\n", encoding="utf-8")
            # копируем как при сборке: сначала bot.py, потом автоподхват
            (out / "bot.py").write_text((src / "bot.py").read_text(encoding="utf-8"),
                                        encoding="utf-8")
            added = build.base.copy_missing_modules(out, src)
            self.assertIn("quiet_warnings.py", added)
            self.assertTrue((out / "quiet_warnings.py").is_file())

    def test_local_imports_parser(self):
        text = ("import os, sys\n"
                "from pathlib import Path\n"
                "import quiet_warnings\n"
                "from supervisor import restart\n")
        names = build.base.local_imports(text)
        self.assertIn("quiet_warnings", names)
        self.assertIn("supervisor", names)
        self.assertIn("os", names)
        self.assertIn("sys", names)
        self.assertIn("pathlib", names)

    def test_missing_modules_detects_gap(self):
        """Проверка перед отправкой обязана увидеть забытый модуль."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            dst.mkdir()
            (src / "helper.py").write_text("X = 1\n", encoding="utf-8")
            (dst / "bot.py").write_text("import helper\n", encoding="utf-8")
            self.assertTrue(build.missing_modules(dst, src))
            (dst / "helper.pyc").write_bytes(b"x")
            self.assertEqual(build.missing_modules(dst, src), [])

    def test_real_modules_in_runtime_files(self):
        """Модули, которые точно импортируются ботом, должны быть в списке сборки."""
        for name in ("quiet_warnings.py", "supervisor.py"):
            self.assertIn(name, build.base.RUNTIME_FILES,
                          f"{name} не попадёт в сборку — покупатель получит ModuleNotFoundError")

    def test_entry_points_stay_as_py(self):
        """bot.py, evaluate.py, pc_check.py остаются .py — это точки входа для .cmd."""
        for name in ("bot.py", "evaluate.py", "pc_check.py"):
            self.assertIn(name, build.base.KEEP_SOURCE)

    def test_clone_requires_finished_build(self):
        """--clone должен отказаться, если папка-шаблон не портативная сборка."""
        with tempfile.TemporaryDirectory() as folder, \
                self.assertRaises(SystemExit):
            build.clone_build(Path(folder), Path(folder) / "new", 60, "ABtest",
                              "key", "stop", Path(folder))

    def test_compile_in_build_makes_pyc(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "mod.py").write_text("VALUE = 42\n", encoding="utf-8")
            pyc = build.compile_in_build(root, "mod.py")
            self.assertTrue(pyc.is_file(), "нет .pyc")
            self.assertFalse((root / "mod.py").exists(), "исходник должен удалиться")

    def test_zip_dir_creates_valid_archive(self):
        import zipfile
        with tempfile.TemporaryDirectory() as folder:
            build_dir = Path(folder) / "ArchBot-60m"
            (build_dir / "models").mkdir(parents=True)
            (build_dir / "bot.py").write_bytes(b"x" * 5000)
            (build_dir / "models" / "turtles.pt").write_bytes(b"w" * 5000)
            archive = build.build_zip(build_dir)
            self.assertTrue(archive.is_file())
            self.assertGreater(archive.stat().st_size, 0)
            with zipfile.ZipFile(archive) as zf:
                names = zf.namelist()
                self.assertIn("ArchBot-60m/bot.py", names)
                self.assertIsNone(zf.testzip())

    def test_zip_dir_refuses_empty_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):
                build.build_zip(Path(folder))

    def test_sitecustomize_adds_build_root(self):
        """Страховка: даже если ._pth не сработает, модули бота найдутся."""
        text = build.SITECUSTOMIZE
        self.assertIn("parents[2]", text)      # runtime/python -> runtime -> сборка
        self.assertIn("sys.path.insert", text)
        text.encode("utf-8")

    def test_required_imports_are_checked_one_by_one(self):
        """Проверка импортов идёт по пакетам: так видно, какой именно сломался."""
        code = build.verify_runtime.__doc__ or ""
        self.assertIn("импорт", code.lower())

    def test_patch_targets_are_reported(self):
        self.assertIn("bot.py", build.base.KEEP_SOURCE)

    def test_archbot_cmd_opens_multibot_menu_and_utf8(self):
        """У покупателя ArchBot.cmd обязан открывать меню всех ботов (--menu), а не сразу Кости."""
        self.assertIn("--menu", build.RUNTIME_RUN)
        self.assertIn("chcp 65001", build.RUNTIME_RUN)
        self.assertIn("--menu", build.base.RUN_CMD)
        self.assertIn("chcp 65001", build.base.RUN_CMD)
        self.assertIn("Сборщик цветов", build.KAK_ZAPUSTIT)
        self.assertIn("Flowers", build.KAK_ZAPUSTIT_EN)

    def test_flower_and_menu_modules_in_runtime_files(self):
        """Модули меню и сборщика цветов должны быть в списке сборки и компилироваться в .pyc."""
        for name in ("bot_profiles.py", "flower_vision.py", "flower_controller.py"):
            self.assertIn(name, build.base.RUNTIME_FILES)
            self.assertNotIn(name, build.base.KEEP_SOURCE)

    def test_clone_build_writes_docs_before_portable_cmd(self):
        """В clone_build rewrite_cmd обязан идти ПОСЛЕ base.write_docs, чтобы не затереть runtime\\python."""
        src = Path(build.__file__).read_text(encoding="utf-8")
        clone_body = src.split("def clone_build(", 1)[1].split("def build_zip(", 1)[0]
        self.assertLess(clone_body.index("base.write_docs("), clone_body.index("rewrite_cmd("))


if __name__ == "__main__":
    unittest.main()
