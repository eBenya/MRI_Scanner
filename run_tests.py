#!/usr/bin/env python3
"""Единый скрипт запуска всех тестов проекта MRI_Scanner."""

import importlib.util
import os
import subprocess
import sys

REQUIRED_PACKAGES = [
    ("pytest", "pytest"),
    ("pydicom", "pydicom"),
    ("numpy", "numpy"),
    ("PIL", "pillow"),
]


def ensure_dependencies(auto_install: bool = False, no_install: bool = False) -> bool:
    missing = [
        pip_name
        for import_name, pip_name in REQUIRED_PACKAGES
        if importlib.util.find_spec(import_name) is None
    ]
    if not missing:
        return True

    print(f"[WARN] Отсутствуют необходимые библиотеки для запуска тестов: {', '.join(missing)}")
    if no_install:
        print(f"[ERROR] Установите их вручную: {sys.executable} -m pip install {' '.join(missing)}", file=sys.stderr)
        return False

    if not auto_install:
        if not sys.stdin or not sys.stdin.isatty():
            print(f"[ERROR] Неинтерактивный режим. Установите зависимости: {sys.executable} -m pip install {' '.join(missing)}", file=sys.stderr)
            return False
        try:
            answer = input("Установить недостающие библиотеки автоматически через pip? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if answer not in ("", "y", "yes", "д", "да"):
            return False

    cmd = [sys.executable, "-m", "pip", "install", *missing]
    print(f"[RUN] Установка зависимостей: {' '.join(cmd)}")
    return subprocess.call(cmd) == 0


def main() -> int:
    root_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(root_dir, "src")
    tests_dir = os.path.join(root_dir, "tests")

    if not os.path.isdir(tests_dir):
        print(f"[ERROR] Папка с тестами не найдена: {tests_dir}", file=sys.stderr)
        return 1

    raw_args = sys.argv[1:]
    auto_install = "--auto-install" in raw_args
    no_install = "--no-install" in raw_args
    extra_args = [arg for arg in raw_args if arg not in ("--auto-install", "--no-install")]

    if not ensure_dependencies(auto_install=auto_install, no_install=no_install):
        return 1

    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else src_dir

    cmd = [sys.executable, "-m", "pytest", tests_dir, "-v", *extra_args]
    print(f"[RUN] Запуск всех тестов через pytest: {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=root_dir, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
