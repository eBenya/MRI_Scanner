import os
import platform
import shutil
import subprocess
import sys

REQUIRED_PACKAGES = ["pydicom", "numpy", "pillow"]


def ask_action(step_title: str, apply_hint: str, clean_hint: str) -> str:
    print("\n----------------------------------------------------------")
    print(f"{step_title}")
    print(f"  [y] Применить ({apply_hint})")
    print("  [n] Пропустить")
    print(f"  [c] Очистить за собой ({clean_hint})")
    while True:
        choice = input("Выберите действие [y / n / c] (по умолчанию n): ").strip().lower()
        if choice in ("", "n", "no", "н", "нет"):
            return "skip"
        if choice in ("y", "yes", "д", "да"):
            return "apply"
        if choice in ("c", "clean", "clear", "del", "о", "очистить"):
            return "clean"
        print("  Пожалуйста, введите y, n или c.")


def find_icon(base_dir: str, preferred_names: tuple[str, ...]) -> str | None:
    for name in preferred_names:
        candidate = os.path.join(base_dir, name)
        if os.path.exists(candidate):
            return candidate
    return None


# --- 1) УСТАНОВКА / ОЧИСТКА ОКРУЖЕНИЯ ---
def step_dependencies(python_exe: str):
    action = ask_action(
        "1) Окружение Python (pydicom, numpy, pillow)",
        "проверить и доустановить недостающие пакеты",
        "удалить пакеты из текущего окружения",
    )
    if action == "skip":
        print("  -> Пропущено.")
        return

    if action == "clean":
        confirm = input(f"  Точно удалить {', '.join(REQUIRED_PACKAGES)} из {python_exe}? [y/N]: ").strip().lower()
        if confirm in ("y", "yes", "д", "да"):
            subprocess.run([python_exe, "-m", "pip", "uninstall", "-y", *REQUIRED_PACKAGES], check=False)
            print("  -> Пакеты удалены.")
        else:
            print("  -> Отменено.")
        return

    missing = []
    for pkg in REQUIRED_PACKAGES:
        import_name = "PIL" if pkg == "pillow" else pkg
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg)

    if not missing:
        print("  -> Все библиотеки уже установлены.")
    else:
        print(f"  -> Устанавливаю: {', '.join(missing)}...")
        subprocess.run([python_exe, "-m", "pip", "install", *missing], check=True)
        print("  -> Установка завершена.")


# --- 2) КОНТЕКСТНОЕ МЕНЮ ОС ---
def manage_windows_menu(clean: bool, base_dir: str, python_exe: str):
    import winreg

    reg_paths = [
        r"Software\Classes\Directory\shell\MedGemmaMRI",
        r"Software\Classes\Directory\Background\shell\MedGemmaMRI",
    ]
    launcher_bat = os.path.join(base_dir, "launch_mri.bat")

    if clean:
        for reg_path in reg_paths:
            full_key = rf"HKCU\{reg_path}"
            res = subprocess.run(
                ["reg", "delete", full_key, "/f"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0:
                print(f"  -> Удалена ветка: {full_key}")
        if os.path.exists(launcher_bat):
            os.remove(launcher_bat)
            print(f"  -> Удалён лаунчер: {launcher_bat}")
        print("  -> Контекстное меню Windows очищено.")
        return

    run_script = os.path.join(base_dir, "run_mri_pipeline.py")
    bat_content = (
        "@echo off\r\n"
        "setlocal DisableDelayedExpansion\r\n"
        "chcp 65001 > nul\r\n"
        'set "PYTHONUTF8=1"\r\n'
        'set "MRI_TARGET=%~1"\r\n'
        'if "%MRI_TARGET%"=="" set "MRI_TARGET=%CD%"\r\n'
        'if "%MRI_TARGET:~-1%"=="\\" set "MRI_TARGET=%MRI_TARGET:~0,-1%"\r\n'
        f'"{python_exe}" "{run_script}" "%MRI_TARGET%"\r\n'
        'set "EXIT_CODE=%ERRORLEVEL%"\r\n'
        "echo.\r\n"
        "echo Код завершения: %EXIT_CODE%\r\n"
        "pause\r\n"
        "exit /b %EXIT_CODE%\r\n"
    )
    with open(launcher_bat, "w", encoding="utf-8", newline="") as bf:
        bf.write(bat_content)

    icon_path = find_icon(base_dir, ("mri_icon.ico",)) or python_exe
    menu_title = "Анализировать МРТ (MedGemma)"
    targets = [
        (reg_paths[0], f'"{launcher_bat}" "%1"'),
        (reg_paths[1], f'"{launcher_bat}" "%V"'),
    ]
    for reg_path, cmd_str in targets:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, reg_path) as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, menu_title)
            winreg.SetValueEx(key, "Icon", 0, winreg.REG_SZ, icon_path)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, reg_path + r"\command") as cmd_key:
            winreg.SetValueEx(cmd_key, "", 0, winreg.REG_SZ, cmd_str)

    print(f"  -> Пункт добавлен в контекстное меню Windows (Icon: {icon_path}).")


def manage_linux_menu(clean: bool, base_dir: str, python_exe: str):
    launcher_sh = os.path.join(base_dir, "launch_mri.sh")
    script_name = "Анализировать МРТ (MedGemma)"
    script_paths = [
        os.path.expanduser(f"~/.local/share/nautilus/scripts/{script_name}"),
        os.path.expanduser(f"~/.local/share/nemo/scripts/{script_name}"),
        os.path.expanduser(f"~/.local/share/caja/scripts/{script_name}"),
    ]
    desktop_entry = os.path.expanduser("~/.local/share/applications/medgemma-mri.desktop")

    if clean:
        for p in script_paths:
            if os.path.exists(p):
                os.remove(p)
                print(f"  -> Удалён скрипт файлового менеджера: {p}")
        if os.path.exists(desktop_entry):
            os.remove(desktop_entry)
            print(f"  -> Удалён .desktop-файл: {desktop_entry}")
        if os.path.exists(launcher_sh):
            os.remove(launcher_sh)
            print(f"  -> Удалён лаунчер: {launcher_sh}")
        print("  -> Контекстное меню Linux очищено.")
        return

    launcher_content = (
        "#!/usr/bin/env bash\n"
        "set -u\n"
        'SELF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
        'TARGET="${1:-$PWD}"\n'
        'export PYTHONUTF8=1\n'
        'export MRI_TARGET="$TARGET"\n'
        f'"{python_exe}" "$SELF_DIR/run_mri_pipeline.py" "$TARGET"\n'
        'EXIT_CODE=$?\n'
        'echo ""\n'
        'echo "Код завершения: $EXIT_CODE"\n'
        'read -rp "Нажмите Enter для закрытия..."\n'
        'exit "$EXIT_CODE"\n'
    )
    with open(launcher_sh, "w", encoding="utf-8", newline="\n") as sf:
        sf.write(launcher_content)
    os.chmod(launcher_sh, 0o755)

    nautilus_link = script_paths[0]
    os.makedirs(os.path.dirname(nautilus_link), exist_ok=True)
    nautilus_script = (
        "#!/usr/bin/env bash\n"
        "set -u\n"
        'TARGET="${NAUTILUS_SCRIPT_SELECTED_FILE_PATHS\%\%$\'\\n\'*}"\n'
        '[ -z "$TARGET" ] && TARGET="$PWD"\n'
        f'if command -v x-terminal-emulator >/dev/null 2>&1; then\n'
        f'  exec x-terminal-emulator -e "{launcher_sh}" "$TARGET"\n'
        f'elif command -v gnome-terminal >/dev/null 2>&1; then\n'
        f'  exec gnome-terminal -- "{launcher_sh}" "$TARGET"\n'
        f'elif command -v konsole >/dev/null 2>&1; then\n'
        f'  exec konsole -e "{launcher_sh}" "$TARGET"\n'
        f'else\n'
        f'  exec "{launcher_sh}" "$TARGET"\n'
        f'fi\n'
    )
    with open(nautilus_link, "w", encoding="utf-8", newline="\n") as nf:
        nf.write(nautilus_script)
    os.chmod(nautilus_link, 0o755)

    icon_src = find_icon(base_dir, ("mri_icon.png", "mri_icon.ico", "mri_icon.icns"))
    os.makedirs(os.path.dirname(desktop_entry), exist_ok=True)
    desktop_lines = [
        "[Desktop Entry]",
        "Type=Application",
        f"Name={script_name}",
        f'Exec="{launcher_sh}" %f',
        "Terminal=true",
        "Categories=Utility;MedicalSoftware;",
    ]
    if icon_src:
        desktop_lines.append(f"Icon={icon_src}")
    with open(desktop_entry, "w", encoding="utf-8", newline="\n") as df:
        df.write("\n".join(desktop_lines) + "\n")

    print(f"  -> Пункт добавлен в Nautilus: {nautilus_link}")
    if icon_src:
        print(f"  -> Иконка привязана в {desktop_entry} (Nautilus scripts свои иконки не рисуют).")


def manage_macos_menu(clean: bool, base_dir: str, python_exe: str):
    workflow_dir = os.path.expanduser("~/Library/Services/Analyze MRI (MedGemma).workflow")
    launcher_cmd = os.path.join(base_dir, "launch_mri.command")

    if clean:
        if os.path.exists(workflow_dir):
            shutil.rmtree(workflow_dir)
            print(f"  -> Удалена служба Finder: {workflow_dir}")
        if os.path.exists(launcher_cmd):
            os.remove(launcher_cmd)
            print(f"  -> Удалён лаунчер: {launcher_cmd}")
        subprocess.run(
            ["/System/Library/CoreServices/pbs", "-flush"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("  -> Быстрое действие macOS очищено.")
        return

    launcher_content = (
        "#!/bin/bash\n"
        "set -u\n"
        'SELF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
        'TARGET="${1:-$PWD}"\n'
        'export PYTHONUTF8=1\n'
        'export MRI_TARGET="$TARGET"\n'
        f'"{python_exe}" "$SELF_DIR/run_mri_pipeline.py" "$TARGET"\n'
    )
    with open(launcher_cmd, "w", encoding="utf-8", newline="\n") as cf:
        cf.write(launcher_content)
    os.chmod(launcher_cmd, 0o755)

    contents_dir = os.path.join(workflow_dir, "Contents")
    resources_dir = os.path.join(contents_dir, "Resources")
    os.makedirs(resources_dir, exist_ok=True)

    icon_src = find_icon(base_dir, ("mri_icon.icns", "mri_icon.png", "mri_icon.ico"))
    icon_bundle_name = ""
    if icon_src:
        ext = os.path.splitext(icon_src)[1].lower()