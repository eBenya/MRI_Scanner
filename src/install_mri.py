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
        r"Software\Classes\Directory\shell\MRI_Scaner",
        r"Software\Classes\Directory\Background\shell\MRI_Scaner",
    ]
    stale_files = [
        os.path.join(base_dir, "launch_mri.bat"),
        os.path.join(base_dir, "install.bat"),
    ]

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
        for stale in stale_files:
            if os.path.exists(stale):
                os.remove(stale)
                print(f"  -> Удалён старый файл: {stale}")
        print("  -> Контекстное меню Windows очищено.")
        return

    run_script = os.path.join(base_dir, "run_mri_pipeline.py")
    icon_path = find_icon(base_dir, ("mri_icon.ico",)) or python_exe
    menu_title = "Анализировать МРТ (MRI_Scaner)"

    targets = [
        (reg_paths[0], "%1"),
        (reg_paths[1], "%V"),
    ]
    for reg_path, raw_arg in targets:
        cmd_str = (
            f'cmd.exe /d /s /c "chcp 65001>nul '
            f'& set "PYTHONUTF8=1" '
            f'& set "MRI_TARGET={raw_arg}" '
            f'& "{python_exe}" "{run_script}" "{raw_arg}" '
            f'& call echo. & call echo Код завершения: %ERRORLEVEL% & pause"'
        )
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, reg_path) as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, menu_title)
            winreg.SetValueEx(key, "Icon", 0, winreg.REG_SZ, icon_path)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, reg_path + r"\command") as cmd_key:
            winreg.SetValueEx(cmd_key, "", 0, winreg.REG_SZ, cmd_str)

    print(f"  -> Пункт добавлен в контекстное меню Windows (Icon: {icon_path}).")


def manage_linux_menu(clean: bool, base_dir: str, python_exe: str):
    script_name = "Анализировать МРТ (MRI_Scaner)"
    script_paths = [
        os.path.expanduser(f"~/.local/share/nautilus/scripts/{script_name}"),
        os.path.expanduser(f"~/.local/share/nemo/scripts/{script_name}"),
        os.path.expanduser(f"~/.local/share/caja/scripts/{script_name}"),
    ]
    desktop_entry = os.path.expanduser("~/.local/share/applications/mri-scaner.desktop")
    legacy_launcher = os.path.join(base_dir, "launch_mri.sh")

    if clean:
        for p in script_paths:
            if os.path.exists(p):
                os.remove(p)
                print(f"  -> Удалён скрипт файлового менеджера: {p}")
        if os.path.exists(desktop_entry):
            os.remove(desktop_entry)
            print(f"  -> Удалён .desktop-файл: {desktop_entry}")
        if os.path.exists(legacy_launcher):
            os.remove(legacy_launcher)
            print(f"  -> Удалён старый лаунчер: {legacy_launcher}")
        print("  -> Контекстное меню Linux очищено.")
        return

    run_script = os.path.join(base_dir, "run_mri_pipeline.py")
    py_cmd = (
        f'PYTHONUTF8=1 MRI_TARGET="$TARGET" "{python_exe}" "{run_script}" "$TARGET"; '
        'EC=$?; echo ""; echo "Код завершения: $EC"; read -rp "Нажмите Enter для закрытия..."; exit "$EC"'
    )

    nautilus_link = script_paths[0]
    os.makedirs(os.path.dirname(nautilus_link), exist_ok=True)
    nautilus_script = (
        "#!/usr/bin/env bash\n"
        "set -u\n"
        'TARGET="${NAUTILUS_SCRIPT_SELECTED_FILE_PATHS%%$\'\\n\'*}"\n'
        '[ -z "$TARGET" ] && TARGET="$PWD"\n'
        f'if command -v x-terminal-emulator >/dev/null 2>&1; then\n'
        f'  exec x-terminal-emulator -e bash -lc \'TARGET="$1"; {py_cmd}\' _ "$TARGET"\n'
        f'elif command -v gnome-terminal >/dev/null 2>&1; then\n'
        f'  exec gnome-terminal -- bash -lc \'TARGET="$1"; {py_cmd}\' _ "$TARGET"\n'
        f'elif command -v konsole >/dev/null 2>&1; then\n'
        f'  exec konsole -e bash -lc \'TARGET="$1"; {py_cmd}\' _ "$TARGET"\n'
        f'else\n'
        f'  exec bash -lc \'TARGET="$1"; {py_cmd}\' _ "$TARGET"\n'
        f'fi\n'
    ).replace(f'CMD=\'export TARGET={shlex_quote_placeholder()}\'\n', "")
    with open(nautilus_link, "w", encoding="utf-8", newline="\n") as nf:
        nf.write(nautilus_script)
    os.chmod(nautilus_link, 0o755)

    icon_src = find_icon(base_dir, ("mri_icon.png", "mri_icon.ico", "mri_icon.icns"))
    os.makedirs(os.path.dirname(desktop_entry), exist_ok=True)
    desktop_lines = [
        "[Desktop Entry]",
        "Type=Application",
        f"Name={script_name}",
        f'Exec=bash -lc \'TARGET="$1"; {py_cmd}\' _ %f',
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


def shlex_quote_placeholder() -> str:
    return "__UNUSED__"


def manage_macos_menu(clean: bool, base_dir: str, python_exe: str):
    workflow_dir = os.path.expanduser("~/Library/Services/Analyze MRI (MRI_Scaner).workflow")
    legacy_launcher = os.path.join(base_dir, "launch_mri.command")

    if clean:
        if os.path.exists(workflow_dir):
            shutil.rmtree(workflow_dir)
            print(f"  -> Удалена служба Finder: {workflow_dir}")
        if os.path.exists(legacy_launcher):
            os.remove(legacy_launcher)
            print(f"  -> Удалён старый лаунчер: {legacy_launcher}")
        subprocess.run(
            ["/System/Library/CoreServices/pbs", "-flush"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("  -> Быстрое действие macOS очищено.")
        return

    run_script = os.path.join(base_dir, "run_mri_pipeline.py")
    contents_dir = os.path.join(workflow_dir, "Contents")
    resources_dir = os.path.join(contents_dir, "Resources")
    os.makedirs(resources_dir, exist_ok=True)

    icon_src = find_icon(base_dir, ("mri_icon.icns", "mri_icon.png", "mri_icon.ico"))
    icon_bundle_name = ""
    if icon_src:
        ext = os.path.splitext(icon_src)[1].lower()
        icon_bundle_name = f"mri_icon{ext}"
        shutil.copy2(icon_src, os.path.join(resources_dir, icon_bundle_name))

    icon_plist_entry = (
        f"    <key>CFBundleIconFile</key>\n    <string>{icon_bundle_name}</string>\n"
        if icon_bundle_name
        else ""
    )
    info_plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
{icon_plist_entry}    <key>NSServices</key>
    <array>
        <dict>
            <key>NSMenuItem</key>
            <dict>
                <key>default</key>
                <string>Анализировать МРТ (MRI_Scaner)</string>
            </dict>
            <key>NSMessage</key>
            <string>runWorkflowAsService</string>
            <key>NSSendFileTypes</key>
            <array>
                <string>public.folder</string>
            </array>
        </dict>
    </array>
</dict>
</plist>
"""
    shell_cmd = (
        f'TARGET="${{1:-$PWD}}"; '
        f'PYTHONUTF8=1 MRI_TARGET="$TARGET" "{python_exe}" "{run_script}" "$TARGET"; '
        f'EC=$?; echo ""; echo "Код завершения: $EC"; read -rp "Нажмите Enter для закрытия..."'
    )
    escaped_shell = shell_cmd.replace("\\", "\\\\").replace('"', '\\"')
    document_wflow = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>AMApplicationBuild</key>
    <string>521.1</string>
    <key>AMApplicationVersion</key>
    <string>2.10</string>
    <key>actions</key>
    <array>
        <dict>
            <key>action</key>
            <dict>
                <key>ActionBundlePath</key>
                <string>/System/Library/Automator/Run Shell Script.action</string>
                <key>ActionName</key>
                <string>Run Shell Script</string>
                <key>ActionParameters</key>
                <dict>
                    <key>COMMAND_STRING</key>
                    <string>osascript -e 'tell application "Terminal" to do script "bash -lc \\"{escaped_shell}\\" _ \\"$1\\""' -e 'tell application "Terminal" to activate' -- "$1"</string>
                    <key>CheckedForUserDefaultShell</key>
                    <true/>
                    <key>inputMethod</key>
                    <integer>1</integer>
                    <key>shell</key>
                    <string>/bin/bash</string>
                    <key>source</key>
                    <string></string>
                </dict>
            </dict>
        </dict>
    </array>
    <key>workflowMetaData</key>
    <dict>
        <key>serviceInputTypeIdentifier</key>
        <string>com.apple.Automator.fileSystemObject.folder</string>
        <key>serviceOutputTypeIdentifier</key>
        <string>com.apple.Automator.nothing</string>
        <key>workflowTypeIdentifier</key>
        <string>com.apple.Automator.servicesMenu</string>
    </dict>
</dict>
</plist>
"""
    with open(os.path.join(contents_dir, "Info.plist"), "w", encoding="utf-8", newline="\n") as f:
        f.write(info_plist)
    with open(os.path.join(contents_dir, "document.wflow"), "w", encoding="utf-8", newline="\n") as f:
        f.write(document_wflow)

    subprocess.run(
        ["/System/Library/CoreServices/pbs", "-flush"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"  -> Быстрое действие добавлено в Finder: {workflow_dir}")


def step_context_menu(base_dir: str, python_exe: str):
    os_name = platform.system()
    action = ask_action(
        f"2) Контекстное меню ПКМ (ОС: {os_name})",
        "добавить или обновить пункт",
        "удалить пункт из ОС",
    )
    if action == "skip":
        print("  -> Пропущено.")
        return

    is_clean = action == "clean"
    try:
        if os_name == "Windows":
            manage_windows_menu(is_clean, base_dir, python_exe)
        elif os_name == "Darwin":
            manage_macos_menu(is_clean, base_dir, python_exe)
        elif os_name == "Linux":
            manage_linux_menu(is_clean, base_dir, python_exe)
        else:
            print(f"  [WARN] ОС {os_name} не поддерживается.")
    except Exception as e:
        print(f"  [ERROR] Ошибка при работе с контекстным меню: {e}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    python_exe = sys.executable
    print("==========================================================")
    print("  Настройка анализатора МРТ")
    print(f"  Папка: {base_dir}")
    print(f"  ОС: {platform.system()} | Python: {python_exe}")
    print("==========================================================")
    step_dependencies(python_exe)
    step_context_menu(base_dir, python_exe)
    print("\n==========================================================")
    print("  Готово.")
    print("==========================================================")


if __name__ == "__main__":
    main()