import json
import os

from config import OS_NAME, BASE_DIR

APP_CACHE_FILE = os.path.join(BASE_DIR, "memory", "discovered_apps.json")

START_MENU_FOLDERS = [
    r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs",
    os.path.join(
        os.environ.get("APPDATA", ""),
        "Microsoft", "Windows", "Start Menu", "Programs",
    ),
]


def _resolve_shortcut(lnk_path: str) -> str | None:
    """Use Windows' COM shell interface to resolve a .lnk to its real target."""
    try:
        import win32com.client  # provided by pywin32
        shell = win32com.client.Dispatch("WScript.Shell")
        shortcut = shell.CreateShortCut(lnk_path)
        target = shortcut.Targetpath
        return target if target else None
    except Exception:
        return None


def scan_installed_apps() -> dict:
    if OS_NAME != "Windows":
        return {}

    apps = {}

    for folder in START_MENU_FOLDERS:
        if not os.path.isdir(folder):
            continue

        for root, _dirs, files in os.walk(folder):
            for filename in files:
                if not filename.lower().endswith(".lnk"):
                    continue

                lnk_path = os.path.join(root, filename)
                target = _resolve_shortcut(lnk_path)

                if target and os.path.exists(target):
                    app_name = os.path.splitext(filename)[0].lower()
                    apps[app_name] = target

    return apps


def build_and_cache_app_map() -> dict:

    apps = scan_installed_apps()
    os.makedirs(os.path.dirname(APP_CACHE_FILE), exist_ok=True)
    with open(APP_CACHE_FILE, "w") as f:
        json.dump(apps, f, indent=2)
    return apps


def load_cached_app_map() -> dict:
    if not os.path.exists(APP_CACHE_FILE):
        print("[app_discovery] No cache found, scanning Start Menu for apps (one-time)...")
        return build_and_cache_app_map()

    with open(APP_CACHE_FILE, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    apps = build_and_cache_app_map()
    print(f"Discovered {len(apps)} apps:\n")
    for name, path in sorted(apps.items()):
        print(f"  {name} -> {path}")
