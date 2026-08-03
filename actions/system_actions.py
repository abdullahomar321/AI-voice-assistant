import subprocess
import difflib
import threading
import shutil
import os

from config import OS_NAME, APP_MAP
from actions import app_discovery


def _normalize(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _fuzzy_lookup(app_name: str, candidates: dict) -> str | None:
    if app_name in candidates:
        return candidates[app_name]

    normalized_target = _normalize(app_name)
    normalized_map = {_normalize(k): v for k, v in candidates.items()}
    if normalized_target in normalized_map:
        return normalized_map[normalized_target]

    close = difflib.get_close_matches(normalized_target, normalized_map.keys(), n=1, cutoff=0.7)
    if close:
        return normalized_map[close[0]]

    return None


def open_app(app_name: str) -> tuple[str, str]:
    """
    Returns (display_text, spoken_summary).
    """
    app_name = app_name.lower().strip()

    mapped = _fuzzy_lookup(app_name, APP_MAP.get(OS_NAME, {}))

    if not mapped:
        discovered = app_discovery.load_cached_app_map()
        mapped = _fuzzy_lookup(app_name, discovered)

    if not mapped:
        mapped = app_name  # last resort: let the OS try to resolve it

    # Validate that the app exists on disk or on PATH before scheduling
    if not os.path.exists(mapped) and not shutil.which(mapped) and not mapped.startswith("shell:"):
        return (f"I couldn't find an app called '{app_name}'. Check config.APP_MAP.", f"Can't find app {app_name}")

    def launch():
        try:
            if OS_NAME == "Windows":
                os.startfile(mapped)
            elif OS_NAME == "Darwin":  # macOS
                subprocess.Popen(["open", "-a", mapped])
            else:  # Linux and other POSIX
                subprocess.Popen([mapped])
        except Exception:
            pass

    # Launch asynchronously after a 1.2-second delay to let TTS say "Opening <app>" smoothly
    threading.Timer(1.2, launch).start()

    return (f"Opening {app_name}.", f"Opening {app_name}")

PROTECTED_PROCESSES = {
    "explorer.exe", "winlogon.exe", "csrss.exe", "services.exe",
    "svchost.exe", "lsass.exe", "smss.exe", "dwm.exe", "wininit.exe",
    "winsta.exe", "regsvr32.exe", "rundll32.exe", "taskhostw.exe",
    "fontdrvhost.exe", "sihost.exe", "ctfmon.exe", "conhost.exe",
    "system", "system idle process", "registry", "memory compression",
    "security health service", "msmpeng.exe", "nissrv.exe",
}


def _get_process_windows(pid: int) -> list:
    try:
        import win32gui
        import win32process

        windows = []

        def enum_callback(hwnd, _extra):
            if win32gui.IsWindowVisible(hwnd):
                try:
                    _, found_pid = win32process.GetWindowThreadProcessId(hwnd)
                    if found_pid == pid:
                        windows.append(hwnd)
                except Exception:
                    pass
            return True

        win32gui.EnumWindows(enum_callback, None)
        return windows
    except Exception:
        return []


def close_app(app_name: str) -> tuple[str, str]:

    import psutil
    import win32gui
    import win32con

    app_name_normalized = _normalize(app_name)
    running_processes: dict[str, list[psutil.Process]] = {}
    for proc in psutil.process_iter(['name']):
        try:
            proc_name = proc.info['name']
            if proc_name:
                normalized = _normalize(proc_name.replace('.exe', ''))
                if normalized not in running_processes:
                    running_processes[normalized] = []
                running_processes[normalized].append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    matched_procs: list[psutil.Process] = []

    # Direct match first
    if app_name_normalized in running_processes:
        matched_procs = running_processes[app_name_normalized]
    else:
        # Fuzzy match using difflib
        close = difflib.get_close_matches(
            app_name_normalized, running_processes.keys(), n=1, cutoff=0.6
        )
        if close:
            matched_procs = running_processes[close[0]]
            app_name = close[0]  # Use matched name for messages

    if not matched_procs:
        return (
            f"I couldn't find '{app_name}' running. Make sure it's actually open.",
            f"Can't find {app_name} running"
        )

    # Safety check: refuse to close critical system processes.
    for proc in matched_procs:
        try:
            proc_name = proc.name().lower()
            proc_name_no_ext = proc_name.replace('.exe', '')
            if proc_name in PROTECTED_PROCESSES or proc_name_no_ext in PROTECTED_PROCESSES:
                return (
                    f"I can't close {proc.name()} — it's a critical Windows system process.",
                    f"Cannot close system process {proc.name()}"
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    # Try graceful close via WM_CLOSE first (mimics clicking the X button).
    closed_via_wmclose = 0
    for proc in matched_procs:
        try:
            pid = proc.pid
            windows = _get_process_windows(pid)
            if windows:
                # Send WM_CLOSE to each window — lets app show "save changes?" dialog
                for hwnd in windows:
                    try:
                        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
                    except Exception:
                        pass
                closed_via_wmclose += 1
            else:
                # No visible windows — try terminate() as fallback
                proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    # Wait up to 3 seconds for WM_CLOSE to take effect.
    # If process still alive, escalate to terminate()/kill().
    import time
    time.sleep(0.5)  # Brief wait for WM_CLOSE to be processed

    gone, alive = psutil.wait_procs(matched_procs, timeout=2.5)
    for proc in alive:
        try:
            proc.terminate()  # Graceful
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    # Final wait after terminate()
    gone2, still_alive = psutil.wait_procs(alive, timeout=1.0)
    for proc in still_alive:
        try:
            proc.kill()  # Force kill as last resort
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    # Count final results.
    final_count = len(gone) + len(gone2) + len(still_alive)
    if final_count == 1:
        return (f"Closed {app_name}.", f"Closed {app_name}")
    else:
        return (f"Closed {final_count} instances of {app_name}.", f"Closed {final_count} instances of {app_name}")
