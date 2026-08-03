import json
import os
import shutil
from datetime import datetime
from config import TRASH_LOG_FILE
from send2trash import send2trash

def _load_log() -> list:
    if not os.path.exists(TRASH_LOG_FILE):
        return []
    with open(TRASH_LOG_FILE, "r") as f:
        return json.load(f)

def _save_log(log: list) -> None:
    with open(TRASH_LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)

def delete_file(filepath: str) -> tuple[str, str]:
    """
    Returns (display_text, spoken_summary).
    """
    filepath = os.path.abspath(os.path.expanduser(filepath))

    if not os.path.exists(filepath):
        return (f"I can't find a file at '{filepath}'.", f"I can't find that file")

    try:
        send2trash(filepath)
    except Exception as e:
        return (f"Failed to delete '{filepath}': {e}", f"Failed to delete that file")

    log = _load_log()
    log.append({
        "original_path": filepath,
        "filename": os.path.basename(filepath),
        "deleted_at": datetime.now().isoformat(),
    })
    _save_log(log)

    display = f"Moved '{os.path.basename(filepath)}' to the recycle bin. Say 'restore {os.path.basename(filepath)}' to get it back."
    return (display, f"Moved {os.path.basename(filepath)} to the recycle bin")

def restore_file(filename: str) -> tuple[str, str]:
    """
    Returns (display_text, spoken_summary).
    """
    log = _load_log()
    matches = [entry for entry in log if entry["filename"].lower() == filename.lower()]

    if not matches:
        return (f"I don't have a record of deleting a file called '{filename}'.", f"Can't find that file in the delete log")

    most_recent = matches[-1]
    display = (
        f"'{filename}' was deleted from '{most_recent['original_path']}' "
        f"at {most_recent['deleted_at']}. Open your system Recycle Bin / Trash "
        f"and restore it from there — it's not permanently gone."
    )
    spoken = f"File {filename} was deleted from {most_recent['original_path']}. Check the recycle bin to restore it"
    return (display, spoken)
def list_deleted() -> tuple[str, str]:
    """
    Returns (display_text, spoken_summary).
    """
    log = _load_log()
    if not log:
        return ("You haven't deleted anything through me yet.", "You haven't deleted anything through me yet")

    lines = []
    for entry in reversed(log[-10:]):  # last 10
        lines.append(f"- {entry['filename']} (deleted {entry['deleted_at']})")

    display = "Recently deleted:\n" + "\n".join(lines)
    return (display, display)
