"""
Task list with reminders.

A task is a JSON object with at minimum:
    {id, description, done, created_at}

Reminder support adds two optional fields:
    due_at   - ISO datetime string or None. Tasks without due_at are
               treated as plain todo items, not reminders.
    notified - bool, default False. The scheduler flips this to True
               after it fires the TTS reminder for this task, so the
               same reminder isn't announced twice.
"""

import json
import os
from datetime import datetime, timedelta
from difflib import get_close_matches

from config import TASKS_FILE, DEFAULT_REMINDER_HOUR


# ---------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------


def _load_tasks() -> list:
    if not os.path.exists(TASKS_FILE):
        return []
    with open(TASKS_FILE, "r") as f:
        return json.load(f)


def _save_tasks(tasks: list) -> None:
    with open(TASKS_FILE, "w") as f:
        json.dump(tasks, f, indent=2)


def _normalize(task: dict) -> dict:
    """Make sure loaded tasks have every expected field, with defaults."""
    task.setdefault("done", False)
    task.setdefault("created_at", datetime.now().isoformat())
    task.setdefault("due_at", None)
    task.setdefault("notified", False)
    return task


# ---------------------------------------------------------------------------
# Plain (no-due-date) task operations
# ---------------------------------------------------------------------------


def add_task(description: str) -> tuple[str, str]:
    """
    Returns (display_text, spoken_summary).
    """
    if not description:
        return ("You didn't tell me what the task is.", "You didn't tell me what the task is.")

    tasks = [_normalize(t) for t in _load_tasks()]

    # Check if task already exists using fuzzy matching.
    pending_tasks = [t for t in tasks if not t["done"]]
    pending_descriptions = [t["description"] for t in pending_tasks]

    duplicate_match = next(
        (t for t in pending_tasks
         if description.lower() in t["description"].lower()
         or t["description"].lower() in description.lower()),
        None,
    )

    if not duplicate_match:
        close_matches = get_close_matches(description, pending_descriptions,
                                          n=1, cutoff=0.6)
        if close_matches:
            matched_desc = close_matches[0]
            duplicate_match = next(
                (t for t in pending_tasks if t["description"] == matched_desc),
                None,
            )

    if duplicate_match:
        return (f"Task already exists: '{duplicate_match['description']}'",
                "Task already exists")

    new_id = (max((t["id"] for t in tasks), default=0)) + 1
    tasks.append({
        "id": new_id,
        "description": description,
        "done": False,
        "created_at": datetime.now().isoformat(),
        "due_at": None,
        "notified": False,
    })
    _save_tasks(tasks)
    display = f"Added task #{new_id}: {description}"
    return (display, f"Added task number {new_id}")


def list_tasks() -> tuple[str, str]:
    """Returns (display_text, spoken_summary)."""
    tasks = [_normalize(t) for t in _load_tasks()]
    pending = [t for t in tasks if not t["done"]]

    if not pending:
        return ("You have no pending tasks. Nice.",
                "You have no pending tasks.")

    lines = [f"#{t['id']}: {t['description']}" for t in pending]
    display = "Your pending tasks:\n" + "\n".join(lines)

    count = len(pending)
    spoken = f"You have {count} task{'s' if count != 1 else ''}, check the screen"

    return (display, spoken)


def complete_task(task_ref: str) -> tuple[str, str]:
    """Returns (display_text, spoken_summary)."""
    tasks = [_normalize(t) for t in _load_tasks()]

    match = None
    if task_ref.isdigit():
        task_id = int(task_ref)
        match = next((t for t in tasks if t["id"] == task_id), None)
    else:
        match = next(
            (t for t in tasks if task_ref.lower() in t["description"].lower()),
            None,
        )
        if not match:
            task_descriptions = [t["description"] for t in tasks]
            close_matches = get_close_matches(task_ref, task_descriptions,
                                              n=1, cutoff=0.6)
            if close_matches:
                matched_desc = close_matches[0]
                match = next((t for t in tasks
                              if t["description"] == matched_desc), None)

    if not match:
        return (f"I couldn't find a task matching '{task_ref}'.",
                f"I couldn't find that task")

    match["done"] = True
    _save_tasks(tasks)
    display = f"Marked '#{match['id']}: {match['description']}' as complete."
    return (display, f"Marked task {match['id']} as complete")


# ---------------------------------------------------------------------------
# Reminders (scheduled tasks)
# ---------------------------------------------------------------------------


def schedule_at(description: str, due_at_iso: str) -> tuple[str, str]:
    """Create a new task with a due_at. Returns (display, spoken)."""
    if not description:
        return ("You didn't tell me what the reminder is.",
                "You didn't tell me what the reminder is.")
    if not due_at_iso:
        return add_task(description)

    tasks = [_normalize(t) for t in _load_tasks()]
    new_id = (max((t["id"] for t in tasks), default=0)) + 1
    tasks.append({
        "id": new_id,
        "description": description,
        "done": False,
        "created_at": datetime.now().isoformat(),
        "due_at": due_at_iso,
        "notified": False,
    })
    _save_tasks(tasks)

    display = (f"Scheduled reminder #{new_id} '{description}' "
               f"for {due_at_iso}")
    spoken = f"Reminder set for {description}"
    return (display, spoken)


def list_pending_with_due() -> list[dict]:
    """Return all undone tasks that have a due_at set, with fields
    normalized. Used by the scheduler."""
    tasks = [_normalize(t) for t in _load_tasks()]
    return [t for t in tasks if not t["done"] and t.get("due_at")]


def mark_notified(task_id: int) -> bool:
    """Flip notified=True for a task. Returns True if a task was updated."""
    tasks = [_normalize(t) for t in _load_tasks()]
    target = next((t for t in tasks if t["id"] == task_id), None)
    if not target:
        return False
    target["notified"] = True
    _save_tasks(tasks)
    return True


def list_due_for_brief(lookahead_days: int,
                       now: datetime | None = None) -> list[dict]:
    """Tasks with due_at within ``lookahead_days`` from now, sorted by
    due time. Used by the startup day-brief."""
    now = now or datetime.now()
    horizon = now + timedelta(days=lookahead_days)
    tasks = [_normalize(t) for t in _load_tasks()]
    upcoming = []
    for t in tasks:
        if t["done"] or not t.get("due_at"):
            continue
        try:
            dt = datetime.fromisoformat(t["due_at"])
        except ValueError:
            continue
        if dt <= horizon:
            upcoming.append((dt, t))
    upcoming.sort(key=lambda x: x[0])
    return [t for _, t in upcoming]


def list_pending_reminders() -> list[dict]:
    """All undone tasks with a due_at, sorted by due time."""
    return sorted(list_pending_with_due(),
                  key=lambda t: t.get("due_at") or "")


def cancel_reminder(task_id: int) -> tuple[str, str]:
    """Delete a reminder by id. Returns (display, spoken)."""
    tasks = [_normalize(t) for t in _load_tasks()]
    target = next((t for t in tasks
                   if t["id"] == task_id and t.get("due_at")), None)
    if not target:
        return (f"I don't have a reminder with id #{task_id}.",
                f"No reminder with id {task_id}")
    tasks = [t for t in tasks if t["id"] != task_id]
    _save_tasks(tasks)
    return (f"Cancelled reminder #{task_id}: {target['description']}",
            f"Cancelled reminder {task_id}")


__all__ = [
    "add_task",
    "list_tasks",
    "complete_task",
    "schedule_at",
    "list_pending_with_due",
    "mark_notified",
    "list_due_for_brief",
    "list_pending_reminders",
    "cancel_reminder",
]