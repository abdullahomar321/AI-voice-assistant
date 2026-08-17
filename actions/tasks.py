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
    """Add a plain task (no due date). Returns (display, spoken).

    If the description contains a recognizable date phrase (e.g.
    "go to the doctor on Friday"), we route to ``schedule_at`` so the
    date becomes a proper ``due_at`` rather than getting baked into the
    description. This is the key fix that lets two same-description
    tasks with different dates coexist as distinct entries — one as a
    plain task, one as a reminder.

    Returns (display_text, spoken_summary).
    """
    if not description:
        return ("You didn't tell me what the task is.", "You didn't tell me what the task is.")

    # If a date is present, route to schedule_at so the date becomes
    # due_at and the description is stripped of the date phrase. This
    # also makes the dedup inherently date-aware: a plain "go to the
    # doctor" task and a "go to the doctor" reminder are distinct
    # because their due_at differs.
    try:
        from intents.entity_extractor import parse_due_date
        due_at, cleaned_description = parse_due_date(description)
    except Exception:
        due_at, cleaned_description = None, description

    if due_at:
        # Fall back to the original description if stripping the date
        # left an empty string (defensive — parse_due_date already
        # handles this, but be safe).
        if not cleaned_description.strip():
            cleaned_description = description
        return schedule_at(cleaned_description, due_at)

    # No date — plain task. Dedup on (description, due_at) tuple.
    description = cleaned_description.strip()
    if not description:
        return ("You didn't tell me what the task is.",
                "You didn't tell me what the task is.")

    tasks = [_normalize(t) for t in _load_tasks()]

    # Check if task already exists. Two tasks with the same description
    # AND the same due_at (None, for plain tasks) are duplicates. Two
    # tasks with the same description but different due_at are NOT
    # duplicates.
    pending_tasks = [t for t in tasks if not t["done"]]

    duplicate_match = next(
        (t for t in pending_tasks
         if t.get("due_at") is None
         and (description.lower() in t["description"].lower()
              or t["description"].lower() in description.lower())),
        None,
    )

    if not duplicate_match:
        # Fuzzy match against plain tasks only (due_at is None).
        plain_descriptions = [t["description"] for t in pending_tasks
                              if t.get("due_at") is None]
        close_matches = get_close_matches(description, plain_descriptions,
                                          n=1, cutoff=0.6)
        if close_matches:
            matched_desc = close_matches[0]
            duplicate_match = next(
                (t for t in pending_tasks
                 if t["description"] == matched_desc
                 and t.get("due_at") is None),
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
    """Returns (display_text, spoken_summary).

    Each row is formatted as ``#<id>  <date>  <description>`` so the
    user can see at a glance which task is due when. The date column
    shows the formatted ``due_at`` for reminders and ``(no date)`` for
    plain tasks. The column is left-padded so the description column
    lines up regardless of width.
    """
    tasks = [_normalize(t) for t in _load_tasks()]
    pending = [t for t in tasks if not t["done"]]

    if not pending:
        return ("You have no pending tasks. Nice.",
                "You have no pending tasks.")

    # Reuse the same date formatter the startup brief uses so the
    # two screens stay visually consistent.
    from core.startup_brief import _format_due

    # Compute width for the date column. We want every row's date
    # string to be the same width so the descriptions align.
    date_strs = [_format_due(t.get("due_at")) for t in pending]
    width = max(len(s) for s in date_strs)

    lines = []
    for t, ds in zip(pending, date_strs):
        ds_padded = ds.ljust(width)
        lines.append(f"#{t['id']:<3}  {ds_padded}  {t['description']}")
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


def update_task(entity: str) -> tuple[str, str]:
    """Overwrite an existing task's description and optionally its due_at.

    The ``entity`` payload arrives after the trigger word has been
    stripped by the entity extractor. Typical forms:

        "5 to buy milk"          -> task_id=5, new_description="buy milk"
        "5: submit the report"   -> task_id=5, new_description="submit the report"
        "5 call mom tomorrow"    -> task_id=5, new_description="call mom",
                                    due_at parsed from "tomorrow"

    If the new description contains a date, the task becomes a
    reminder (due_at set). If it doesn't, the task stays plain
    (due_at cleared). The dedup rule is the same as ``add_task``:
    two tasks with the same (description, due_at) pair are
    duplicates. If the new state would collide with another task,
    we reject the update.
    """
    import re
    text = entity.strip()
    if not text:
        return ("Which task do you want to change, and to what?",
                "Which task?")

    # Extract the leading integer as the task id. Handles "5 to ...",
    # "5: ...", "5 buy milk", "task 5 ..." (the "task" prefix would
    # have been stripped by the entity extractor, but defend just in
    # case).
    m = re.match(r"\s*(?:task\s+)?(\d+)\s*[:.]?\s*(.*)", text, re.DOTALL)
    if not m:
        return ("Tell me the task number to change, e.g. 'change task 5 to X'.",
                "Need a task number")
    task_id = int(m.group(1))
    raw_new_description = m.group(2).strip()

    # Strip leading "to" / "with" — the user's natural phrasing often
    # includes these connectors ("change task 5 to buy milk").
    raw_new_description = re.sub(
        r"^(?:to|with|into|as)\s+", "", raw_new_description,
        flags=re.IGNORECASE,
    ).strip()

    if not raw_new_description:
        return ("Tell me what to change task #%d to." % task_id,
                "What should I change it to?")

    # Try to parse a date out of the new description. If found, the
    # task becomes a reminder; if not, it stays plain.
    try:
        from intents.entity_extractor import parse_due_date
        new_due_at, cleaned_description = parse_due_date(raw_new_description)
    except Exception:
        new_due_at, cleaned_description = None, raw_new_description

    new_description = cleaned_description.strip() or raw_new_description

    tasks = [_normalize(t) for t in _load_tasks()]
    target = next((t for t in tasks if t["id"] == task_id), None)
    if target is None:
        return (f"I don't have a task with id #{task_id}.",
                f"No task with id {task_id}")

    # Reject duplicate collision: would the new (description, due_at)
    # pair match another task?
    collision = next(
        (t for t in tasks
         if t["id"] != task_id
         and t.get("due_at") == new_due_at
         and t["description"].lower() == new_description.lower()),
        None,
    )
    if collision:
        return (f"That would duplicate task #{collision['id']} "
                f"'{collision['description']}'.",
                "That would duplicate another task")

    # Apply the update.
    target["description"] = new_description
    target["due_at"] = new_due_at
    # Reset notified so the user gets a fresh reminder if they pushed
    # the due date into the future.
    target["notified"] = False
    _save_tasks(tasks)

    if new_due_at:
        display = (f"Updated #{task_id} to '{new_description}' "
                   f"(due {new_due_at})")
        spoken = f"Updated task {task_id} to {new_description}"
    else:
        display = f"Updated #{task_id} to '{new_description}'"
        spoken = f"Updated task {task_id} to {new_description}"
    return (display, spoken)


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
    "update_task",
]