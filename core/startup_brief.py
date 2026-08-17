
from __future__ import annotations

from datetime import datetime, timedelta

from actions import tasks as task_store
from config import REMINDERS_LOOKAHEAD_DAYS


# Time-of-day buckets, in local clock time. The boundary hours follow
# common English usage; "good night" replaces the old "good evening"
# fallback for late hours.
#   05:00-11:59 -> morning
#   12:00-16:59 -> afternoon
#   17:00-21:59 -> evening
#   22:00-04:59 -> good night
def time_of_day_greeting(now: datetime) -> str:
    h = now.hour
    if 5 <= h < 12:
        return "Good morning"
    if 12 <= h < 17:
        return "Good afternoon"
    if 17 <= h < 22:
        return "Good evening"
    return "Good night"


def _human_join(items: list[str]) -> str:
    """Join a list of items the way a human would read them aloud."""
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _parse_dt(iso: str | None) -> datetime | None:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso)
    except (ValueError, TypeError):
        return None


def _format_due(iso: str | None) -> str:
    dt = _parse_dt(iso)
    if not dt:
        return "no time"
    return dt.strftime("%a %d %b %H:%M")


def _partition(upcoming: list[dict], now: datetime) -> tuple[list[dict], list[dict], list[dict]]:
    """Split upcoming tasks into (overdue, due_today, future).

    - overdue: due_at < now (not yet done)
    - due_today: now <= due_at <= end of today
    - future: due_at > end of today (within the lookahead window)

    Each list is sorted by due_at ascending.
    """
    today_end = now.replace(hour=23, minute=59, second=59, microsecond=0)

    overdue: list[tuple[datetime, dict]] = []
    today: list[tuple[datetime, dict]] = []
    future: list[tuple[datetime, dict]] = []

    for t in upcoming:
        dt = _parse_dt(t.get("due_at"))
        if dt is None:
            continue
        if dt < now:
            overdue.append((dt, t))
        elif dt <= today_end:
            today.append((dt, t))
        else:
            future.append((dt, t))

    overdue.sort(key=lambda x: x[0])
    today.sort(key=lambda x: x[0])
    future.sort(key=lambda x: x[0])
    return ([t for _, t in overdue],
            [t for _, t in today],
            [t for _, t in future])


def _all_tasks_count() -> int:
    """Total number of tasks (done + pending, with or without due_at).

    Used to distinguish 'no tasks at all' from 'tasks exist but none
    are due today'.
    """
    return len(task_store._load_tasks())


def build_brief(now: datetime | None = None,
                lookahead_days: int = REMINDERS_LOOKAHEAD_DAYS
                ) -> tuple[str, str]:
    """Return (display_text, spoken_text) for the startup brief.

    Examples (matching the spec):
      - 2 due today + 1 overdue:
        spoken = "Good morning. You have 2 tasks due today: buy milk
                 and call the dentist. One task, submit the report, is
                 overdue."
      - nothing due today:
        spoken = "Good morning. No tasks due today — you're all clear."
      - empty task list:
        spoken = "Good morning."
    """
    now = now or datetime.now()
    greet = time_of_day_greeting(now)

    # Partition the world three ways: overdue, due today, future.
    # We look at the lookahead window for the upcoming/future set,
    # but overdue is anything in the past (not capped by lookahead).
    today_window = task_store.list_due_for_brief(lookahead_days, now=now)
    overdue_list, today_list, future_list = _partition(today_window, now)

    # If nothing is overdue, due today, OR future, but the task list
    # still has entries (e.g. plain tasks without due_at), we still
    # treat that as "no tasks due today — you're all clear". The
    # truly-empty-list case is "no tasks at all" -> just the greeting.
    total_tasks = _all_tasks_count()
    nothing_due_today = not overdue_list and not today_list

    # Spoken sentence construction.
    if total_tasks == 0:
        spoken = f"{greet}."
    elif nothing_due_today:
        spoken = f"{greet}. No tasks due today — you're all clear."
    else:
        # One or more of overdue / due_today is non-empty. (future
        # tasks alone don't trigger this branch — they were already
        # covered by the "all clear" message above.)
        clauses: list[str] = []
        if today_list:
            descs = [t["description"] for t in today_list]
            n = len(today_list)
            if n == 1:
                clauses.append(f"You have one task due today: {descs[0]}")
            else:
                clauses.append(
                    f"You have {n} tasks due today: {_human_join(descs)}")

        # Trailing overdue clause (use the user-spec phrasing).
        if overdue_list:
            descs = [t["description"] for t in overdue_list]
            n = len(overdue_list)
            if n == 1:
                clauses.append(
                    f"One task, {descs[0]}, is overdue")
            else:
                clauses.append(
                    f"{n} tasks, {_human_join(descs)}, are overdue")

        # Join clauses naturally.
        if not clauses:
            body = "No tasks due today — you're all clear"
        elif len(clauses) == 1:
            body = clauses[0]
        else:
            body = ". ".join(clauses[:-1]) + ". " + clauses[-1]

        spoken = f"{greet}. {body}."

    # Display text: on-screen, multi-line, includes the date.
    lines = [f"{now.strftime('%A %d %B %Y')}"]
    if overdue_list:
        for t in overdue_list:
            lines.append(f"OVERDUE: {t['description']}  "
                         f"({_format_due(t.get('due_at'))})")
    if today_list:
        for t in today_list:
            lines.append(f"TODAY:    {t['description']}  "
                         f"({_format_due(t.get('due_at'))})")
    if future_list:
        for t in future_list:
            lines.append(f"UPCOMING: {t['description']}  "
                         f"({_format_due(t.get('due_at'))})")
    if len(lines) == 1:
        lines.append("(no tasks)")

    display = f"{greet}.\n" + "\n".join(lines)
    return (display, spoken)


__all__ = ["build_brief", "time_of_day_greeting"]
