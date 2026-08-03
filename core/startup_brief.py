"""
Build a startup greeting + day brief, and the function that speaks it.

Used in two places:
- automatically on app launch (main.py)
- on demand via the greeting_brief intent
"""

from __future__ import annotations

from datetime import datetime

from actions import tasks as task_store
from config import REMINDERS_LOOKAHEAD_DAYS


def time_of_day_greeting(now: datetime) -> str:
    """Return 'Good morning' / 'afternoon' / 'evening' for the given
    hour. Boundary hours follow common English usage:
        04:00-11:59 -> morning
        12:00-16:59 -> afternoon
        17:00-03:59 -> evening
    """
    h = now.hour
    if 4 <= h < 12:
        return "Good morning"
    if 12 <= h < 17:
        return "Good afternoon"
    return "Good evening"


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


def build_brief(now: datetime | None = None,
                lookahead_days: int = REMINDERS_LOOKAHEAD_DAYS
                ) -> tuple[str, str]:
    """Return (display_text, spoken_text) for the startup brief.

    Includes today's reminders (those with due_at <= end of today) and
    any pending reminders within the lookahead window.
    """
    now = now or datetime.now()
    greet = time_of_day_greeting(now)

    upcoming = task_store.list_due_for_brief(lookahead_days, now=now)
    if not upcoming:
        spoken = f"{greet}. You have nothing scheduled for today."
        display = (f"{greet}. You have nothing scheduled for today.\n"
                   f"({now.strftime('%A %d %B %Y')})")
        return (display, spoken)

    # Split: due today vs. upcoming.
    today_end = now.replace(hour=23, minute=59, second=59, microsecond=0)
    today_items = [t for t in upcoming
                   if _parse_dt(t.get("due_at")) and
                   _parse_dt(t["due_at"]) <= today_end]
    future_items = [t for t in upcoming if t not in today_items]

    descriptions = [t["description"] for t in today_items]
    n = len(today_items)

    if n == 0:
        spoken = (f"{greet}. Nothing scheduled for today, but you have "
                  f"{len(future_items)} upcoming reminder"
                  f"{'s' if len(future_items) != 1 else ''}.")
    elif n == 1:
        spoken = f"{greet}. You have one task today: {descriptions[0]}."
    else:
        spoken = (f"{greet}. You have {n} tasks today: "
                  f"{_human_join(descriptions)}.")

    lines = [f"{t['description']}  ({_format_due(t.get('due_at'))})"
             for t in upcoming]
    display = (f"{greet}.\n"
               f"{now.strftime('%A %d %B %Y')}\n\n"
               + "\n".join(lines))
    return (display, spoken)


def _parse_dt(iso: str | None):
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


__all__ = ["build_brief", "time_of_day_greeting"]