"""
User-facing actions for scheduled tasks / reminders.

These wrap the lower-level actions.tasks functions to return the
(display, spoken) tuple the dispatcher expects, and they handle
intent-specific phrasing.

Handlers:

- schedule_task: "remind me at 5pm tomorrow to call mom" -> schedules
  a reminder with a due_at.
- list_reminders: "what are my reminders" -> lists pending reminders.
- cancel_reminder: "cancel reminder 3" -> deletes reminder #3.
- greeting_brief: "good morning" -> speaks a greeting + day brief.
- set_preference: "I prefer chrome" -> stores the preference.
- recap_session: "what did we do last time" -> reads recent history.
"""

from __future__ import annotations

from datetime import datetime

from actions import tasks as task_store
from intents import entity_extractor
from memory import sessions, preferences


# ---------------------------------------------------------------------------
# Reminders
# ---------------------------------------------------------------------------


def schedule_task(description_and_time: str) -> tuple[str, str]:
    """Parse the user's utterance for a description and a time, then
    create a reminder.

    The full utterance may be something like:
        "remind me at 5pm tomorrow to call mom"
        "on 17th july buy groceries"
        "in 3 days I need to file taxes"
        "next Friday I have to go to the doctor"

    We try ``parse_due_date`` first (which uses ``dateparser.search``
    and handles weekday names + "next/this/coming" modifiers that the
    regex-only ``extract_datetime`` misses). If that fails, we fall
    back to ``extract_datetime`` for the simpler regex cases. When no
    date is found at all, we fall back to a plain ``add_task``.
    """
    text = description_and_time.strip()
    if not text:
        return ("What would you like me to remind you about?",
                "What should I remind you about?")

    # Primary path: parse_due_date (dateparser-based, handles
    # "next Friday", "Monday", "tomorrow morning", etc.). It also
    # returns a cleaned description with the date phrase stripped.
    due_at, cleaned_description = entity_extractor.parse_due_date(text)

    if due_at:
        # parse_due_date already stripped the date phrase from the
        # description. Use it directly. Fall back to the original
        # text if stripping left nothing (safety net).
        description = cleaned_description or text
        return task_store.schedule_at(description, due_at)

    # Fallback: extract_datetime (regex-only, catches "today",
    # "tomorrow", "in N days", clock times, "on 17th july").
    due_at = entity_extractor.extract_datetime(text)
    if due_at:
        description = _strip_time_phrase(text)
        if not description:
            description = text  # safe fallback
        return task_store.schedule_at(description, due_at)

    # No date found — fall back to plain add_task.
    cleaned = _strip_reminder_fillers(text)
    return task_store.add_task(cleaned)


def _strip_reminder_fillers(text: str) -> str:
    """Remove leading 'remind me to' / 'remind me' / 'set a reminder to'."""
    import re
    cleaned = text.strip()
    for pattern in (r"^remind\s+me\s+(?:to\s+)?",
                    r"^set\s+(?:a\s+)?reminder\s+(?:to\s+)?",
                    r"^schedule\s+(?:a\s+)?(?:reminder\s+)?(?:to\s+)?",
                    r"^please\s+"):
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _strip_time_phrase(text: str) -> str:
    """Remove date/time substrings from text to leave a clean description."""
    import re
    cleaned = text
    # Remove explicit clock times.
    cleaned = re.sub(r"\b\d{1,2}:\d{2}\b", "", cleaned)
    cleaned = re.sub(r"\b\d{1,2}(?::\d{2})?\s*[ap]\.?m\.?\b",
                     "", cleaned, flags=re.IGNORECASE)
    # Remove "at N" prefix.
    cleaned = re.sub(r"\bat\s+\d{1,2}\b", "", cleaned, flags=re.IGNORECASE)
    # Remove day words.
    for word in ("today", "tonight", "tomorrow", "day after tomorrow"):
        cleaned = re.sub(rf"\b{word}\b", "", cleaned, flags=re.IGNORECASE)
    # Remove "in N days/weeks/months".
    cleaned = re.sub(r"\bin\s+(\d+|a|an)\s+(day|days|week|weeks|month|months)\b",
                     "", cleaned, flags=re.IGNORECASE)
    # Remove "N days/weeks/months from now".
    cleaned = re.sub(
        r"\b(\d+|a|an)\s+(day|days|week|weeks|month|months)\s+from\s+now\b",
        "", cleaned, flags=re.IGNORECASE)
    # Remove "on <date>" / "<month> <day>".
    cleaned = re.sub(r"\bon\s+\d{1,2}(?:st|nd|rd|th)?\s+[a-z]+\b",
                     "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b[a-z]+\s+\d{1,2}(?:st|nd|rd|th)?\b",
                     "", cleaned, flags=re.IGNORECASE)
    # Remove time-of-day hints.
    for hint in ("morning", "afternoon", "evening", "night", "noon",
                 "midnight"):
        cleaned = re.sub(rf"\b{hint}\b", "", cleaned,
                         flags=re.IGNORECASE)
    # Strip filler prefix.
    cleaned = _strip_reminder_fillers(cleaned)
    # Collapse whitespace.
    cleaned = " ".join(cleaned.split())
    return cleaned.strip()


def list_reminders(_: str = "") -> tuple[str, str]:
    pending = task_store.list_pending_reminders()
    if not pending:
        return ("You have no reminders scheduled.",
                "You have no reminders scheduled.")

    lines = []
    for t in pending:
        try:
            dt = datetime.fromisoformat(t["due_at"])
            when = dt.strftime("%a %d %b %H:%M")
        except (ValueError, TypeError):
            when = t["due_at"]
        lines.append(f"#{t['id']} [{when}] {t['description']}")

    display = "Your reminders:\n" + "\n".join(lines)
    count = len(pending)
    spoken = (f"You have {count} reminder{'s' if count != 1 else ''}, "
              f"check the screen")
    return (display, spoken)


def cancel_reminder(task_id_text: str) -> tuple[str, str]:
    """Parse a numeric or descriptive task id and delete the reminder."""
    import re
    text = task_id_text.strip()
    m = re.search(r"\d+", text)
    if not m:
        return ("Please tell me which reminder number to cancel.",
                "Which reminder number?")
    task_id = int(m.group(0))
    return task_store.cancel_reminder(task_id)


# ---------------------------------------------------------------------------
# Session-level intents
# ---------------------------------------------------------------------------


def greeting_brief(_: str = "") -> tuple[str, str]:
    """Speak a greeting + today's reminders. Used by both the
    auto-startup hook and the on-demand 'good morning' command."""
    from core.startup_brief import build_brief  # avoid circular import

    display, spoken = build_brief(now=datetime.now())
    return (display, spoken)


def set_preference(text: str) -> tuple[str, str]:
    matched, message = preferences.set_from_command(text)
    if matched:
        return (message, message)
    return ("I didn't catch a preference in that.", "Couldn't parse that")


def recap_session(_: str = "") -> tuple[str, str]:
    """Briefly summarize the most recent exchanges."""
    history = sessions.load_recent(n=5)
    if not history:
        return ("There's nothing in recent memory to recap.",
                "Nothing recent to recap")
    lines = [f"You: {h['user']}  /  Me: {h['assistant']}" for h in history]
    display = "Recent exchanges:\n" + "\n".join(lines)
    spoken = f"You had {len(history)} recent exchanges; check the screen."
    return (display, spoken)


__all__ = [
    "schedule_task",
    "list_reminders",
    "cancel_reminder",
    "greeting_brief",
    "set_preference",
    "recap_session",
]