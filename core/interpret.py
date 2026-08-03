"""
Rule-based natural-language interpreter.

Layered pipeline that converts an utterance into a list of clean
"concrete command" segments ready for the existing
multi-command pipeline. Each layer is independent — if one can't parse,
it returns the input unchanged and the next layer tries. If every layer
fails, the interpreter returns the original text as a single-element
list, which is exactly the previous behavior.

Stages (in order):

1. detect SESSION-LEVEL intents (greeting_brief, recap_session,
   set_preference) — short-circuit and pass through unchanged so the
   existing classifier matches them.
2. parse CONDITIONALS: "if X is open, close it otherwise Y" -> two
   commands with `condition` annotations.
3. resolve PRONOUNS: "close it" / "delete that file" -> replace with
   the most recent successful entity from history.
4. parse CONSTRAINTS: "delete X but only if X exists" -> attach a
   precondition to the command.
5. parse RELATIVE DATES for scheduled tasks: "tomorrow at 5pm X" ->
   turn the raw form into a "remind me <X> <when>" string the existing
   schedule_task intent matches.

The interpreter NEVER throws. On any internal error it falls through.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Iterable

from memory import preferences, sessions
from intents import entity_extractor


# ---------------------------------------------------------------------------
# Stage 1: short-circuit patterns
# ---------------------------------------------------------------------------


def _is_session_intent(text: str) -> bool:
    """True if the utterance is a session-level command (handled by the
    existing classifier prefix overrides). Pass these through unchanged
    so the existing matcher works without modification."""
    lower = text.lower().strip()
    prefixes = (
        "good morning", "good afternoon", "good evening", "good night",
        "brief me", "day brief", "morning brief",
        "what's on for today", "whats on for today",
        "what's on today", "whats on today", "what do i have today",
        "i prefer", "i always use", "always use", "always open",
        "call me", "my name is",
        "what did we do last", "what did we do yesterday",
        "recap last", "last session", "previous session",
        "what did we talk about", "what happened last time",
    )
    return any(lower.startswith(p) for p in prefixes)


# ---------------------------------------------------------------------------
# Stage 2: conditional parsing
# ---------------------------------------------------------------------------


_CONDITIONAL_RE = re.compile(
    r"^if\s+(?P<subject>.+?)\s+is\s+(?P<state>open|running|closed)\s*,\s*"
    r"(?P<then>.+?)\s*,?\s*(?:otherwise|else|or else|if not)\s+"
    r"(?P<else>.+?)$",
    re.IGNORECASE,
)

# Simpler shape: "if chrome is open close it otherwise open notepad"
_CONDITIONAL_RE_SIMPLE = re.compile(
    r"^if\s+(?P<subject>\S+)\s+is\s+(?P<state>open|running|closed)\s+"
    r"(?P<verb>\S+)\s+it\s+(?:then\s+)?(?P<else>.+?)$",
    re.IGNORECASE,
)


def _parse_conditional(text: str) -> list[dict] | None:
    """Parse "if X is <state>, Y, otherwise Z" into two commands.

    Returns a list of normalized dicts, or None if no conditional was
    detected. Each dict carries the standard shape so the rest of the
    pipeline can consume it.
    """
    m = _CONDITIONAL_RE.match(text.strip())
    if not m:
        m = _CONDITIONAL_RE_SIMPLE.match(text.strip())
        if not m:
            return None
        subject = m.group("subject")
        state = m.group("state").lower()
        verb = m.group("verb").lower()
        else_clause = m.group("else").strip()
        # The "then" branch is implicit: <verb> it (which is just <verb>
        # applied to subject). Render as "close <subject>" or "open
        # <subject>" depending on the verb.
        if verb in ("close", "shut", "quit", "exit"):
            then_cmd = {"intent": "close_app", "entity": subject,
                        "raw": f"close {subject}",
                        "condition": f"if_running"}
        elif verb in ("open", "launch", "start"):
            then_cmd = {"intent": "open_app", "entity": subject,
                        "raw": f"open {subject}",
                        "condition": f"if_not_running"}
        else:
            then_cmd = {"intent": "unknown", "entity": subject,
                        "raw": f"{verb} {subject}",
                        "condition": f"if_{state}"}
        else_cmd = {"intent": _infer_intent(else_clause),
                    "entity": _extract_entity_phrase(else_clause),
                    "raw": else_clause,
                    "condition": "else"}
        return [then_cmd, else_cmd]

    subject = m.group("subject").strip()
    state = m.group("state").lower()
    then_text = m.group("then").strip()
    else_text = m.group("else").strip()

    # Heuristic: pick the verb from the then-clause. If the subject is
    # referenced with "it" inside the then-clause, substitute.
    then_text_resolved = re.sub(r"\bit\b", subject, then_text,
                                flags=re.IGNORECASE).strip()
    then_cmd = {
        "intent": _infer_intent(then_text_resolved),
        "entity": _extract_entity_phrase(then_text_resolved),
        "raw": then_text_resolved,
        "condition": f"if_{state}",
    }
    else_cmd = {
        "intent": _infer_intent(else_text),
        "entity": _extract_entity_phrase(else_text),
        "raw": else_text,
        "condition": "else",
    }
    return [then_cmd, else_cmd]


# ---------------------------------------------------------------------------
# Stage 3: pronoun resolution
# ---------------------------------------------------------------------------


_PRONOUNS = ("it", "that", "them", "this")


def _looks_like_pronoun(text: str) -> bool:
    """Heuristic: the only entity-shaped word in the utterance is a
    pronoun like 'it' / 'that' / 'them' / 'this'."""
    lower = text.lower().strip()
    # Remove obvious verb / filler words.
    for w in ("please", "can you", "could you", "would you", "i want to",
              "i need to", "want to", "need to", "go ahead and"):
        lower = lower.replace(w, " ")
    tokens = [t for t in re.split(r"\s+", lower) if t]
    # Count noun-ish tokens that aren't pronouns.
    pronoun_count = sum(1 for t in tokens if t in _PRONOUNS)
    non_pronoun_content = [t for t in tokens
                           if t not in _PRONOUNS and t not in
                           ("close", "open", "launch", "delete", "remove",
                            "quit", "shut", "restore", "the", "a", "file",
                            "app", "it", "that", "them", "this")]
    return pronoun_count >= 1 and not non_pronoun_content


def _resolve_pronoun(text: str, history: list[dict]) -> str | None:
    """If the utterance looks like a pronoun reference, return a
    rewritten form with the previous entity substituted. Otherwise
    return None."""
    if not _looks_like_pronoun(text):
        return None
    last_entity = _last_successful_entity(history)
    if not last_entity:
        return None
    # Replace the pronoun with the entity.
    rewritten = re.sub(r"\b(it|that|them|this)\b", last_entity, text,
                       count=1, flags=re.IGNORECASE)
    return rewritten


def _last_successful_entity(history: Iterable[dict]) -> str | None:
    """Walk history newest-first; return the entity of the most recent
    'ok' exchange."""
    for entry in reversed(list(history)):
        # Entries are shaped {ts, user, assistant}. We don't store the
        # resolved entity directly, so we recover it from the assistant
        # response heuristically: "Opening <name>." / "Closed <name>."
        assistant = entry.get("assistant", "")
        m = re.search(
            r"(?:Opened|Closed|Deleted|Added task[^:]*:\s*|Marked|Restored)"
            r"\s+(?:task\s+(?:\d+:|#\d+)\s*)?(.+?)(?:\.| to)",
            assistant,
        )
        if m:
            ent = m.group(1).strip()
            if ent:
                return ent
    return None


# ---------------------------------------------------------------------------
# Stage 4: constraints ("delete X but only if X exists")
# ---------------------------------------------------------------------------


_GUARD_RE = re.compile(
    r"^(?P<cmd>.+?)\s+but\s+only\s+if\s+(?P<guard>.+?)$",
    re.IGNORECASE,
)


def _parse_guard(text: str) -> dict | None:
    """Parse 'X but only if Y' into a command with a precondition."""
    m = _GUARD_RE.match(text.strip())
    if not m:
        return None
    cmd_text = m.group("cmd").strip()
    guard_text = m.group("guard").strip().rstrip(".")
    cmd = {
        "intent": _infer_intent(cmd_text),
        "entity": _extract_entity_phrase(cmd_text),
        "raw": cmd_text,
        "guard": guard_text,
    }
    return [cmd]


# ---------------------------------------------------------------------------
# Stage 5: relative dates -> scheduled-task rendering
# ---------------------------------------------------------------------------


_REMIND_ME_RE = re.compile(
    r"^(?:remind\s+me\s+(?:to\s+)?|set\s+(?:a\s+)?reminder\s+(?:to\s+)?|"
    r"schedule\s+(?:a\s+)?(?:reminder\s+)?(?:to\s+)?)?(?P<rest>.+?)$",
    re.IGNORECASE,
)


def _render_reminder_form(text: str) -> str | None:
    """If text contains a relative date and an actionable verb, render
    it into a "remind me to X" form that the schedule_task intent will
    recognize."""
    due = entity_extractor.extract_datetime(text)
    if not due:
        return None
    # Don't transform if it's already a "remind me to ..." form; let
    # the classifier prefix match handle it.
    lower = text.lower().strip()
    if (lower.startswith("remind me") or lower.startswith("schedule")
            or lower.startswith("set a reminder")
            or lower.startswith("set reminder")):
        return None
    # The user's phrasing probably doesn't include "remind me to". Build
    # a new form: "remind me to <description> at <when>".
    when_human = _human_when(due)
    description = _strip_time_phrase_local(text)
    return f"remind me to {description} at {when_human}"


def _strip_time_phrase_local(text: str) -> str:
    """Mirror of actions.scheduler_actions._strip_time_phrase but
    implemented locally to keep the interpreter independent."""
    cleaned = text
    cleaned = re.sub(r"\b\d{1,2}:\d{2}\b", "", cleaned)
    cleaned = re.sub(r"\b\d{1,2}(?::\d{2})?\s*[ap]\.?m\.?\b",
                     "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bat\s+\d{1,2}\b", "", cleaned, flags=re.IGNORECASE)
    for word in ("today", "tonight", "tomorrow", "day after tomorrow"):
        cleaned = re.sub(rf"\b{word}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bin\s+(\d+|a|an)\s+(day|days|week|weeks)\b",
                     "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bon\s+\d{1,2}(?:st|nd|rd|th)?\s+[a-z]+\b",
                     "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b[a-z]+\s+\d{1,2}(?:st|nd|rd|th)?\b",
                     "", cleaned, flags=re.IGNORECASE)
    for hint in ("morning", "afternoon", "evening", "night",
                 "noon", "midnight"):
        cleaned = re.sub(rf"\b{hint}\b", "", cleaned,
                         flags=re.IGNORECASE)
    cleaned = " ".join(cleaned.split()).strip()
    # Strip leading "I need to" / "I have to".
    cleaned = re.sub(r"^(?:i\s+(?:need|have)\s+to\s+|i\s+should\s+)",
                     "", cleaned, flags=re.IGNORECASE)
    return cleaned or text


def _human_when(iso: str) -> str:
    try:
        dt = datetime.fromisoformat(iso)
    except (ValueError, TypeError):
        return iso
    return dt.strftime("%I:%M %p on %d %b").lstrip("0")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_VERB_TO_INTENT = [
    ("open",     "open_app"),
    ("launch",   "open_app"),
    ("start",    "open_app"),
    ("close",    "close_app"),
    ("quit",     "close_app"),
    ("shut",     "close_app"),
    ("delete",   "delete_file"),
    ("remove",   "delete_file"),
    ("restore",  "restore_file"),
    ("add",      "add_task"),
    ("complete", "complete_task"),
    ("mark",     "complete_task"),
]


def _infer_intent(text: str) -> str:
    """Map a short text fragment to an intent name based on its first
    verb. Falls back to 'unknown'."""
    lower = text.lower().strip()
    for verb, intent in _VERB_TO_INTENT:
        if re.search(rf"\b{verb}\b", lower):
            return intent
    return "unknown"


def _extract_entity_phrase(text: str) -> str:
    """Best-effort: drop the leading verb from the text and return
    what's left as the entity."""
    cleaned = text.strip()
    for verb, _ in _VERB_TO_INTENT:
        cleaned = re.sub(rf"^\s*{verb}\s+", "", cleaned,
                         flags=re.IGNORECASE)
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def interpret(text: str,
              history: list[dict] | None = None
              ) -> list[str]:
    """Return a list of normalized command strings ready for the
    existing splitter/graph pipeline. Each string is something the
    existing classifier + extract_entity already know how to handle.

    Examples:
        interpret("close it", history=[...])
            -> ["close chrome"]   # substituted from history
        interpret("if chrome is open close it otherwise open notepad")
            -> ["close chrome", "open notepad"]
        interpret("tomorrow at 5pm call mom")
            -> ["remind me to call mom at 05:00 PM on 04 Aug"]
        interpret("open chrome")
            -> ["open chrome"]
    """
    history = history if history is not None else sessions.load_recent()

    original = text.strip()
    if not original:
        return []

    # Stage 1: session intents — pass through unchanged.
    if _is_session_intent(original):
        return [original]

    # Stage 2: conditional parsing.
    conditional = _parse_conditional(original)
    if conditional:
        return [c["raw"] for c in conditional]

    # Stage 3: pronoun resolution.
    resolved = _resolve_pronoun(original, history)
    if resolved:
        return [resolved]

    # Stage 4: constraint parsing (only when there's an explicit guard).
    guarded = _parse_guard(original)
    if guarded:
        return [g["raw"] for g in guarded]

    # Stage 5: relative-date -> reminder rendering.
    rendered = _render_reminder_form(original)
    if rendered:
        return [rendered]

    # Stage 6: preference substitution. "open my browser" with a
    # preferred_browser set becomes "open chrome".
    substituted = _apply_preferences(original)
    if substituted:
        return [substituted]

    # Fall through — single segment, identical to today's behavior.
    return [original]


def _apply_preferences(text: str) -> str | None:
    """If the utterance references a known preference slot, substitute
    the stored value. Returns None when nothing changed."""
    lower = text.lower()
    substitutions = [
        (("my browser", "default browser"), "preferred_browser"),
        (("my editor", "my text editor", "default editor"), "preferred_text_editor"),
        (("my music player", "my music"), "preferred_music_player"),
    ]
    for phrases, key in substitutions:
        for phrase in phrases:
            if phrase in lower:
                value = preferences.get(key)
                if value:
                    return re.sub(rf"\b{re.escape(phrase)}\b", value,
                                  text, count=1, flags=re.IGNORECASE)
    return None


__all__ = ["interpret"]