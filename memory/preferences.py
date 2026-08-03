"""
Rolling user preferences.

A small JSON file holds key/value preferences such as preferred
browser, text editor, or user name. The interpreter reads this file
to resolve ambiguous references like "open my browser" -> "chrome".

Kept deliberately tiny so the file is rewritten in full on every
update (no read-modify-write race issues; no append-only log).
"""

from __future__ import annotations

import json
import os
import re

from config import PREFERENCES_FILE


_DEFAULT_PREFS = {
    "preferred_browser":      None,
    "preferred_text_editor":  None,
    "preferred_music_player": None,
    "user_name":              None,
}


def _load() -> dict:
    if not os.path.exists(PREFERENCES_FILE):
        return dict(_DEFAULT_PREFS)
    try:
        with open(PREFERENCES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return dict(_DEFAULT_PREFS)
    # Backfill any keys added since the file was written.
    for k, v in _DEFAULT_PREFS.items():
        data.setdefault(k, v)
    return data


def _save(data: dict) -> None:
    with open(PREFERENCES_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get(key: str, default=None):
    return _load().get(key, default)


def set(key: str, value) -> None:
    data = _load()
    data[key] = value
    _save(data)


# Regex patterns for "set_from_command" — each captures the value the
# user wants to store.
_PREFERENCE_PATTERNS = [
    # "I prefer X over Y" / "I prefer X"
    (re.compile(r"\bi\s+prefer\s+(?:to\s+use\s+)?(.+?)(?:\s+over\s+.+)?$",
                re.IGNORECASE), "preferred"),
    # "always use X" / "always open X"
    (re.compile(r"\balways\s+(?:use|open|launch)\s+(.+)$",
                re.IGNORECASE), "preferred"),
    # "my name is X" / "call me X"
    (re.compile(r"\b(?:my\s+name\s+is|call\s+me)\s+(.+)$",
                re.IGNORECASE), "user_name"),
]

# Map preference intent keywords -> preference key.
_PREFERENCE_KEYWORDS = [
    ("browser",     "preferred_browser"),
    ("editor",      "preferred_text_editor"),
    ("text editor", "preferred_text_editor"),
    ("music",       "preferred_music_player"),
    ("player",      "preferred_music_player"),
]


def _match_preference_key(value: str) -> str | None:
    """Given a value string like 'chrome for browsing', pick the
    preference key it most likely refers to. Falls back to None."""
    v = value.lower().strip()
    for keyword, key in _PREFERENCE_KEYWORDS:
        if keyword in v:
            # Strip the keyword phrase to get the actual value.
            stripped = re.sub(rf"\b{re.escape(keyword)}\b", "", v).strip()
            stripped = re.sub(r"\s+", " ", stripped).strip()
            return stripped or v
    return v or None


def set_from_command(text: str) -> tuple[bool, str]:
    """If ``text`` is a preference-setting utterance, parse and store it.

    Returns (matched, confirmation_message). When no match is found,
    returns (False, "") and the caller should treat the input as a
    regular command.
    """
    cleaned = text.strip().rstrip(".!?")
    for pattern, kind in _PREFERENCE_PATTERNS:
        m = pattern.search(cleaned)
        if not m:
            continue
        value = m.group(1).strip().rstrip(".,;:")
        if not value:
            continue
        if kind == "user_name":
            set("user_name", value)
            return True, f"I'll call you {value} from now on."
        # kind == "preferred"
        key_value = _match_preference_key(value)
        if key_value is None:
            continue
        # Look up which preference key this maps to.
        for keyword, key in _PREFERENCE_KEYWORDS:
            if keyword in value.lower():
                set(key, key_value)
                return True, f"Got it, I'll use {key_value} for {keyword}."
        # Fall through — couldn't classify, ignore.
        return False, ""
    return False, ""


__all__ = ["get", "set", "set_from_command"]