
import re
import spacy
from datetime import datetime, timedelta

print("[Entity] Loading spaCy model 'en_core_web_sm'...")
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("[Entity] Warning: spaCy model not found. Run: python -m spacy download en_core_web_sm")
    nlp = None

WORD_TO_NUM = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20"
}

# Expanded filler phrases - sorted by length (longest first) for correct replacement order
FILLER_PHRASES = sorted([
    "could you please", "can you please", "would you please",
    "could you", "can you", "would you", "will you",
    "please", "for me", "i want to", "i need to", "i'd like to",
    "go ahead and",
    # Added fillers from issue
    "okay", "alright", "the task", "so", "well", "actually",
    "just", "kind of", "sort of",
    # Common filler fragments that slip through when "i" is absent
    "want to", "need to",
], key=len, reverse=True)

# Sort each intent's trigger words by length (longest first)
INTENT_TRIGGER_WORDS = {
    "open_app": sorted(["open", "launch", "start up", "start", "fire up", "pull up", "get", "running"], key=len, reverse=True),
    "close_app": sorted(["close", "quit", "shut", "exit"], key=len, reverse=True),
    "add_task": sorted(["add a task to", "add a task", "add task", "remind me to", "add a new task called",
                       "put", "on my list", "note that", "i need to"], key=len, reverse=True),
    "list_tasks": [],  # these intents don't need an entity extracted
    "complete_task": sorted(["mark", "as done", "done", "as complete", "complete", "the task",
                           "check off", "i finished", "i'm done with", "is complete"], key=len, reverse=True),
    "update_task": sorted(["change the task", "rename the task", "update the task", "edit the task",
                          "change task", "update task", "rename task", "edit task"], key=len, reverse=True),
    "delete_file": sorted(["delete", "remove", "get rid of", "trash", "the file called"], key=len, reverse=True),
    "restore_file": sorted(["restore", "bring back", "undo that delete", "get my file back", "from trash"], key=len, reverse=True),
    "shutdown": [],
    "restart": [],
    "get_news": [],
    "refresh_apps": [],
    # Small-talk intents have no entity to extract — the handler
    # ignores the entity arg and pulls a response from a bank by
    # sub-category. We register empty lists for documentation.
    "small_talk_greeting": [],
    "small_talk_wellbeing": [],
    "small_talk_gratitude": [],
    "small_talk_humor": [],
    "small_talk_banter": [],
    "small_talk_farewell": [],
}


def extract_entity(text: str, intent: str) -> str:

    # Normalization first pass: lowercase, strip leading filler, collapse spaces
    cleaned = text.lower().strip()

    # Spoken-number-to-digit conversion for complete_task specifically
    if intent == "complete_task":
        # Translate words to digits
        for word, val in WORD_TO_NUM.items():
            cleaned = re.sub(rf"\b{word}\b", val, cleaned, flags=re.IGNORECASE)
        
        # Regex to catch "number <N>" or "task <N>" patterns and pull out just the digit
        match = re.search(r"\b(?:task\s+number|number|task)\s+(\d+)\b", cleaned, re.IGNORECASE)
        if match:
            return match.group(1)

    # Strip leading filler words that often start voice commands
    for prefix in ["okay ", "so ", "well "]:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]

    cleaned = cleaned.strip()
    cleaned = cleaned.rstrip(".!?")   # only strip END-of-sentence punctuation
    cleaned = cleaned.replace(",", "")  # commas never appear inside filenames/app names
    cleaned = " ".join(cleaned.split())  # collapse multiple spaces

    # Strip conversational filler first using word boundaries to prevent substring mangling
    for filler in FILLER_PHRASES:
        cleaned = re.sub(rf"\b{re.escape(filler)}\b", "", cleaned, flags=re.IGNORECASE)

    # Strip words specific to this intent using word boundaries
    for trigger in INTENT_TRIGGER_WORDS.get(intent, []):
        cleaned = re.sub(rf"\b{re.escape(trigger)}\b", "", cleaned, flags=re.IGNORECASE)

    # Collapse leftover extra whitespace from the removals above
    cleaned = " ".join(cleaned.split())

    return cleaned


def analyze(text: str):
    if nlp is None:
        print("  (spaCy model not available)")
        return
    doc = nlp(text)
    for token in doc:
        print(f"  {token.text:15} POS={token.pos_:8} DEP={token.dep_:12} HEAD={token.head.text}")


# ---------------------------------------------------------------------------
# Date / time extraction for reminders
# ---------------------------------------------------------------------------

# Default hour when only a date (no time-of-day) is given.
try:
    from config import DEFAULT_REMINDER_HOUR  # noqa: E402
except ImportError:
    DEFAULT_REMINDER_HOUR = 9

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}

# Words -> relative day offset from today.
_DAY_WORDS = {
    "today": 0,
    "tonight": 0,
    "tomorrow": 1,
    "day after tomorrow": 2,
}

# Words -> time-of-day hint (24h).
_TIME_HINTS = {
    "morning":   9,
    "afternoon": 14,
    "evening":   18,
    "night":     21,
    "noon":      12,
    "midnight":  0,
}


def _parse_clock_time(text: str):
    """Pull a clock time like '5pm' or '17:00' from ``text``.

    Returns (hour24, minute) or None. Does not modify the input.
    """
    # 24-hour with colon, e.g. "17:00" or "9:30"
    m = re.search(r"\b(\d{1,2}):(\d{2})\b", text)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if 0 <= h <= 23 and 0 <= mi <= 59:
            return (h, mi)

    # 12-hour with am/pm, e.g. "5pm", "5 pm", "5:30pm"
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap]\.?m\.?)\b",
                  text, re.IGNORECASE)
    if m:
        h = int(m.group(1))
        mi = int(m.group(2) or 0)
        ampm = m.group(3).lower().rstrip(".")
        if ampm.startswith("p") and h < 12:
            h += 12
        elif ampm.startswith("a") and h == 12:
            h = 0
        if 0 <= h <= 23 and 0 <= mi <= 59:
            return (h, mi)

    # Bare hour with "at" prefix, e.g. "at 5" — heuristic default.
    m = re.search(r"\bat\s+(\d{1,2})\b", text, re.IGNORECASE)
    if m:
        h = int(m.group(1))
        if 1 <= h <= 23:
            # Heuristic: small hours (1-7) lean evening for tasks.
            if 1 <= h <= 7:
                h += 12
            return (h, 0)

    return None


def _parse_day_offset(text: str, now: datetime):
    """Return (day_offset_from_now, found_in_text).

    When found_in_text is False the offset is 0 (today).

    Accepts:
      - "today" / "tonight" / "tomorrow" / "day after tomorrow"
      - "in N (day|days|week|weeks|month|months)"
      - "N (day|days|week|weeks|month|months) from now"
    """
    lower = text.lower()
    for phrase, off in _DAY_WORDS.items():
        if phrase in lower:
            return (off, True)

    # Standard "in N <unit>".
    m = re.search(
        r"\bin\s+(\d+|a|an)\s+(day|days|week|weeks|month|months)\b",
        lower,
    )
    if m:
        n_raw = m.group(1)
        n = 1 if n_raw in ("a", "an") else int(n_raw)
        unit = m.group(2)
        if unit.startswith("week"):
            n *= 7
        elif unit.startswith("month"):
            n *= 30  # approximate; fine for "in 3 months" hints
        return (n, True)

    # "N <unit> from now" — e.g. "3 weeks from now".
    m = re.search(
        r"\b(\d+|a|an)\s+(day|days|week|weeks|month|months)\s+from\s+now\b",
        lower,
    )
    if m:
        n_raw = m.group(1)
        n = 1 if n_raw in ("a", "an") else int(n_raw)
        unit = m.group(2)
        if unit.startswith("week"):
            n *= 7
        elif unit.startswith("month"):
            n *= 30
        return (n, True)

    return (0, False)


def _parse_explicit_date(text: str, now: datetime):
    """Parse 'on 17th july' / 'july 17' / 'july 17th'."""
    lower = text.lower()

    # "<day><ordinal> <month>"  e.g. "17th july"
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\b", lower)
    # "<month> <day><ordinal>"  e.g. "july 17th"
    m2 = re.search(r"\b([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?\b", lower)

    candidates = []
    for match in (m, m2):
        if not match:
            continue
        if match is m:
            day_str, month_str = match.group(1), match.group(2)
        else:
            month_str, day_str = match.group(1), match.group(2)
        if month_str not in _MONTHS:
            continue
        try:
            day = int(day_str)
        except ValueError:
            continue
        if not 1 <= day <= 31:
            continue
        candidates.append((_MONTHS[month_str], day))

    if not candidates:
        return None

    month, day = candidates[0]
    year = now.year
    try:
        dt = datetime(year, month, day, DEFAULT_REMINDER_HOUR, 0)
    except ValueError:
        return None
    # If the date is in the past, roll to next year.
    if dt < now - timedelta(days=1):
        try:
            dt = datetime(year + 1, month, day, DEFAULT_REMINDER_HOUR, 0)
        except ValueError:
            return None
    return dt


def _parse_time_hint(text: str):
    """Pull a time-of-day hint like 'morning' / 'evening' from text."""
    lower = text.lower()
    for hint, hour in _TIME_HINTS.items():
        if re.search(rf"\b{hint}\b", lower):
            return hour
    return None


def extract_datetime(text: str,
                     now: datetime | None = None) -> str | None:
    """Best-effort date/time parser for natural-language reminders.

    Returns an ISO-formatted datetime string, or None if no date/time
    could be parsed. Examples:

        extract_datetime("remind me at 5pm tomorrow")
            -> "2026-08-04T17:00:00"
        extract_datetime("on 17th july call mom")
            -> "2026-07-17T09:00:00"
        extract_datetime("in 3 days do laundry")
            -> "2026-08-06T09:00:00"
        extract_datetime("tomorrow morning")
            -> "2026-08-04T09:00:00"
        extract_datetime("hello")
            -> None
    """
    if not text:
        return None

    now = now or datetime.now()

    day_offset, found_day = _parse_day_offset(text, now)
    clock = _parse_clock_time(text)
    time_hint = _parse_time_hint(text)
    explicit = _parse_explicit_date(text, now)

    if explicit is not None:
        target_date = explicit
        if clock:
            target_date = target_date.replace(hour=clock[0],
                                               minute=clock[1])
        elif time_hint is not None:
            target_date = target_date.replace(hour=time_hint)
        return target_date.isoformat()

    if found_day:
        target_date = now + timedelta(days=day_offset)
        target_date = target_date.replace(hour=0, minute=0,
                                          second=0, microsecond=0)
        if clock:
            target_date = target_date.replace(hour=clock[0],
                                               minute=clock[1])
        elif time_hint is not None:
            target_date = target_date.replace(hour=time_hint)
        else:
            target_date = target_date.replace(hour=DEFAULT_REMINDER_HOUR)
        return target_date.isoformat()

    if clock is not None:
        target_date = now.replace(hour=clock[0], minute=clock[1],
                                  second=0, microsecond=0)
        # If the time has already passed today, schedule for tomorrow.
        if target_date < now:
            target_date += timedelta(days=1)
        return target_date.isoformat()

    return None


# ---------------------------------------------------------------------------
# dateparser-based natural-language due-date extraction
# ---------------------------------------------------------------------------

# Words that commonly precede a date phrase but aren't themselves dates.
# dateparser often matches only the core word (e.g. "friday") while the
# user said "next friday".  We strip these leftover modifiers from the
# cleaned description so the user doesn't end up with "submit the report
# next" as the task name.
_DATE_MODIFIER_WORDS = {
    "next", "this", "coming", "upcoming", "following",
    "last", "previous", "past",
    "by", "before", "after", "until", "on", "at", "in",
}


def parse_due_date(text: str,
                   now: datetime | None = None,
                   ) -> tuple[str | None, str]:
    """Extract a due date/time from *text* using ``dateparser``.

    Returns ``(iso_datetime_string_or_None, cleaned_description)``.

    *cleaned_description* has the date/time phrase (and any leftover
    modifier words like "next") stripped out so it can be used as the
    task description directly.

    Examples::

        parse_due_date("call the dentist tomorrow")
            -> ("2026-08-09T...", "call the dentist")
        parse_due_date("remind me in an hour to check the oven")
            -> ("2026-08-08T...", "remind me to check the oven")
        parse_due_date("buy milk")
            -> (None, "buy milk")
    """
    if not text or not text.strip():
        return (None, text or "")

    try:
        from dateparser.search import search_dates
    except ImportError:
        # dateparser not installed — degrade gracefully.
        return (None, text)

    now = now or datetime.now()

    results = search_dates(
        text,
        languages=["en"],
        settings={
            "PREFER_DATES_FROM": "future",
            "RELATIVE_BASE": now,
        },
    )

    if not results:
        return (None, text)

    # Filter out false positives: reject any match that is a single
    # short word that doesn't look like a real date token (e.g. "me",
    # "to", "a").  Real date fragments are ≥ 2 chars and either contain
    # digits or are recognized date/time words.
    _DATE_WORDS = {
        "today", "tonight", "tomorrow", "yesterday",
        "monday", "tuesday", "wednesday", "thursday", "friday",
        "saturday", "sunday", "noon", "midnight",
        "morning", "afternoon", "evening", "night",
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
        "oct", "nov", "dec", "hour", "hours", "minute", "minutes",
        "week", "weeks", "day", "days", "month", "months",
        "am", "pm",
    }

    valid_results = []
    for matched_text, matched_dt in results:
        tokens = matched_text.lower().split()
        # A single-word match must be a recognized date word or contain
        # digits; otherwise it's almost certainly a false positive.
        if len(tokens) == 1:
            word = tokens[0].rstrip(".,;:!?")
            if word not in _DATE_WORDS and not any(c.isdigit() for c in word):
                continue
        valid_results.append((matched_text, matched_dt))

    if not valid_results:
        return (None, text)

    # Pick the best match.  If multiple results, prefer the one that
    # is in the future (closest to now but after it).
    best_text, best_dt = valid_results[0]
    for mt, mdt in valid_results[1:]:
        if mdt >= now and (best_dt < now or mdt < best_dt):
            best_text, best_dt = mt, mdt

    # Build the cleaned description by removing the matched date phrase
    # and any leftover modifier words adjacent to it.
    cleaned = text
    # Remove the matched substring.
    idx = cleaned.lower().find(best_text.lower())
    if idx != -1:
        cleaned = cleaned[:idx] + cleaned[idx + len(best_text):]

    # Remove orphaned modifier words that were adjacent to the date
    # phrase (e.g. "next" in "next friday" when dateparser matched
    # only "friday").
    words = cleaned.split()
    filtered = [w for w in words if w.lower().strip(".,;:!?") not in _DATE_MODIFIER_WORDS
                or w.lower().strip(".,;:!?") == "to"]
    # Keep "to" since it's common in task descriptions ("remind me to ...")
    cleaned = " ".join(filtered).strip()

    # Collapse extra whitespace / trailing punctuation.
    cleaned = " ".join(cleaned.split())
    cleaned = cleaned.strip(" ,;:-")

    if not cleaned:
        cleaned = text  # safety fallback

    return (best_dt.isoformat(), cleaned)


    # Standalone test: run `python -m intents.entity_extractor`

    # Basic test cases
    basic_tests = [
        ("could you please open chrome for me", "open_app"),
        ("can you launch spotify", "open_app"),
        ("remind me to call the dentist", "add_task"),
        ("please delete the file called notes.txt", "delete_file"),
        ("mark task one as done", "complete_task"),
    ]

    print("=== Basic Tests ===")
    for text, intent in basic_tests:
        entity = extract_entity(text, intent)
        print(f"'{text}'  [{intent}]  ->  entity: '{entity}'")

    # Edge case tests for overlapping phrase bug fix
    print("\n=== Overlapping Phrase Edge Cases ===")
    edge_cases = [
        # Test 1: "mark the task repair call as complete" should extract "repair call"
        # The bug was: "complete" stripped as standalone breaks "as complete",
        # and "okay"/"the task" weren't in filler list
        ("mark the task repair call as complete", "complete_task", "repair call"),
        # Test 2: Leading "okay" should be stripped
        ("okay open notepad", "open_app", "notepad"),
        # Test 3: Leading "so" should be stripped
        ("so launch chrome for me", "open_app", "chrome"),
        # Test 4: Leading "well" should be stripped
        ("well start spotify please", "open_app", "spotify"),
        # Test 5: "kind of" and "sort of" fillers
        ("kind of want to open firefox", "open_app", "firefox"),
        ("sort of need to add task call mom", "add_task", "call mom"),
        # Test 6: "just" filler
        ("just open calculator please", "open_app", "calculator"),
        # Test 7: "actually" filler
        ("actually can you open vscode", "open_app", "vscode"),
        # Test 8: "the task" as filler (ambiguous but should be handled)
        ("the task complete report", "complete_task", "report"),
        # Test 9: Multiple consecutive fillers
        ("okay so just open chrome please", "open_app", "chrome"),
        # Test 10: "as complete" should be stripped together, not "complete" alone
        # Note: "mark task X" keeps "task" since it's ambiguous (could be "task fix bug")
        ("please mark task fix bug as complete", "complete_task", "task fix bug"),
        # Test 11: with "the task" it correctly strips
        ("please mark the task fix bug as complete", "complete_task", "fix bug"),
        # New disfluency & boundary bugs test cases
        ("mark task number 5 has complete", "complete_task", "5"),
        ("complete task five", "complete_task", "5"),
        ("mark the task has_done as done", "complete_task", "has_done"),
    ]

    all_passed = True
    for text, intent, expected in edge_cases:
        entity = extract_entity(text, intent)
        passed = entity == expected
        status = "[PASS]" if passed else "[FAIL]"
        if not passed:
            all_passed = False
        print(f"{status} '{text}'")
        print(f"    expected: '{expected}'")
        print(f"    got:      '{entity}'")

    print(f"\n=== Results: {'ALL PASSED' if all_passed else 'SOME FAILED'} ===")

    print("\n--- Token breakdown example ---")
    analyze("could you please open chrome for me")
