"""
Splits a single spoken utterance into one or more command segments.

The hard problem: "and" sometimes joins two objects of one verb
("open chrome and spotify") and sometimes joins two distinct commands
("open chrome and add task buy milk"). We solve this with a
split-then-validate strategy that reuses the existing
IntentClassifier as the source of truth: split on conjunctions, then
reclassify each fragment — if 2+ pieces classify cleanly, the
conjunction was joining two commands; if fewer, the conjunction was
joining objects of one verb and we fall back to the whole sentence.
"""

from __future__ import annotations

import re

from intents.preprocessing import clean_transcript

# Defer the heavy classifier import to first call, so tests that only
# use split_entities don't pull in chromadb / sentence-transformers.
_classifier = None


def _get_classifier():
    global _classifier
    if _classifier is None:
        from intents.intent_classifier import IntentClassifier
        from config import INTENT_CONFIDENCE_THRESHOLD
        _classifier = IntentClassifier()
        # Stash the threshold on the function object so the splitter
        # doesn't need a second module-level import either.
        _get_classifier.threshold = INTENT_CONFIDENCE_THRESHOLD
    return _classifier


# Intents that take a list of objects (e.g. "open chrome and spotify"
# -> open_app twice, once per entity). Other intents either take a
# single entity or none.
MULTI_ENTITY_INTENTS = {
    "open_app",
    "close_app",
    "add_task",
    "complete_task",
    "delete_file",
    "restore_file",
}


# Split pattern. A conjunction genuinely starts a new clause when it is
# preceded by a comma OR by the end of an obvious verb phrase AND
# followed by a likely verb token. We try the looser pattern first and
# rely on step 3 (reclassify each fragment) to discard junk splits.
#
# Examples that match:
#   "open chrome, and open spotify"   -> ", and "  -> ["open chrome", "open spotify"]
#   "open chrome then open spotify"   -> " then "  -> ["open chrome", "open spotify"]
#   "open chrome and add task milk"   -> " and "   -> ["open chrome", "add task milk"]
#   "open chrome"                     -> no match   -> ["open chrome"]
_SPLIT_PATTERN = re.compile(
    r",\s*(?:and|then|also)\s+"
    r"|\s+,\s+"
    r"|\s+(?:then|also)\s+"
    # Bare " and " between segments — kept last so the longer/clearer
    # patterns above win when they match.
    r"|\s+and\s+(?=add |close |delete |restore |open |launch |start "
    r"|complete |mark |shut |restart |list |remind |get )",
    re.IGNORECASE,
)


def split_commands(text: str) -> list[str]:
    """Return one or more command segments parsed out of ``text``.

    Algorithm (split-then-validate, no whole-sentence gate):

    1. Split on conjunctions. If we only get one piece, the sentence
       is a single command — return it.
    2. Otherwise, reclassify each fragment. If at least two fragments
       classify cleanly (intent + confidence >= threshold), the
       conjunction was joining two distinct commands — return them.
    3. If fewer than two fragments classify cleanly, the conjunction
       was joining objects of one verb (e.g. "open chrome and spotify"
       splits into ["open chrome", "spotify"] but "spotify" alone has
       no intent) — fall back to the whole sentence as a single
       command.

    This is the inverse of the original "classify-first" approach:
    the prefix-override in the existing classifier is too aggressive
    to trust as a top-level gate (it scores every "open ..." sentence
    at 1.0 even when the sentence is genuinely multi-command).
    Letting the split run and validating each fragment is more
    robust.
    """
    cleaned = clean_transcript(text).strip()
    if not cleaned:
        return []

    classifier = _get_classifier()
    threshold = getattr(_get_classifier, "threshold", 0.45)

    # Step 1: try splitting on conjunctions.
    raw_parts = _SPLIT_PATTERN.split(cleaned)
    parts = [p.strip().rstrip(".,;:") for p in raw_parts if p.strip()]
    if len(parts) <= 1:
        return [cleaned]

    # Step 2: reclassify each fragment. Keep fragments that classify
    # cleanly.
    surviving: list[str] = []
    for part in parts:
        i, c = classifier.classify(part)
        if i is not None and c >= threshold:
            surviving.append(part)

    # Step 3: 2+ surviving fragments -> genuinely multi-command.
    # Otherwise the conjunction joined objects of one verb.
    if len(surviving) >= 2:
        return surviving
    return [cleaned]


def split_entities(raw_entity: str, intent: str) -> list[str]:
    """Split an extracted entity string into one or more concrete
    entities when the intent takes plural objects.

    Examples:
        split_entities("chrome and spotify", "open_app")
            -> ["chrome", "spotify"]
        split_entities("report.docx, notes.txt", "delete_file")
            -> ["report.docx", "notes.txt"]
        split_entities("buy milk", "add_task")
            -> ["buy milk"]
    """
    if not raw_entity or not raw_entity.strip():
        return []

    if intent not in MULTI_ENTITY_INTENTS:
        return [raw_entity.strip()]

    # Split on " and " or on commas. Tidy each piece.
    pieces = re.split(r"\s+and\s+|,\s*", raw_entity)
    cleaned_pieces = [p.strip().rstrip(".,;:") for p in pieces if p.strip()]
    return cleaned_pieces or [raw_entity.strip()]


__all__ = ["split_commands", "split_entities", "MULTI_ENTITY_INTENTS"]
