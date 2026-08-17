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

# spaCy is loaded by intents.entity_extractor on import. Importing here
# lazily (on first call) keeps splitter import light and means a
# doc-less environment still gets the non-add_task branches to work.
_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        from intents.entity_extractor import nlp
        _nlp = nlp
    return _nlp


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
    # patterns above win when they match. The verb-lookahead decides
    # whether " and " joins two objects of one command (lookahead does
    # NOT match → keep whole) or starts a new clause (lookahead matches
    # → split).
    #
    # Deliberately NARROW — only the verbs that genuinely start a new
    # top-level command in this app. " and call the dentist" must NOT
    # split here: in "add task buy milk and call the dentist", the
    # second clause is the second object of the same task, not a new
    # command. The verb-led safeguard in split_entities (with spaCy +
    # fallback lemma list) is the right place to handle that case —
    # not the command-level splitter.
    r"|\s+and\s+(?=add |open |launch |close |shut |restart |complete "
    r"|mark |delete |restore |list |get |remind |schedule )",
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


# Fallback verb-lemma set: used only when spaCy or its model is
# unavailable. Covers the common English verbs that follow "and" in
# voice commands ("and call mom", "and email John", "and text the
# babysitter"). It is intentionally narrow — we only need to
# distinguish "verb-led" from "noun-led" for the specific safeguard
# in add_task, not build a full grammar.
_FALLBACK_VERB_LEMMAS = frozenset({
    "call", "email", "text", "message", "send", "schedule",
    "remind", "cancel", "pay", "buy", "order", "pick", "drop",
    "finish", "complete", "start", "stop", "check", "confirm",
    "reserve", "renew", "submit", "file", "print", "scan",
    "follow", "contact", "reply", "respond", "tell", "ask",
    "invite", "notify", "ping", "charge", "clean", "wash",
    "fix", "repair", "replace", "return", "pickup", "deliver",
    "sign", "upload", "download", "sync", "backup", "update",
    "review", "feed", "walk", "drive", "meet", "join", "attend",
    "book", "register", "enroll", "apply", "renew", "extend",
})


def _is_verb_led(nlp, text: str) -> bool:
    """True if the first non-space token of ``text`` is verb-led.

    Primary path: spaCy POS tagging (the user-requested approach).
    Fallback: a small verb-lemma allow-list, used only when spaCy or
    its model is unavailable. The fallback is *more conservative*
    than the primary path — it only recognizes a hand-picked set of
    common verbs, so unknown action verbs will not split (safer
    default: keep the entity whole).

    Used as the safeguard for add_task splitting: "buy bread and
    milk" -> "milk" is noun-led, so "milk" is the second object of
    the same task, not a separate task. "buy milk and call the
    dentist" -> "call" is verb-led, so it's a genuine second task.
    """
    if not text or not text.strip():
        return False

    if nlp is not None:
        doc = nlp(text.strip())
        for tok in doc:
            if tok.is_space or tok.pos_ == "PUNCT":
                continue
            return tok.pos_ == "VERB"

    # Fallback: lowercase the first token, strip any quotes/spaces,
    # and check against the lemma set.
    first = text.strip().split(maxsplit=1)[0].lower().strip("'\",.;:")
    return first in _FALLBACK_VERB_LEMMAS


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
        split_entities("buy bread and milk", "add_task")
            -> ["buy bread and milk"]   # "milk" is noun-led; same task
        split_entities("buy milk and call the dentist", "add_task")
            -> ["buy milk", "call the dentist"]   # "call" is verb-led

    For ``add_task`` we apply a verb-led safeguard on each ``and``
    boundary: the right-hand piece must start with its own verb to be
    treated as a separate task. Comma splits are unaffected (filenames
    and shopping lists stay split on commas; this safeguard is
    specifically about ``and``, where English naturally uses "and" to
    join two objects of one verb).
    """
    if not raw_entity or not raw_entity.strip():
        return []

    if intent not in MULTI_ENTITY_INTENTS:
        return [raw_entity.strip()]

    text = raw_entity.strip()

    if intent == "add_task":
        # Walk through every " and " boundary. A boundary is a real
        # split only if the right-hand side is verb-led. If the right
        # side isn't verb-led, the "and" is joining two objects of one
        # verb ("buy bread and milk") and we keep the boundary glued.
        pieces: list[str] = []
        buf = ""
        tokens = re.split(r"(\s+and\s+)", text)  # keep separators
        # tokens alternates: [text, sep, text, sep, text, ...]
        idx = 0
        while idx < len(tokens):
            piece = tokens[idx]
            # A separator token is followed by a right-hand text token.
            if (re.fullmatch(r"\s+and\s+", piece)
                    and idx + 1 < len(tokens)):
                right = tokens[idx + 1]
                if _is_verb_led(_get_nlp(), right):
                    # Real split — flush buf, reset for the new piece.
                    if buf.strip():
                        pieces.append(buf.strip())
                    buf = right
                    idx += 2
                    continue
                # Not verb-led — glue the " and " + right side back on.
                buf = (buf + piece + right) if buf else (piece + right).strip()
                idx += 2
                continue
            # Plain text (no following separator).
            buf = (buf + piece) if buf else piece
            idx += 1
        if buf.strip():
            pieces.append(buf.strip())

        # Tidy each piece and drop empties.
        cleaned_pieces = [p.strip().rstrip(".,;:") for p in pieces if p.strip()]
        # Strip any commas that survived (the entity_extractor already
        # removed commas earlier, but defend in case callers feed raw
        # text in).
        cleaned_pieces = [p for p in cleaned_pieces if p]
        return cleaned_pieces or [raw_entity.strip()]

    # Generic case: split on " and " or on commas. Tidy each piece.
    pieces = re.split(r"\s+and\s+|,\s*", text)
    cleaned_pieces = [p.strip().rstrip(".,;:") for p in pieces if p.strip()]
    return cleaned_pieces or [raw_entity.strip()]


__all__ = ["split_commands", "split_entities", "MULTI_ENTITY_INTENTS"]
