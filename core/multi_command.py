
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph




class MultiCommandState(TypedDict, total=False):
    raw_text: str
    segments: list[str]
    classified: list[dict]
    results: list[dict]
    display: str
    spoken: str


_dispatcher_handlers = None
_classifier = None
_split_entities_helper = None


def _get_intent_handlers() -> dict:
    global _dispatcher_handlers
    if _dispatcher_handlers is None:
        from core.dispatcher import INTENT_HANDLERS
        _dispatcher_handlers = INTENT_HANDLERS
    return _dispatcher_handlers


def _get_classifier():

    global _classifier, _split_entities_helper
    if _classifier is None:
        from intents.intent_classifier import IntentClassifier
        from core.splitter import split_entities
        _classifier = IntentClassifier()
        _split_entities_helper = split_entities
    return _classifier



def _node_split_commands(state: MultiCommandState) -> MultiCommandState:
    segments = state.get("segments") or [state.get("raw_text", "")]
    return {**state, "segments": segments}



def _node_classify_each(state: MultiCommandState) -> MultiCommandState:
    classifier = _get_classifier()
    split_entities = _split_entities_helper
    # Imports used inside the loop — keep local so a non-classify test
    # doesn't trigger them.
    from intents.entity_extractor import extract_entity
    classified: list[dict] = []

    for segment in state.get("segments", []):
        record: dict = {"segment": segment, "intent": None, "confidence": 0.0,
                        "entities": [], "error": None}
        try:
            intent, conf = classifier.classify(segment)
        except Exception as exc:  # pragma: no cover - defensive
            record["error"] = f"classify failed: {exc}"
            classified.append(record)
            continue

        if intent is None:
            record["error"] = f"could not classify '{segment}'"
            classified.append(record)
            continue

        record["intent"] = intent
        record["confidence"] = conf

        try:
            raw_entity = extract_entity(segment, intent) or ""
        except Exception as exc:  # pragma: no cover - defensive
            record["error"] = f"extract_entity failed: {exc}"
            classified.append(record)
            continue

        record["entities"] = split_entities(raw_entity, intent)
        classified.append(record)

    return {**state, "classified": classified}




def _node_execute_each(state: MultiCommandState) -> MultiCommandState:
    results: list[dict] = []

    for record in state.get("classified", []):
        intent = record.get("intent")
        entities = record.get("entities") or []
        segment = record.get("segment", "")

        if record.get("error") or not intent:
            results.append({
                "segment": segment,
                "intent": intent,
                "entity": "",
                "status": "skipped",
                "display": record.get("error") or "skipped",
                "spoken": record.get("error") or "skipped",
            })
            continue

        handler = _get_intent_handlers().get(intent)
        if handler is None:
            results.append({
                "segment": segment,
                "intent": intent,
                "entity": "",
                "status": "skipped",
                "display": f"No handler for intent '{intent}'",
                "spoken": "no handler",
            })
            continue
        call_entities = entities if entities else [""]

        for entity in call_entities:
            try:
                # Handlers may accept an optional `due_at` kwarg
                # (e.g. schedule_task); default to positional-only call.
                res = handler(entity)
            except TypeError:
                # Handler didn't accept the entity argument? Unlikely.
                raise
            except Exception as exc:
                results.append({
                    "segment": segment,
                    "intent": intent,
                    "entity": entity,
                    "status": "failed",
                    "display": f"Error while running {intent}: {exc}",
                    "spoken": "something went wrong",
                })
                continue

            if isinstance(res, tuple) and len(res) == 2:
                display, spoken = res
            else:
                display = spoken = str(res)

            results.append({
                "segment": segment,
                "intent": intent,
                "entity": entity,
                "status": "ok",
                "display": display,
                "spoken": spoken,
            })

    return {**state, "results": results}

_VERB_PHRASES = {
    "open_app":       ("opened",         False),  # take entity list, no extra suffix
    "close_app":      ("closed",         False),
    "delete_file":    ("deleted",        False),
    "restore_file":   ("restored",       False),
    "complete_task":  ("completed",      False),
    "update_task":    ("updated",        False),
    "add_task":       ("added",          True),   # suffix: "to your tasks"
    "list_tasks":     ("here are your tasks", False),
    "shutdown":       ("shut down your computer", False),
    "restart":        ("restarted your computer", False),
    "get_news":       ("here's your news", False),
    "refresh_apps":   ("rescanned your start menu", False),
    "schedule_task":  ("scheduled a reminder for",  False),
    "list_reminders": ("here are your reminders",   False),
    "cancel_reminder": ("cancelled reminder",       False),
    "greeting_brief": ("gave you the day brief",    False),
    "set_preference": ("saved that preference",     False),
    "recap_session":  ("recapped the last session", False),
    "small_talk_greeting":  ("greeted",            False),
    "small_talk_wellbeing": ("checked in",         False),
    "small_talk_gratitude": ("said you're welcome", False),
    "small_talk_humor":     ("told a joke",        False),
    "small_talk_banter":    ("bantered",           False),
    "small_talk_farewell":  ("said goodbye",       False),
    # NOTE: small_talk_* entries above are kept for completeness but
    # never actually invoked — the aggregator special-cases
    # small_talk_* to use the handler's spoken text directly (see
    # _node_aggregate_response), since the witty bank line IS the
    # response rather than a verb+entity synthesis.
}

# Present-tense forms for failure clauses ("I couldn't <verb> <entity>").
_PRESENT_VERB = {
    "open_app":      "open",
    "close_app":     "close",
    "delete_file":   "delete",
    "restore_file":  "restore",
    "complete_task": "complete",
    "update_task":   "update",
    "add_task":      "add",
    "list_tasks":    "list",
    "shutdown":      "shut down",
    "restart":       "restart",
    "get_news":      "get",
    "refresh_apps":  "rescan",
    "schedule_task": "schedule",
    "list_reminders": "list reminders",
    "cancel_reminder": "cancel that reminder",
    "greeting_brief": "give the day brief",
    "set_preference": "save that preference",
    "recap_session":  "recap the last session",
    "small_talk_greeting":  "greet you",
    "small_talk_wellbeing": "check in",
    "small_talk_gratitude": "say you're welcome",
    "small_talk_humor":     "tell a joke",
    "small_talk_banter":    "banter",
    "small_talk_farewell":  "say goodbye",
}


def _intent_verb(intent: str) -> str:
    """Return the past-tense verb associated with an intent.

    Falls back to the human-readable intent name (e.g. "delete file")
    when no mapping exists.
    """
    if intent in _VERB_PHRASES:
        return _VERB_PHRASES[intent][0]
    return intent.replace("_", " ")


def _format_entities(intent: str, entities: list[str]) -> str:
    """Render a list of entities for a single intent group."""
    # Treat empty strings as "this intent has no entity to format"
    # (e.g. shutdown). Handled separately by the caller.
    cleaned = [e for e in entities if e]
    return _join_list(cleaned)


def _join_list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _render_success_clause(intent: str, entities: list[str]) -> str:
    """Render a single intent group as a phrase like 'opened chrome and spotify'."""
    if intent == "add_task":
        quoted = [f"'{e}'" for e in entities if e]
        joined = _join_list(quoted) if quoted else ""
        if not joined:
            return "added a task"
        return f"added {joined} to your tasks"

    if intent == "schedule_task":
        # Entity for schedule_task is the original utterance (the
        # handler parses the date out of it). Use the description
        # text only — strip "remind me to" filler — so the spoken
        # line is short.
        quoted = [f"'{e}'" for e in entities if e]
        joined = _join_list(quoted) if quoted else ""
        if not joined:
            return "scheduled a reminder"
        return f"scheduled {joined} as a reminder"

    if intent == "cancel_reminder":
        if not entities or entities == [""]:
            return "cancelled a reminder"
        return f"cancelled {_join_list(entities)}"

    if intent == "list_reminders":
        return "listed your reminders"

    if intent == "complete_task":
        # complete_task works on a single task at a time (number or
        # description). With multiple entities we just enumerate.
        if not entities or entities == [""]:
            return "completed a task"
        return f"completed {_join_list(entities)}"

    if intent == "update_task":
        # update_task operates on a single task. The entity is the
        # "<id> to <new description>" payload from the user's voice
        # command — we don't want to read the connector word aloud.
        if not entities or entities == [""]:
            return "updated a task"
        # Strip the leading connector words ("to", "with") for
        # cleaner spoken phrasing.
        ent = entities[0]
        import re as _re
        cleaned = _re.sub(
            r"^(?:\d+\s+)?(?:to|with|into|as)\s+",
            "", ent, flags=_re.IGNORECASE,
        ).strip()
        # Pull out the task id if present for the spoken phrase.
        m = _re.match(r"^(\d+)\b", ent.strip())
        if m:
            return f"updated task {m.group(1)} to {cleaned}"
        return f"updated task to {cleaned}"

    if intent == "list_tasks":
        return "listed your tasks"

    if intent == "shutdown":
        return "shut down your computer"

    if intent == "restart":
        return "restarted your computer"

    if intent == "get_news":
        return "fetched the news"

    if intent == "refresh_apps":
        return "rescanned your start menu"

    # Generic case: <past-tense verb> <entities>
    verb, _takes_suffix = _VERB_PHRASES.get(intent, (intent, False))
    if not entities or entities == [""]:
        return verb
    return f"{verb} {_join_list(entities)}"


def _render_failure_clause(result: dict) -> str:
    intent = result.get("intent") or "do that"
    entity = result.get("entity") or ""
    verb = _PRESENT_VERB.get(intent, intent.replace("_", " "))

    if entity:
        return f"I couldn't {verb} {entity}"
    return f"I couldn't {verb}"


def _node_aggregate_response(state: MultiCommandState) -> MultiCommandState:
    results = state.get("results", []) or []

    if not results:
        return {
            **state,
            "display": "I couldn't do anything with that request.",
            "spoken": "I couldn't do anything with that request",
        }

    successes = [r for r in results if r.get("status") == "ok"]
    failures = [r for r in results if r.get("status") != "ok"]

    # Display text: one line per result, easy to read on screen.
    # Use ASCII status markers so the output prints safely on any
    # console encoding (Windows cmd.exe defaults to a non-UTF-8 code
    # page, where Unicode symbols like "✓" raise UnicodeEncodeError).
    display_lines: list[str] = []
    for r in results:
        icon = {"ok": "[OK]", "failed": "[ERR]", "skipped": "[SKIP]"}.get(
            r.get("status"), "[--]")
        display_lines.append(f"{icon} {r.get('display', '')}")
    display_text = "\n".join(display_lines)

    # Spoken text: group successes by intent.
    # Each entry is (phrase, is_small_talk) — small_talk phrases have
    # already been capitalized + punctuated by the handler's bank
    # line, so the post-processing step below must skip capitalize()
    # for them (otherwise "Happy to help. Truly." becomes "happy to
    # help. truly.").
    success_phrases: list[tuple[str, bool]] = []
    if successes:
        # Preserve original order of first appearance.
        seen: list[str] = []
        groups: dict[str, list[dict]] = {}
        for r in successes:
            intent = r.get("intent") or ""
            if intent not in groups:
                groups[intent] = []
                seen.append(intent)
            groups[intent].append(r)
        for intent in seen:
            entities = [r.get("entity", "") for r in groups[intent]]
            # Small-talk intents don't synthesize a verb+entity phrase.
            # The handler's "spoken" field IS the response (a randomly
            # chosen bank line), so render it directly. For multiple
            # bank lines, separate with em-dashes — a comma reads
            # weirdly between unrelated witty one-liners ("Hey. and
            # Of course."), and a connector word ("and") sounds
            # off when each line is already a self-contained quip.
            if intent.startswith("small_talk_"):
                bank_lines = [r.get("spoken", "") for r in groups[intent]
                              if r.get("spoken")]
                if bank_lines:
                    if len(bank_lines) == 1:
                        success_phrases.append((bank_lines[0], True))
                    else:
                        success_phrases.append((" — ".join(bank_lines), True))
                continue
            success_phrases.append(
                (_render_success_clause(intent, entities), False),
            )

    if not success_phrases and not failures:
        spoken = "I couldn't do anything with that request."
        return {**state, "display": display_text, "spoken": spoken}

    # Join success phrases naturally. We have to keep the small_talk
    # marker attached to each phrase so post-processing can skip
    # capitalize() on the ones that are already capitalized.
    if not success_phrases:
        spoken_core = ""
    elif len(success_phrases) == 1:
        phrase, is_st = success_phrases[0]
        # Single non-small_talk phrase: _render_success_clause returns
        # lowercase ("opened chrome"), so capitalize to keep the
        # sentence-shape consistent with the multi-phrase path.
        spoken_core = phrase if is_st else phrase.capitalize()
    elif len(success_phrases) == 2:
        # If the leading phrase is from _render_success_clause
        # (non-small-talk), it returns lowercase ("opened chrome") —
        # capitalize it. Bank lines are already capitalized.
        first_phrase, first_is_st = success_phrases[0]
        if first_is_st:
            first_phrase = first_phrase  # already capitalized
        else:
            first_phrase = first_phrase.capitalize()
        spoken_core = f"{first_phrase} and {success_phrases[1][0]}"
    else:
        first_phrase, first_is_st = success_phrases[0]
        if not first_is_st:
            first_phrase = first_phrase.capitalize()
        rest = ", ".join(p[0] for p in success_phrases[1:-1]) \
            + f", and {success_phrases[-1][0]}"
        spoken_core = f"{first_phrase}, {rest}"

    # Failure phrasing rule: only mention failures if there are any.
    if failures:
        if spoken_core:
            failure_phrases = [_render_failure_clause(r) for r in failures]
            failure_phrase = _join_list(failure_phrases)
            # Capitalize leading small_talk bank line if needed for the
            # "but X" clause's grammar — but bank lines already start
            # with a capital, so we can skip that and just add the
            # ", but ..." tail. (No need to capitalize when the first
            # segment is small_talk; the bank line is already correct.)
            if spoken_core and spoken_core[0].islower():
                spoken = f"{spoken_core.capitalize()}, but {failure_phrase}."
            else:
                spoken = f"{spoken_core}, but {failure_phrase}."
        else:
            failure_phrases = [_render_failure_clause(r) for r in failures]
            failure_phrase = _join_list(failure_phrases)
            spoken = f"{failure_phrase.capitalize()}."
    else:
        # Small-talk bank lines are already capitalized + punctuated.
        # For pure-small_talk output, skip capitalize()+trailing-".".
        # Otherwise: the join logic above already capitalized the
        # leading phrase (when needed); just add a trailing period if
        # the output doesn't already end with one.
        only_small_talk = (
            successes and all(
                (r.get("intent") or "").startswith("small_talk_")
                for r in successes
            )
        )
        if only_small_talk:
            spoken = spoken_core
        elif spoken_core and not spoken_core.endswith("."):
            spoken = f"{spoken_core}."
        else:
            spoken = spoken_core

    return {**state, "display": display_text, "spoken": spoken}


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------


_GRAPH = None


def build_multi_command_graph():
    """Build (once) and cache the LangGraph workflow."""
    global _GRAPH
    if _GRAPH is not None:
        return _GRAPH

    graph = StateGraph(MultiCommandState)

    graph.add_node("split_commands",     _node_split_commands)
    graph.add_node("classify_each",      _node_classify_each)
    graph.add_node("execute_each",       _node_execute_each)
    graph.add_node("aggregate_response", _node_aggregate_response)

    graph.add_edge(START,                "split_commands")
    graph.add_edge("split_commands",     "classify_each")
    graph.add_edge("classify_each",      "execute_each")
    graph.add_edge("execute_each",       "aggregate_response")
    graph.add_edge("aggregate_response", END)

    _GRAPH = graph.compile()
    return _GRAPH


__all__ = [
    "MultiCommandState",
    "build_multi_command_graph",
]
