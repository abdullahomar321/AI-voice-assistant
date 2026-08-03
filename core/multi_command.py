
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
    "add_task":       ("added",          True),   # suffix: "to your tasks"
    "list_tasks":     ("here are your tasks", False),
    "shutdown":       ("shut down your computer", False),
    "restart":        ("restarted your computer", False),
    "get_news":       ("here's your news", False),
    "refresh_apps":   ("rescanned your start menu", False),
}

# Present-tense forms for failure clauses ("I couldn't <verb> <entity>").
_PRESENT_VERB = {
    "open_app":      "open",
    "close_app":     "close",
    "delete_file":   "delete",
    "restore_file":  "restore",
    "complete_task": "complete",
    "add_task":      "add",
    "list_tasks":    "list",
    "shutdown":      "shut down",
    "restart":       "restart",
    "get_news":      "get",
    "refresh_apps":  "rescan",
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

    if intent == "complete_task":
        # complete_task works on a single task at a time (number or
        # description). With multiple entities we just enumerate.
        if not entities or entities == [""]:
            return "completed a task"
        return f"completed {_join_list(entities)}"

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
    display_lines: list[str] = []
    for r in results:
        icon = {"ok": "✓", "failed": "✗", "skipped": "·"}.get(
            r.get("status"), "·")
        display_lines.append(f"{icon} {r.get('display', '')}")
    display_text = "\n".join(display_lines)

    # Spoken text: group successes by intent.
    success_phrases: list[str] = []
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
            success_phrases.append(_render_success_clause(intent, entities))

    if not success_phrases and not failures:
        spoken = "I couldn't do anything with that request."
        return {**state, "display": display_text, "spoken": spoken}

    # Join success phrases naturally.
    if not success_phrases:
        spoken_core = ""
    elif len(success_phrases) == 1:
        spoken_core = success_phrases[0]
    elif len(success_phrases) == 2:
        spoken_core = f"{success_phrases[0]} and {success_phrases[1]}"
    else:
        spoken_core = ", ".join(success_phrases[:-1]) + f", and {success_phrases[-1]}"

    # Failure phrasing rule: only mention failures if there are any.
    if failures:
        if spoken_core:
            failure_phrases = [_render_failure_clause(r) for r in failures]
            failure_phrase = _join_list(failure_phrases)
            spoken = f"{spoken_core.capitalize()}, but {failure_phrase}."
        else:
            failure_phrases = [_render_failure_clause(r) for r in failures]
            failure_phrase = _join_list(failure_phrases)
            spoken = f"{failure_phrase.capitalize()}."
    else:
        spoken = f"{spoken_core.capitalize()}."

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
