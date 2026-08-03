from actions import system_actions, file_manager, tasks, news, app_discovery
from intents.intent_classifier import IntentClassifier
from intents.entity_extractor import extract_entity
from intents.preprocessing import clean_transcript
from core.splitter import split_commands
from core.multi_command import build_multi_command_graph

_classifier = IntentClassifier()


def _handle_open_app(entity: str) -> tuple[str, str]:
    return system_actions.open_app(entity)


def _handle_shutdown(entity: str) -> tuple[str, str]:
    return system_actions.shutdown()


def _handle_restart(entity: str) -> tuple[str, str]:
    return system_actions.restart()


def _handle_add_task(entity: str) -> tuple[str, str]:
    return tasks.add_task(entity)


def _handle_list_tasks(entity: str) -> tuple[str, str]:
    return tasks.list_tasks()


def _handle_complete_task(entity: str) -> tuple[str, str]:
    return tasks.complete_task(entity)


def _handle_delete_file(entity: str) -> tuple[str, str]:
    return file_manager.delete_file(entity)


def _handle_restore_file(entity: str) -> tuple[str, str]:
    return file_manager.restore_file(entity)


def _handle_get_news(entity: str) -> tuple[str, str]:
    return news.get_headlines()


def _handle_refresh_apps(entity: str) -> tuple[str, str]:
    apps = app_discovery.build_and_cache_app_map()
    msg = f"Rescanned Start Menu, found {len(apps)} apps."
    return (msg, msg)


def _handle_close_app(entity: str) -> tuple[str, str]:
    return system_actions.close_app(entity)


# The one small piece of "routing" left — maps intent name -> handler.
# This is what replaced the old if/elif chain.
INTENT_HANDLERS = {
    "open_app": _handle_open_app,
    "close_app": _handle_close_app,
    "shutdown": _handle_shutdown,
    "restart": _handle_restart,
    "add_task": _handle_add_task,
    "list_tasks": _handle_list_tasks,
    "complete_task": _handle_complete_task,
    "delete_file": _handle_delete_file,
    "restore_file": _handle_restore_file,
    "get_news": _handle_get_news,
    "refresh_apps": _handle_refresh_apps,
}


def handle(command: str) -> tuple[str, str]:
    cleaned_command = clean_transcript(command)

    if not cleaned_command:
        msg = "I didn't catch that. Could you say it again?"
        return (msg, msg)

    # Decide: is this a multi-command utterance or a single command?
    # The splitter uses a classify-first-then-split strategy, so a
    # sentence like "open chrome and spotify" returns ONE segment
    # (single intent, two objects), while "open chrome and add task buy
    # milk" returns TWO segments.
    segments = split_commands(cleaned_command)

    if len(segments) > 1:
        # Multi-command path: route through the LangGraph workflow.
        # The graph will classify each segment, run each handler, and
        # produce a single natural-sounding spoken summary.
        graph = build_multi_command_graph()
        state = graph.invoke({
            "raw_text": cleaned_command,
            "segments": segments,
            "classified": [],
            "results": [],
            "display": "",
            "spoken": "",
        })
        return (state["display"], state["spoken"])

    # Fast path: single command, original logic unchanged.
    intent, confidence = _classifier.classify(cleaned_command)

    if intent is None:
        msg = f"I'm not sure what you mean by '{command}'. Could you rephrase that?"
        return (msg, msg)

    entity = extract_entity(cleaned_command, intent)

    handler = INTENT_HANDLERS.get(intent)
    if handler is None:
        msg = f"I recognized the intent '{intent}' but don't have a handler wired up for it yet."
        return (msg, msg)

    res = handler(entity)
    if isinstance(res, tuple):
        return res
    return (res, res)
