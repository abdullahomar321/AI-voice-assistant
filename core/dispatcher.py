from actions import system_actions, file_manager, tasks, news, app_discovery
from actions import scheduler_actions
from core.handlers import (
    handle_small_talk_greeting,
    handle_small_talk_wellbeing,
    handle_small_talk_gratitude,
    handle_small_talk_humor,
    handle_small_talk_banter,
    handle_small_talk_farewell,
)
from intents.preprocessing import clean_transcript
from core.splitter import split_commands
from core.multi_command import build_multi_command_graph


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


def _handle_update_task(entity: str) -> tuple[str, str]:
    return tasks.update_task(entity)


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
    "update_task": _handle_update_task,
    "delete_file": _handle_delete_file,
    "restore_file": _handle_restore_file,
    "get_news": _handle_get_news,
    "refresh_apps": _handle_refresh_apps,
    "schedule_task": scheduler_actions.schedule_task,
    "list_reminders": scheduler_actions.list_reminders,
    "cancel_reminder": scheduler_actions.cancel_reminder,
    "greeting_brief": scheduler_actions.greeting_brief,
    "set_preference": scheduler_actions.set_preference,
    "recap_session": scheduler_actions.recap_session,
    "small_talk_greeting":  handle_small_talk_greeting,
    "small_talk_wellbeing": handle_small_talk_wellbeing,
    "small_talk_gratitude": handle_small_talk_gratitude,
    "small_talk_humor":     handle_small_talk_humor,
    "small_talk_banter":    handle_small_talk_banter,
    "small_talk_farewell":  handle_small_talk_farewell,
}


def handle(command: str) -> tuple[str, str]:
    """Dispatch a single user utterance through the multi-command graph.

    Every input goes through the same LangGraph workflow, regardless of
    whether it contains one command or many. The graph's classify_each
    node calls split_entities() on each segment, so a single segment
    that contains multiple entities for the same intent (e.g. "open
    chrome and spotify" -> one segment, two apps) is handled correctly
    by the same path as a truly multi-command utterance.

    The previous "single-command fast path" looked like an optimization
    but it actually delegated directly to the handler with the raw
    entity string, bypassing split_entities. That meant "open chrome
    and spotify" tried to open an app literally named "chrome and
    spotify" and failed. Routing everything through the graph
    eliminates that duplication and keeps a single source of truth.
    """
    cleaned_command = clean_transcript(command)

    if not cleaned_command:
        msg = "I didn't catch that. Could you say it again?"
        return (msg, msg)

    segments = split_commands(cleaned_command) or [cleaned_command]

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
