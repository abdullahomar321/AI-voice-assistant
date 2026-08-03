"""
Tests for the multi-command LangGraph workflow.

We focus on:
  - the splitter's ambiguity logic (single intent + multiple objects
    vs. multiple commands)
  - the aggregator's natural-language phrasing
  - end-to-end behavior using monkey-patched handlers so we never
    actually open apps, write tasks, or delete files.

Run with:  python -m unittest tests.test_multi_command -v
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

# Make the project importable regardless of how the runner is invoked.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core import multi_command  # noqa: E402
from core.multi_command import (  # noqa: E402
    _join_list,
    _node_aggregate_response,
    _render_failure_clause,
    _render_success_clause,
    build_multi_command_graph,
)
from core import splitter  # noqa: E402


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_fake_handlers():
    """Build a fake INTENT_HANDLERS map whose entries record every call.

    Returns (fake_handlers_dict, call_log_dict).
    """
    call_log: dict[str, list[str]] = {}

    def make_handler(intent: str, ok_return):
        def _handler(entity: str):
            call_log.setdefault(intent, []).append(entity)
            return ok_return
        return _handler

    fake_returns = {
        "open_app":       ("Opening chrome.", "Opening chrome"),
        "close_app":      ("Closed chrome.", "Closed chrome"),
        "add_task":       ("Added task #1: buy milk", "Added task number 1"),
        "list_tasks":     ("Your tasks:\n1. buy milk", "You have 1 task"),
        "complete_task":  ("Marked #1 done.", "Marked task 1 done"),
        "delete_file":    ("Moved report.docx to trash.", "Moved report.docx"),
        "restore_file":   ("Restored report.docx.", "Restored report.docx"),
        "shutdown":       ("Shutting down.", "Shutting down"),
        "restart":        ("Restarting.", "Restarting"),
        "get_news":       ("BBC: ...", "Here is the news"),
        "refresh_apps":   ("Rescanned, found 50 apps.", "Rescanned apps"),
    }

    fake_map = {intent: make_handler(intent, ret)
                for intent, ret in fake_returns.items()}
    return fake_map, call_log


def _patch_handlers(fake_map):
    """Patch INTENT_HANDLERS at the dispatcher module level.

    multi_command.get_intent_handlers() reads from the dispatcher module
    on first call, so patching dispatcher.INTENT_HANDLERS is enough to
    redirect execute_each without altering multi_command itself. The
    returned object is a context manager that also resets the lazy
    cache so the freshly-patched value is picked up.
    """
    import core.dispatcher as dispatcher_mod

    class _HandlersPatcher:
        def __enter__(self_inner):
            self_inner._p = patch.object(
                dispatcher_mod, "INTENT_HANDLERS", fake_map)
            self_inner._p.__enter__()
            multi_command._dispatcher_handlers = None
            return self_inner

        def __exit__(self_inner, *exc):
            self_inner._p.__exit__(*exc)

    return _HandlersPatcher()


# ---------------------------------------------------------------------------
# Splitter tests
# ---------------------------------------------------------------------------


class SplitterTests(unittest.TestCase):

    def test_open_two_apps_one_intent(self):
        """'open chrome and spotify' should stay ONE segment."""
        segments = splitter.split_commands("open chrome and spotify")
        self.assertEqual(segments, ["open chrome and spotify"])

    def test_add_task_two_tasks_one_intent(self):
        """'add task buy milk and call the dentist' -> one segment."""
        segments = splitter.split_commands(
            "add task buy milk and call the dentist")
        self.assertEqual(segments,
                         ["add task buy milk and call the dentist"])

    def test_two_distinct_commands(self):
        """'open chrome and add task buy milk' should split into TWO."""
        segments = splitter.split_commands(
            "open chrome and add task buy milk")
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].lower(), "open chrome")
        self.assertEqual(segments[1].lower(), "add task buy milk")

    def test_delete_two_files_one_intent(self):
        """'delete report.docx and notes.txt' -> one segment."""
        segments = splitter.split_commands("delete report.docx and notes.txt")
        self.assertEqual(segments,
                         ["delete report.docx and notes.txt"])

    def test_then_conjunction_splits(self):
        """'open chrome, then open spotify' should split into two."""
        segments = splitter.split_commands("open chrome, then open spotify")
        self.assertEqual(len(segments), 2)

    def test_empty_input(self):
        self.assertEqual(splitter.split_commands(""), [])
        self.assertEqual(splitter.split_commands("   "), [])


# ---------------------------------------------------------------------------
# split_entities tests
# ---------------------------------------------------------------------------


class SplitEntitiesTests(unittest.TestCase):

    def test_open_app_and(self):
        self.assertEqual(
            splitter.split_entities("chrome and spotify", "open_app"),
            ["chrome", "spotify"])

    def test_open_app_comma(self):
        self.assertEqual(
            splitter.split_entities("chrome, spotify, slack", "open_app"),
            ["chrome", "spotify", "slack"])

    def test_single_entity(self):
        self.assertEqual(
            splitter.split_entities("chrome", "open_app"), ["chrome"])

    def test_phrase_kept_whole(self):
        self.assertEqual(
            splitter.split_entities(
                "buy milk and call the dentist", "add_task"),
            ["buy milk", "call the dentist"])

    def test_non_multi_intent(self):
        self.assertEqual(
            splitter.split_entities("", "list_tasks"), [])


# ---------------------------------------------------------------------------
# Aggregator phrasing tests
# ---------------------------------------------------------------------------


class AggregatorPhrasingTests(unittest.TestCase):

    def test_join_list_one(self):
        self.assertEqual(_join_list(["chrome"]), "chrome")

    def test_join_list_two(self):
        self.assertEqual(_join_list(["chrome", "spotify"]),
                         "chrome and spotify")

    def test_join_list_three(self):
        self.assertEqual(_join_list(["chrome", "spotify", "slack"]),
                         "chrome, spotify, and slack")

    def test_render_open_one(self):
        self.assertEqual(_render_success_clause("open_app", ["chrome"]),
                         "opened chrome")

    def test_render_open_two(self):
        self.assertEqual(
            _render_success_clause("open_app", ["chrome", "spotify"]),
            "opened chrome and spotify")

    def test_render_open_three(self):
        self.assertEqual(
            _render_success_clause(
                "open_app", ["chrome", "spotify", "slack"]),
            "opened chrome, spotify, and slack")

    def test_render_add_task_two(self):
        self.assertEqual(
            _render_success_clause(
                "add_task", ["buy milk", "call the dentist"]),
            "added 'buy milk' and 'call the dentist' to your tasks")

    def test_render_shutdown(self):
        self.assertEqual(_render_success_clause("shutdown", [""]),
                         "shut down your computer")

    def test_render_failure_clause_with_entity(self):
        out = _render_failure_clause({
            "intent": "delete_file", "entity": "notes.txt",
            "spoken": "I can't find that file"})
        self.assertIn("notes.txt", out)
        # Should use present-tense verb ("delete"), not the raw intent name.
        self.assertIn("delete", out)
        self.assertNotIn("delete_file", out)
        self.assertNotIn("delete file", out)


# ---------------------------------------------------------------------------
# aggregate_response node tests
# ---------------------------------------------------------------------------


class AggregateNodeTests(unittest.TestCase):

    def test_two_open_apps(self):
        state = {"results": [
            {"intent": "open_app", "entity": "chrome",  "status": "ok",
             "display": "Opening chrome.",  "spoken": "Opening chrome"},
            {"intent": "open_app", "entity": "spotify", "status": "ok",
             "display": "Opening spotify.", "spoken": "Opening spotify"},
        ]}
        out = _node_aggregate_response(state)
        self.assertEqual(out["spoken"], "Opened chrome and spotify.")
        self.assertIn("Opening chrome", out["display"])
        self.assertIn("Opening spotify", out["display"])

    def test_open_and_add_task(self):
        state = {"results": [
            {"intent": "open_app", "entity": "chrome", "status": "ok",
             "display": "Opening chrome.", "spoken": "Opening chrome"},
            {"intent": "add_task", "entity": "buy milk", "status": "ok",
             "display": "Added task #1: buy milk",
             "spoken": "Added task number 1"},
        ]}
        out = _node_aggregate_response(state)
        spoken = out["spoken"]
        self.assertTrue(spoken.startswith("Opened chrome"), spoken)
        self.assertIn("added 'buy milk' to your tasks", spoken)
        self.assertTrue(spoken.endswith("."))

    def test_partial_failure(self):
        state = {"results": [
            {"intent": "delete_file", "entity": "report.docx", "status": "ok",
             "display": "Moved report.docx to trash.",
             "spoken": "Moved report.docx"},
            {"intent": "delete_file", "entity": "notes.txt",  "status": "failed",
             "display": "Can't find notes.txt.",
             "spoken": "Can't find that file"},
        ]}
        out = _node_aggregate_response(state)
        spoken = out["spoken"]
        self.assertIn("report.docx", spoken)
        self.assertIn("but", spoken)
        self.assertIn("notes.txt", spoken)
        # Failure clause uses present-tense verb ("delete"), not the
        # raw intent name.
        self.assertIn("I couldn't delete notes.txt", spoken)

    def test_all_failed(self):
        state = {"results": [
            {"intent": "delete_file", "entity": "notes.txt", "status": "failed",
             "display": "Can't find notes.txt.",
             "spoken": "Can't find that file"},
        ]}
        out = _node_aggregate_response(state)
        spoken = out["spoken"]
        self.assertIn("notes.txt", spoken)
        self.assertTrue(spoken.endswith("."))

    def test_empty(self):
        out = _node_aggregate_response({"results": []})
        self.assertTrue(out["spoken"])
        self.assertTrue(out["display"])


# ---------------------------------------------------------------------------
# End-to-end graph tests with fake handlers
# ---------------------------------------------------------------------------


class GraphEndToEndTests(unittest.TestCase):

    def test_open_two_apps(self):
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            graph = build_multi_command_graph()
            state = graph.invoke({
                "raw_text": "open chrome and spotify",
                "segments": ["open chrome and spotify"],
                "classified": [], "results": [],
                "display": "", "spoken": "",
            })
            self.assertEqual(state["spoken"], "Opened chrome and spotify.")
            self.assertEqual(log["open_app"], ["chrome", "spotify"])

    def test_add_task_two_tasks(self):
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            graph = build_multi_command_graph()
            state = graph.invoke({
                "raw_text": "add task buy milk and call the dentist",
                "segments": ["add task buy milk and call the dentist"],
                "classified": [], "results": [],
                "display": "", "spoken": "",
            })
            spoken = state["spoken"].lower()
            self.assertIn("added 'buy milk'", spoken)
            self.assertIn("call the dentist", spoken)
            self.assertEqual(log["add_task"],
                             ["buy milk", "call the dentist"])

    def test_two_distinct_commands(self):
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            graph = build_multi_command_graph()
            state = graph.invoke({
                "raw_text": "open chrome and add task buy milk",
                "segments": ["open chrome", "add task buy milk"],
                "classified": [], "results": [],
                "display": "", "spoken": "",
            })
            spoken = state["spoken"]
            self.assertIn("Opened chrome", spoken)
            self.assertIn("added 'buy milk' to your tasks", spoken)
            self.assertEqual(log.get("open_app"), ["chrome"])
            self.assertEqual(log.get("add_task"), ["buy milk"])

    def test_delete_two_files(self):
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            graph = build_multi_command_graph()
            state = graph.invoke({
                "raw_text": "delete report.docx and notes.txt",
                "segments": ["delete report.docx and notes.txt"],
                "classified": [], "results": [],
                "display": "", "spoken": "",
            })
            self.assertEqual(state["spoken"],
                             "Deleted report.docx and notes.txt.")
            self.assertEqual(log["delete_file"], ["report.docx", "notes.txt"])

    def test_partial_failure(self):
        """When one entity fails inside a single intent, the spoken
        response mentions the success and trails with 'but I couldn't ...'."""
        fake_map, log = _make_fake_handlers()

        def flaky_delete_file(entity: str):
            log.setdefault("delete_file", []).append(entity)
            if entity == "notes.txt":
                raise FileNotFoundError(f"notes.txt does not exist")
            return ("Moved report.docx to trash.", "Moved report.docx")

        fake_map["delete_file"] = flaky_delete_file
        with _patch_handlers(fake_map):
            graph = build_multi_command_graph()
            state = graph.invoke({
                "raw_text": "delete report.docx and notes.txt",
                "segments": ["delete report.docx and notes.txt"],
                "classified": [], "results": [],
                "display": "", "spoken": "",
            })
            spoken = state["spoken"]
            self.assertIn("report.docx", spoken)
            self.assertIn("notes.txt", spoken)
            self.assertIn("but", spoken)


# ---------------------------------------------------------------------------
# Dispatcher routing tests
# ---------------------------------------------------------------------------


class DispatcherRoutingTests(unittest.TestCase):

    def test_routes_to_graph_when_multi(self):
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            from core.dispatcher import handle
            display, spoken = handle("open chrome and add task buy milk")
            self.assertTrue(spoken.endswith("."))
            self.assertIn("Opened chrome", spoken)
            self.assertIn("added 'buy milk'", spoken)
            self.assertEqual(log.get("open_app"), ["chrome"])
            self.assertEqual(log.get("add_task"), ["buy milk"])

    def test_fast_path_unchanged(self):
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            from core.dispatcher import handle
            display, spoken = handle("open chrome")
            # The handler's raw tuple is returned untouched on the
            # fast path — no graph post-processing.
            self.assertEqual(spoken, "Opening chrome")
            self.assertEqual(display, "Opening chrome.")
            self.assertEqual(log["open_app"], ["chrome"])


if __name__ == "__main__":
    unittest.main()
