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
        "schedule_task":  ("Scheduled reminder.", "Reminder set"),
        "list_reminders": ("Your reminders:\n#1 [...]", "You have reminders"),
        "cancel_reminder":("Cancelled reminder.", "Reminder cancelled"),
        "greeting_brief": ("Good morning.\nSaturday ...", "Good morning"),
        "set_preference": ("Saved preference.", "Saved"),
        "recap_session":  ("Recent exchanges:\n...", "Recapped"),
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
        """'add task buy milk and call the dentist' stays ONE segment.

        The command-level splitter is conservative: 'call' is NOT in its
        verb-lookahead, so 'and call the dentist' is treated as the
        second object of one task rather than a new top-level command.
        The carve-out into two tasks happens in split_entities via the
        verb-led safeguard (which DOES recognize 'call' as a verb).

        Rationale: routing 'and call the dentist' to a new top-level
        command was confusing — the user said 'add task X and call Y',
        not 'add task X' and then 'call Y'. Keeping it as one add_task
        with a verb-led carve-out preserves the user's grouping.
        """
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

    def test_add_task_noun_led_and_kept_whole(self):
        """'buy bread and milk' must NOT split: 'milk' is noun-led, so
        'and' is joining two objects of one verb. This was a regression
        in the naive splitter and is the case that motivated the
        verb-led safeguard for add_task."""
        self.assertEqual(
            splitter.split_entities("buy bread and milk", "add_task"),
            ["buy bread and milk"])

    def test_add_task_three_objects_one_verb(self):
        """'pick up eggs and milk and bread' -> one task. 'milk' and
        'bread' are both noun-led, neither 'and' is a real split."""
        self.assertEqual(
            splitter.split_entities(
                "pick up eggs and milk and bread", "add_task"),
            ["pick up eggs and milk and bread"])

    def test_add_task_two_verb_led_tasks(self):
        """'buy milk and call the dentist' -> two tasks. 'call' is
        verb-led, so 'and' starts a new clause. This was already
        working in the naive splitter; the new safeguard must not
        regress it."""
        self.assertEqual(
            splitter.split_entities(
                "buy milk and call the dentist", "add_task"),
            ["buy milk", "call the dentist"])

    def test_add_task_mixed_keeps_first_split(self):
        """'buy bread and milk and call the dentist' -> ['buy bread and
        milk', 'call the dentist']. The first 'and' is noun-led (milk
        is glued onto the first task), the second 'and' is verb-led
        (call starts a new task)."""
        self.assertEqual(
            splitter.split_entities(
                "buy bread and milk and call the dentist", "add_task"),
            ["buy bread and milk", "call the dentist"])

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
        """End-to-end: 'add task buy milk and call the dentist' is ONE
        segment from the command-level splitter, but the verb-led
        safeguard in split_entities carves out two tasks. The
        aggregator then groups both add_task results into a single
        past-tense clause.
        """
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
            self.assertIn("'buy milk'", spoken)
            self.assertIn("'call the dentist'", spoken)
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

    def test_single_entity_routes_through_graph(self):
        """A true single-entity input ('open chrome') now flows through
        the same graph path as multi-command utterances. The handler
        is still called once with the single entity, and the
        aggregator wraps the raw handler tuple into a consistent
        past-tense spoken summary.
        """
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            from core.dispatcher import handle
            display, spoken = handle("open chrome")
            # Exactly one handler call, with the single entity.
            self.assertEqual(log["open_app"], ["chrome"])
            # The aggregator renders a single open_app as a past-tense
            # clause — same form as the multi-app case.
            self.assertEqual(spoken, "Opened chrome.")
            self.assertIn("[OK]", display)
            self.assertIn("Opening chrome", display)

    def test_single_segment_multi_entity_routes_through_graph(self):
        """REGRESSION: 'open chrome and spotify' is ONE segment but
        contains TWO entities. Before the unification, the single-
        command fast path called the handler once with the literal
        string 'chrome and spotify' as the app name, which failed.
        Routing through the graph makes split_entities() run for
        every segment, so two apps are opened correctly.
        """
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            from core.dispatcher import handle
            display, spoken = handle("open chrome and spotify")
            # Two handler calls, one per entity.
            self.assertEqual(log["open_app"], ["chrome", "spotify"])
            # Spoken output combines both into a single natural clause.
            self.assertEqual(spoken, "Opened chrome and spotify.")
            # Neither the literal string 'chrome and spotify' nor any
            # other entity was passed as a single-name lookup.
            self.assertNotIn("chrome and spotify", log["open_app"])

    def test_multi_command_reminders_split_into_two(self):
        """REGRESSION: 'remind me to pay bills and remind me to call mom'
        used to be hijacked by the 'remind me' prefix override into ONE
        add_task at confidence 1.0, silently collapsing two reminders
        into one. Now the prefix override skips multi-command inputs
        (those with conjunction boundaries), so the splitter gets first
        look and produces two schedule_task calls (one per segment).
        Both segments route to schedule_task now (since 'remind me to'
        was unified to schedule_task for due_at parsing), not add_task.
        """
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            from core.dispatcher import handle
            display, spoken = handle(
                "remind me to pay bills and remind me to call mom")
            # Two handler calls, one per segment. Each segment is a
            # separate schedule_task with its own description.
            self.assertEqual(len(log.get("schedule_task", [])), 2)
            # Neither call should have received the entire utterance
            # as a single entity.
            for entity in log["schedule_task"]:
                self.assertNotIn(" and ", entity)
            # Spoken output mentions both reminders.
            self.assertIn("pay bills", spoken)
            self.assertIn("call mom", spoken)
            # Display should have two [OK] status lines.
            self.assertEqual(display.count("[OK]"), 2)

    def test_single_reminder_still_uses_prefix_override(self):
        """The fix for multi-command hijacking must NOT regress the
        fast, confident prefix-override path for single reminders.
        A lone 'remind me to X' utterance should still match
        schedule_task at confidence 1.0 (no embedding lookup) — it
        used to route to add_task, but was unified to schedule_task
        so any embedded date ('tomorrow', 'in 3 weeks') flows into
        the due_at field rather than getting dropped into a plain
        task name.
        """
        from intents import intent_classifier
        ic = intent_classifier.IntentClassifier

        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            intent, conf = ic().classify("remind me to take the trash out")
        self.assertEqual(intent, "schedule_task")
        self.assertEqual(conf, 1.0)
        self.assertIn("Prefix override", buf.getvalue())

    def test_open_app_conjunction_uses_prefix_override(self):
        """A multi-command 'open X and Y' input SHOULD match the
        'open ' prefix override. Earlier this was gated behind the
        multi-command check, which made any time the user said
        'open X and Y' depend on the embedding classifier's similarity
        score — that score could fall below threshold when the
        trailing entity was poorly transcribed (e.g. 'vscode' -> '1
        node'). The user's explicit 'open' verb is a strong signal;
        let it fire. The multi-command graph still splits the input
        correctly via split_entities."""
        from intents import intent_classifier
        ic = intent_classifier.IntentClassifier

        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            intent, conf = ic().classify("open chrome and open spotify")
        # The prefix-override branch SHOULD have fired.
        self.assertEqual(intent, "open_app")
        self.assertEqual(conf, 1.0)
        self.assertIn("Prefix override", buf.getvalue())

    def test_open_app_with_conjunction_routes_through_dispatcher(self):
        """End-to-end: 'open vscode and command prompt' should open
        both apps. Earlier this failed because the prefix override
        was gated and the embedding classifier returned similarity
        0.43 (below threshold), causing the whole utterance to be
        rejected. Now the prefix override fires and split_entities
        splits into two app launches."""
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            from core.dispatcher import handle
            display, spoken = handle("open vscode and command prompt")
            # Both apps launched.
            self.assertEqual(log["open_app"],
                             ["vscode", "command prompt"])
            self.assertEqual(spoken,
                             "Opened vscode and command prompt.")
            self.assertEqual(display.count("[OK]"), 2)

    def test_natural_reminder_with_date_routes_to_schedule_task(self):
        """A natural-language reminder like 'next Friday I have to go
        to the doctor' contains a date but no 'remind me to' prefix.
        It must end up at schedule_task (either directly via the
        date-detected fallback, or via add_task which itself detects
        the date and routes to schedule_at — both are valid)."""
        from intents import intent_classifier
        ic = intent_classifier.IntentClassifier

        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            intent, conf = ic().classify(
                "next Friday I have to go to the doctor")
        # Either path is acceptable as long as the intent is one we
        # route to a reminder-creating handler.
        self.assertIn(intent, ("schedule_task", "add_task"))
        self.assertGreater(conf, 0.0)
        # The log should mention either the fallback or a match.
        log_output = buf.getvalue()
        self.assertTrue(
            "Date-detected fallback" in log_output
            or "-> schedule_task" in log_output
            or "-> add_task" in log_output,
            f"Expected date fallback or reminder intent in log, got: {log_output}",
        )

    def test_natural_reminder_passes_through_dispatcher(self):
        """End-to-end: 'next Friday I have to go to the doctor' should
        produce a reminder, not be rejected. It may route via
        schedule_task directly, or via add_task (which itself detects
        the date and routes to schedule_at). Either way, the spoken
        output should mention a reminder."""
        fake_map, log = _make_fake_handlers()
        with _patch_handlers(fake_map):
            from core.dispatcher import handle
            display, spoken = handle(
                "next Friday I have to go to the doctor")
            # Exactly one reminder-creating call. Both schedule_task
            # and add_task end up creating one reminder.
            reminder_calls = (len(log.get("schedule_task", []))
                              + len(log.get("add_task", [])))
            self.assertEqual(reminder_calls, 1)
            # Spoken output must NOT be the rejection message.
            self.assertNotIn("couldn't do that", spoken.lower())
            # Display should have one [OK] status line.
            self.assertIn("[OK]", display)


# ---------------------------------------------------------------------------
# Task list features: dates in display, dated add_task, update_task
# ---------------------------------------------------------------------------


class TaskFeaturesTests(unittest.TestCase):
    """The three task-list improvements from the latest request:

    1. list_tasks shows dates next to every task (date column).
    2. Two same-description tasks with different dates coexist as
       distinct entries (date-aware dedup via parse_due_date).
    3. update_task intent overwrites an existing task's description
       and optionally its due_at.
    """

    def setUp(self):
        """Use a temp TASKS_FILE so we don't pollute the user's real
        task list during tests."""
        import json
        import tempfile
        import shutil
        from config import TASKS_FILE

        self._tmpdir = tempfile.mkdtemp()
        self._real_TASKS_FILE = TASKS_FILE
        self._tmp_TASKS_FILE = os.path.join(self._tmpdir, "tasks.json")
        # Monkey-patch the config module so actions.tasks uses our temp file.
        import config as cfg
        cfg.TASKS_FILE = self._tmp_TASKS_FILE
        # actions.tasks imported the symbol at module load — patch there too.
        import actions.tasks as tasks_mod
        tasks_mod.TASKS_FILE = self._tmp_TASKS_FILE

        # Seed two distinct tasks: a plain one and a reminder.
        seed = [
            {"id": 1, "description": "go to the doctor",
             "done": False,
             "created_at": "2026-08-01T09:00:00",
             "due_at": None, "notified": False},
            {"id": 2, "description": "go to the doctor",
             "done": False,
             "created_at": "2026-08-01T09:00:00",
             "due_at": "2026-08-14T09:00:00", "notified": False},
            {"id": 3, "description": "buy milk",
             "done": False,
             "created_at": "2026-08-01T09:00:00",
             "due_at": None, "notified": False},
        ]
        with open(self._tmp_TASKS_FILE, "w") as f:
            json.dump(seed, f)

    def tearDown(self):
        import config as cfg
        cfg.TASKS_FILE = self._real_TASKS_FILE
        import actions.tasks as tasks_mod
        tasks_mod.TASKS_FILE = self._real_TASKS_FILE
        import shutil
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_list_tasks_shows_dates(self):
        """list_tasks should render a date column so reminders and
        plain tasks are visually distinguishable. Plain tasks show
        'no time' (same string the startup brief uses), reminders
        show the formatted due date."""
        from actions.tasks import list_tasks
        display, spoken = list_tasks()
        # The date column should be present. _format_due returns
        # "no time" for tasks without due_at — same string the
        # startup brief uses, so the two screens stay consistent.
        self.assertIn("no time", display)
        # The reminder's formatted date should appear (any weekday-like string).
        import re
        weekday_re = re.compile(r"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b")
        self.assertRegex(display, weekday_re)
        # The descriptions should still be present.
        self.assertIn("go to the doctor", display)
        self.assertIn("buy milk", display)
        # Spoken summary stays short — doesn't read dates aloud.
        self.assertIn("task", spoken.lower())
        # The two same-description tasks should both appear (the
        # date column is what distinguishes them visually).
        doctor_lines = [line for line in display.splitlines()
                        if "go to the doctor" in line]
        self.assertEqual(len(doctor_lines), 2,
                         f"Expected 2 'go to the doctor' rows, got "
                         f"{len(doctor_lines)}:\n{display}")

    def test_add_task_with_date_creates_reminder(self):
        """'add task go to the doctor on Friday' should create a
        reminder with due_at set, NOT a plain task — so the same
        description can coexist with a plain 'go to the doctor' task
        from setUp."""
        from actions.tasks import add_task, _load_tasks
        add_task("go to the doctor on Friday")
        tasks = _load_tasks()
        # We had 2 "go to the doctor" entries in setUp; this should
        # add a THIRD one (reminder, distinct due_at).
        doctor_tasks = [t for t in tasks
                        if t["description"].lower() == "go to the doctor"]
        self.assertEqual(len(doctor_tasks), 3,
                         f"Expected 3 'go to the doctor' tasks, got "
                         f"{len(doctor_tasks)}: {doctor_tasks}")
        # At least one of them should have a due_at set.
        with_due = [t for t in doctor_tasks if t.get("due_at")]
        self.assertEqual(len(with_due), 2,
                         f"Expected 2 reminders (seeded + new), got {len(with_due)}")
        # The new task must have its date set.
        new_task = with_due[-1]
        self.assertIsNotNone(new_task.get("due_at"))

    def test_update_task_changes_description(self):
        """'change task 3 to buy bread' should overwrite task #3's
        description."""
        from actions.tasks import update_task, _load_tasks
        display, spoken = update_task("3 to buy bread")
        self.assertIn("buy bread", display)
        # The task should now have the new description.
        tasks = _load_tasks()
        target = next(t for t in tasks if t["id"] == 3)
        self.assertEqual(target["description"], "buy bread")
        # And due_at should still be None (no date in the new description).
        self.assertIsNone(target.get("due_at"))

    def test_update_task_with_date_updates_due_at(self):
        """'change task 3 to submit report by Monday' should update
        both the description AND the due_at."""
        from actions.tasks import update_task, _load_tasks
        display, spoken = update_task("3 to submit report by Monday")
        self.assertIn("submit report", display)
        tasks = _load_tasks()
        target = next(t for t in tasks if t["id"] == 3)
        # The description should be stripped of the date phrase.
        self.assertEqual(target["description"], "submit report")
        # And due_at should now be set.
        self.assertIsNotNone(target.get("due_at"))

    def test_update_task_no_matching_id(self):
        """Updating a non-existent task id should return a clean error."""
        from actions.tasks import update_task, _load_tasks
        display, spoken = update_task("999 to buy bread")
        # No task should be created or modified.
        tasks = _load_tasks()
        self.assertEqual(len(tasks), 3)
        # The error message should mention the missing id.
        self.assertIn("999", display)
        self.assertIn("don't have", display.lower())

    def test_update_task_duplicate_rejected(self):
        """Updating task #3 to match task #1's (description, due_at)
        pair should be rejected so we don't end up with duplicates."""
        from actions.tasks import update_task, _load_tasks
        # Task #1 is "go to the doctor" with no due_at. Try to set
        # task #3 to the same — should be rejected.
        display, spoken = update_task("3 to go to the doctor")
        self.assertIn("duplicate", display.lower())
        # Task #3 should still be "buy milk" (unchanged).
        tasks = _load_tasks()
        target = next(t for t in tasks if t["id"] == 3)
        self.assertEqual(target["description"], "buy milk")


if __name__ == "__main__":
    unittest.main()
