"""
Tests for the small_talk capability.

These tests verify:
  - The intent classifier routes common small-talk phrases to the
    correct small_talk_* sub-category.
  - The dispatcher returns a response drawn from the matching bank.
  - Prefix overrides win over the embedding classifier (good morning
    -> small_talk_greeting, NOT greeting_brief).
  - Real commands are unaffected ("open chrome" still routes to
    open_app).
  - Multi-command utterances that mix small talk and a real command
    aggregate correctly.

Run with:  python -m unittest tests.test_small_talk -v
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _quiet_pyttsx3():
    """Suppress the [TTS] Speaking log lines during tests."""
    return patch("builtins.print")  # blanket; tests don't inspect stdout


class SmallTalkClassifierRoutingTests(unittest.TestCase):
    """Test the IntentClassifier routes common phrases to the right
    small_talk_* intent (using prefix overrides where they apply, and
    the embedding index otherwise)."""

    @classmethod
    def setUpClass(cls):
        # Build (or rebuild) the classifier once — model load is slow.
        from intents.intent_classifier import IntentClassifier
        cls.ic = IntentClassifier()

    def _assert_intent(self, text, expected):
        intent, conf = self.ic.classify(text)
        self.assertEqual(
            intent, expected,
            f"classifier.classify({text!r}) -> {intent} (conf={conf:.2f}), "
            f"expected {expected}",
        )

    # --- greetings ---
    def test_greeting_prefix_overrides(self):
        for phrase in ("hey", "hi", "hello", "yo", "good morning",
                       "good afternoon", "good evening", "hi there",
                       "hey there", "hey jarvis", "what's up"):
            self._assert_intent(phrase, "small_talk_greeting")

    def test_greeting_indexed_phrases(self):
        # Phrases that fall through to the embedding classifier.
        for phrase in ("greetings", "howdy"):
            self._assert_intent(phrase, "small_talk_greeting")

    # --- wellbeing ---
    def test_wellbeing_prefix_overrides(self):
        for phrase in ("how are you", "how's it going",
                       "how do you feel", "are you okay",
                       "are you alright", "how have you been",
                       "you doing okay", "you good"):
            self._assert_intent(phrase, "small_talk_wellbeing")

    # --- gratitude ---
    def test_gratitude_prefix_overrides(self):
        for phrase in ("thanks", "thank you", "appreciate it",
                       "appreciate that", "cheers", "much appreciated",
                       "thanks a lot", "thank you so much",
                       "thanks for that", "you're a lifesaver"):
            self._assert_intent(phrase, "small_talk_gratitude")

    # --- humor ---
    def test_humor_prefix_overrides(self):
        for phrase in ("tell me a joke", "say a joke",
                       "say something funny", "make me laugh",
                       "make me smile", "got any jokes",
                       "do you know any jokes", "cheer me up",
                       "be funny", "entertain me"):
            self._assert_intent(phrase, "small_talk_humor")

    # --- banter ---
    def test_banter_prefix_overrides(self):
        for phrase in ("good job", "nice job", "well done",
                       "you're smart", "you're awesome",
                       "you're the best", "you're helpful",
                       "impressive", "good work",
                       "you're pretty good"):
            self._assert_intent(phrase, "small_talk_banter")

    # --- farewell ---
    def test_farewell_prefix_overrides(self):
        for phrase in ("goodnight", "good night", "see you later",
                       "catch you later", "talk later", "see ya",
                       "bye for now", "i'm heading out", "off to bed",
                       "until next time"):
            self._assert_intent(phrase, "small_talk_farewell")


class SmallTalkAmbiguityTests(unittest.TestCase):
    """Verify small_talk prefix overrides don't hijack real commands."""

    @classmethod
    def setUpClass(cls):
        from intents.intent_classifier import IntentClassifier
        cls.ic = IntentClassifier()

    def test_open_chrome_still_routes_to_open_app(self):
        intent, conf = self.ic.classify("open chrome")
        self.assertEqual(intent, "open_app")
        self.assertEqual(conf, 1.0)

    def test_open_chrome_two_apps_still_routes_to_open_app(self):
        intent, conf = self.ic.classify("open chrome and spotify")
        self.assertEqual(intent, "open_app")

    def test_brief_me_still_routes_to_greeting_brief(self):
        # "brief me" should NOT be hijacked by small_talk_greeting.
        intent, conf = self.ic.classify("brief me")
        self.assertEqual(intent, "greeting_brief")

    def test_good_morning_routes_to_small_talk_not_greeting_brief(self):
        # The key design assertion — small_talk prefix overrides
        # must fire BEFORE the greeting_brief override.
        intent, conf = self.ic.classify("good morning")
        self.assertEqual(intent, "small_talk_greeting",
                         "good morning must route to small_talk_greeting, "
                         "not greeting_brief — small_talk prefix overrides "
                         "should fire before greeting_brief.")
        self.assertEqual(conf, 1.0)

    def test_thanks_does_not_create_task(self):
        intent, conf = self.ic.classify("thanks")
        self.assertEqual(intent, "small_talk_gratitude")
        self.assertNotEqual(intent, "add_task")


class SmallTalkResponseBankTests(unittest.TestCase):
    """Verify the handler picks from the RIGHT bank for each sub-category.

    Because handle_small_talk uses random.choice(), we can't assert the
    exact line, but we can assert membership in the expected bank.
    """

    def setUp(self):
        # Reset the multi_command lazy cache so it picks up the
        # freshly-imported INTENT_HANDLERS.
        from core import multi_command
        multi_command._dispatcher_handlers = None
        # Suppress TTS output during these tests.
        _quiet_pyttsx3().start()
        self.addCleanup(_quiet_pyttsx3().stop)

    def _handle(self, intent_name, entity=""):
        from core.dispatcher import INTENT_HANDLERS
        handler = INTENT_HANDLERS[intent_name]
        return handler(entity)

    def test_greeting_bank(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["greeting"]
        # Run a few times to make sure the random selection always
        # lands in the right bank.
        for _ in range(20):
            display, spoken = self._handle("small_talk_greeting")
            self.assertIn(display, bank,
                          f"Got {display!r}, expected one of {bank}")
            self.assertEqual(spoken, display)

    def test_wellbeing_bank(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["wellbeing"]
        for _ in range(20):
            display, spoken = self._handle("small_talk_wellbeing")
            self.assertIn(display, bank)
            self.assertEqual(spoken, display)

    def test_gratitude_bank(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["gratitude"]
        for _ in range(20):
            display, spoken = self._handle("small_talk_gratitude")
            self.assertIn(display, bank)

    def test_humor_bank(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["humor"]
        for _ in range(20):
            display, spoken = self._handle("small_talk_humor")
            self.assertIn(display, bank)

    def test_banter_bank(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["banter"]
        for _ in range(20):
            display, spoken = self._handle("small_talk_banter")
            self.assertIn(display, bank)

    def test_farewell_bank(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["farewell"]
        for _ in range(20):
            display, spoken = self._handle("small_talk_farewell")
            self.assertIn(display, bank)

    def test_unknown_subcategory_falls_back_to_wellbeing(self):
        # If somehow a wrong sub-category string is passed, we should
        # still produce a non-empty response (wellbeing fallback).
        from core.handlers import handle_small_talk
        display, spoken = handle_small_talk("anything", "nonsense")
        self.assertTrue(display)
        self.assertEqual(spoken, display)


class SmallTalkEndToEndTests(unittest.TestCase):
    """End-to-end through dispatcher.handle()."""

    def setUp(self):
        from core import dispatcher
        from core import multi_command
        # Reset the multi_command handler cache so it picks up the
        # freshly-imported handlers.
        multi_command._dispatcher_handlers = None
        dispatcher.INTENT_HANDLERS  # noqa: B018
        _quiet_pyttsx3().start()
        self.addCleanup(_quiet_pyttsx3().stop)

    def _handle(self, text):
        from core.dispatcher import handle
        return handle(text)

    def test_hey_routes_to_small_talk_greeting(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["greeting"]
        display, spoken = self._handle("hey")
        # The display line has the multi-command "[OK] " icon prefix
        # added by the aggregator; strip it for the membership check.
        display_text = display.replace("[OK] ", "").strip()
        self.assertIn(display_text, bank,
                      f"Expected greeting bank, got {display_text!r}")
        # Spoken is the bank line directly (small_talk bypasses the
        # aggregator's capitalize/trailing-period step).
        self.assertIn(spoken, bank,
                      f"Expected greeting bank, got {spoken!r}")

    def test_thanks_routes_to_small_talk_gratitude(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["gratitude"]
        display, spoken = self._handle("thanks")
        self.assertIn(spoken, bank)

    def test_tell_me_a_joke_routes_to_small_talk_humor(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["humor"]
        display, spoken = self._handle("tell me a joke")
        self.assertIn(spoken, bank)

    def test_good_morning_routes_to_small_talk_greeting(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["greeting"]
        display, spoken = self._handle("good morning")
        self.assertIn(spoken, bank,
                      f"Expected greeting bank, got {spoken!r}")

    def test_how_are_you_routes_to_small_talk_wellbeing(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["wellbeing"]
        display, spoken = self._handle("how are you")
        self.assertIn(spoken, bank)

    def test_good_job_routes_to_small_talk_banter(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["banter"]
        display, spoken = self._handle("good job")
        self.assertIn(spoken, bank)

    def test_goodnight_routes_to_small_talk_farewell(self):
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        bank = SMALL_TALK_RESPONSES["farewell"]
        display, spoken = self._handle("goodnight")
        self.assertIn(spoken, bank)


class SmallTalkAggregationTests(unittest.TestCase):
    """Small talk mixed with a real command should aggregate correctly."""

    def setUp(self):
        from core import dispatcher
        from core import multi_command
        multi_command._dispatcher_handlers = None
        dispatcher.INTENT_HANDLERS  # noqa: B018
        _quiet_pyttsx3().start()
        self.addCleanup(_quiet_pyttsx3().stop)

    def _make_fake_handlers(self):
        """Build a fake INTENT_HANDLERS map including small_talk
        entries (mirroring what the real dispatcher exposes)."""
        from core.dispatcher import INTENT_HANDLERS
        from intents.small_talk_responses import SMALL_TALK_RESPONSES

        fake_map = dict(INTENT_HANDLERS)  # start with the real map

        # Replace open_app with a recorder so we can verify it was
        # called even in the multi-command case.
        open_app_calls: list[str] = []

        def fake_open_app(entity: str):
            open_app_calls.append(entity)
            return (f"Opening {entity}.", f"Opening {entity}")

        fake_map["open_app"] = fake_open_app
        return fake_map, open_app_calls

    def _patch_handlers(self, fake_map):
        import core.dispatcher as dispatcher_mod
        import core.multi_command as multi_command_mod

        class _HandlersPatcher:
            def __enter__(self_inner):
                self_inner._p = patch.object(
                    dispatcher_mod, "INTENT_HANDLERS", fake_map)
                self_inner._p.__enter__()
                multi_command_mod._dispatcher_handlers = None
                return self_inner

            def __exit__(self_inner, *exc):
                self_inner._p.__exit__(*exc)

        return _HandlersPatcher()

    def test_hey_and_open_chrome(self):
        fake_map, open_calls = self._make_fake_handlers()
        with self._patch_handlers(fake_map):
            from core.dispatcher import handle
            display, spoken = handle("hey and open chrome")

        # Both segments should have fired: open_app was called once
        # with "chrome".
        self.assertEqual(open_calls, ["chrome"],
                         f"open_app should have been called once with "
                         f"'chrome'; got {open_calls}")
        # Spoken output should mention opening chrome.
        self.assertIn("chrome", spoken.lower())

    def test_thanks_after_command(self):
        # "thanks and open spotify" — the user puts small talk first,
        # then a command. Both segments should fire: small_talk_gratitude
        # returns a bank line, open_app returns its display/spoken.
        fake_map, open_calls = self._make_fake_handlers()
        with self._patch_handlers(fake_map):
            from core.dispatcher import handle
            display, spoken = handle("thanks and open spotify")

        self.assertEqual(open_calls, ["spotify"],
                         f"open_app should be called once with 'spotify'; "
                         f"got {open_calls}")
        # The gratitude bank line should appear somewhere in display.
        from intents.small_talk_responses import SMALL_TALK_RESPONSES
        gratitude_bank = SMALL_TALK_RESPONSES["gratitude"]
        bank_line_found = any(line in display for line in gratitude_bank)
        self.assertTrue(
            bank_line_found,
            f"Expected a gratitude bank line in display; got: {display!r}",
        )


if __name__ == "__main__":
    unittest.main()
