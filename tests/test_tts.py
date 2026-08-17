"""
Tests for the TTS layer.

We mock `pyttsx3` so the suite doesn't depend on a real speech engine
or audio device. The tests verify:

  - A fresh pyttsx3 engine is created per speak() call (SAPI5/COM
    releases engine refs after runAndWait, so caching breaks
    subsequent calls).
  - Short utterances get a graceful filler appended (default + per-tag).
  - Long utterances are NOT padded.
  - Pronunciation overrides are applied before filler padding.
  - `close()` is a safe no-op.

Run with:  python -m unittest tests.test_tts -v
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class _FakeVoice:
    def __init__(self, vid):
        self.id = vid


class _FakeEngine:
    """Stand-in for pyttsx3.Engine — records every interaction."""

    def __init__(self):
        self.voices = [_FakeVoice("voice-0"), _FakeVoice("voice-1")]
        self.properties: dict = {"rate": None, "voice": None}
        self.spoken: list[str] = []
        self.say_calls = 0
        self.run_and_wait_calls = 0
        self.stopped = False

    def setProperty(self, key, value):
        self.properties[key] = value

    def getProperty(self, key):
        if key == "voices":
            return self.voices
        return self.properties.get(key)

    def say(self, text):
        self.spoken.append(text)
        self.say_calls += 1

    def runAndWait(self):
        self.run_and_wait_calls += 1

    def stop(self):
        self.stopped = True


class TextToSpeechEngineLifecycleTests(unittest.TestCase):
    def test_one_engine_per_speak_call(self):
        """SAPI5/COM releases engine refs after runAndWait, so each
        speak() call must create a fresh engine."""
        from core.tts import TextToSpeech
        with patch("core.tts.pyttsx3.init") as mock_init:
            mock_init.return_value = _FakeEngine()
            tts = TextToSpeech()
            tts.speak("first")
            tts.speak("second")
            tts.speak("third")
            self.assertEqual(
                mock_init.call_count, 3,
                "Each speak() must create a fresh pyttsx3 engine",
            )

    def test_engine_is_stopped_after_each_call(self):
        from core.tts import TextToSpeech
        with patch("core.tts.pyttsx3.init") as mock_init:
            fake = _FakeEngine()
            mock_init.return_value = fake
            tts = TextToSpeech()
            tts.speak("hi")
            self.assertTrue(fake.stopped,
                            "engine.stop() must be called to release SAPI5 COM refs")

    def test_engine_state_set_on_init(self):
        from core.tts import TextToSpeech
        with patch("core.tts.pyttsx3.init") as mock_init:
            fake = _FakeEngine()
            mock_init.return_value = fake
            tts = TextToSpeech()
            tts.speak("hi")
            self.assertEqual(fake.properties["rate"], 145,
                             "Rate should be set from config.TTS_RATE (145)")
            self.assertEqual(fake.properties["voice"], "voice-0")

    def test_close_is_noop_safe(self):
        from core.tts import TextToSpeech
        with patch("core.tts.pyttsx3.init") as mock_init:
            mock_init.return_value = _FakeEngine()
            tts = TextToSpeech()
            tts.close()  # must not raise
            tts.close()  # must not raise on repeat


class _SharedFakesTestBase(unittest.TestCase):
    """Base that wires a module-level patch + shared _FakeEngine so each
    test's assertions can inspect what the (mocked) engine received."""

    _fake: _FakeEngine = _FakeEngine()
    _patcher = None

    @classmethod
    def setUpClass(cls):
        from core import tts as tts_module
        cls._patcher = patch.object(tts_module.pyttsx3, "init",
                                    return_value=cls._fake)
        cls._patcher.start()

    @classmethod
    def tearDownClass(cls):
        cls._patcher.stop()

    def setUp(self):
        # Reset the shared fake between tests so each sees a clean slate.
        self._fake.spoken.clear()
        self._fake.say_calls = 0
        self._fake.run_and_wait_calls = 0
        self._fake.stopped = False
        self._fake.properties = {"rate": None, "voice": None}


class TextToSpeechPaddingTests(_SharedFakesTestBase):
    def test_short_text_gets_default_filler(self):
        from core.tts import TextToSpeech
        tts = TextToSpeech()
        tts.speak("Opening Notepad.")  # word NOT in pronunciation overrides
        self.assertEqual(len(self._fake.spoken), 1)
        self.assertIn("One moment.", self._fake.spoken[0])
        self.assertTrue(self._fake.spoken[0].startswith("Opening Notepad."))

    def test_short_text_gets_exit_filler_when_tagged(self):
        from core.tts import TextToSpeech
        tts = TextToSpeech()
        tts.speak("Shutting down. Take care!", tag="exit")
        self.assertEqual(len(self._fake.spoken), 1)
        self.assertIn("Have a good one.", self._fake.spoken[0])

    def test_short_text_gets_open_filler_when_tagged(self):
        from core.tts import TextToSpeech
        tts = TextToSpeech()
        tts.speak("Opening Notepad", tag="open")
        # "Opening Notepad" is missing terminal punctuation — _maybe_pad adds "."
        self.assertIn("Just a moment while it launches.", self._fake.spoken[0])
        self.assertTrue(self._fake.spoken[0].startswith("Opening Notepad."))

    def test_intro_tag_skips_padding(self):
        from core.tts import TextToSpeech
        tts = TextToSpeech()
        long_intro = (
            "Good morning. You have two tasks due today: buy milk and "
            "call the dentist. One task, submit the report, is overdue."
        )
        tts.speak(long_intro, tag="intro")
        self.assertEqual(self._fake.spoken[0], long_intro)

    def test_long_text_is_not_padded(self):
        from core.tts import TextToSpeech
        tts = TextToSpeech()
        long_text = (
            "I have updated your calendar, scheduled the meeting for "
            "Tuesday at three PM, and sent a confirmation email to all "
            "the attendees you requested."
        )
        tts.speak(long_text)
        self.assertEqual(self._fake.spoken[0], long_text,
                         "Long utterances must not have filler appended")

    def test_unknown_tag_falls_back_to_default(self):
        from core.tts import TextToSpeech
        tts = TextToSpeech()
        tts.speak("Closing Notepad", tag="nonsense_tag")
        self.assertIn("One moment.", self._fake.spoken[0])

    def test_empty_string_does_nothing(self):
        from core.tts import TextToSpeech
        tts = TextToSpeech()
        tts.speak("")
        tts.speak("   ")
        self.assertEqual(self._fake.spoken, [])

    def test_close_app_uses_close_tag(self):
        from core.tts import TextToSpeech
        tts = TextToSpeech()
        tts.speak("Closed Notepad", tag="close")
        self.assertIn("Done.", self._fake.spoken[0])


class TextToSpeechPronunciationTests(_SharedFakesTestBase):
    def test_pronunciation_override_applied_before_padding(self):
        from core.tts import TextToSpeech
        tts = TextToSpeech()
        # "spotify" should be replaced with "Spot-if-eye" via config override
        tts.speak("Opening Spotify.", tag="open")
        spoken = self._fake.spoken[0]
        self.assertIn("Spot-if-eye", spoken,
                      "Pronunciation override must apply before filler is added")
        self.assertIn("Just a moment while it launches.", spoken)


if __name__ == "__main__":
    unittest.main()
