
import re

import pyttsx3

from config import TTS_RATE, TTS_VOICE_INDEX, TTS_PRONUNCIATION_OVERRIDES


# Short-utterance fillers used to keep pyttsx3/SAPI5 cadence natural.
# Without padding, "Opening Spotify." (~0.6 s of speech) feels rushed
# because the engine's startup latency eats into the start of the
# phrase. Adding a 1-2 word trailing phrase gives the engine a longer
# span to pace against and the result sounds graceful.
#
# Tags map to the kind of utterance the caller is producing. Pick a
# tag that matches the situation so the filler reads naturally; if
# unsure, omit the tag and the "default" filler is used.
_SHORT_FILLERS = {
    "intro":   "",                                    # startup brief is long already
    "open":    " Just a moment while it launches.",   # ~1.2 s of extra speech
    "close":   " Done.",                              # ~0.4 s
    "exit":    " Have a good one.",                   # ~1.0 s
    "default": " One moment.",                        # generic short-utterance pad
}

# Texts shorter than this get the filler appended. Longer texts are
# already paced naturally by their own length, so we leave them alone.
_SHORT_THRESHOLD = 60  # characters


class TextToSpeech:
    def __init__(self):
        self.rate = TTS_RATE
        self.voice_index = TTS_VOICE_INDEX

    def _new_engine(self):
        # Note: a fresh pyttsx3 engine is created per speak() call.
        # Caching the engine across calls breaks SAPI5's COM bindings
        # (runAndWait releases COM refs and the engine becomes silent
        # on subsequent calls), so we re-init each time. The fillers
        # below absorb the per-call init latency, so the speech still
        # sounds graceful.
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        voices = engine.getProperty("voices")
        if voices and 0 <= self.voice_index < len(voices):
            engine.setProperty("voice", voices[self.voice_index].id)
        return engine

    def warm_up(self) -> None:
        engine = self._new_engine()
        engine.say(" ")
        engine.runAndWait()
        engine.stop()

    def _apply_pronunciation_overrides(self, text: str) -> str:
        spoken_text = text
        for word, replacement in TTS_PRONUNCIATION_OVERRIDES.items():
            spoken_text = re.sub(
                rf"\b{re.escape(word)}\b", replacement, spoken_text, flags=re.IGNORECASE
            )
        return spoken_text

    def _maybe_pad(self, text: str, tag: str | None) -> str:
        """Append a graceful filler to short utterances."""
        if not text or len(text) >= _SHORT_THRESHOLD:
            return text
        filler = _SHORT_FILLERS.get(tag or "", _SHORT_FILLERS["default"])
        if not filler:
            return text
        # Make sure we end with punctuation before appending.
        if text[-1] not in ".!?":
            text = text.rstrip() + "."
        return f"{text}{filler}"

    def speak(self, text: str, tag: str | None = None) -> None:
        """Speak `text` out loud. Blocks until finished speaking.

        `tag` selects a graceful filler for short utterances — see
        `_SHORT_FILLERS`. Pass "intro" for the startup brief (no filler)
        or "exit" for shutdown / goodbye lines.
        """
        if not text or not text.strip():
            return
        spoken_text = self._maybe_pad(self._apply_pronunciation_overrides(text), tag)
        print(f"[TTS] Speaking: {spoken_text}")
        engine = self._new_engine()
        engine.say(spoken_text)
        engine.runAndWait()
        engine.stop()

    def close(self) -> None:
        """No-op — engines are created and torn down per speak() call."""
        return

    def list_voices(self) -> None:
        engine = self._new_engine()
        voices = engine.getProperty("voices")
        for i, voice in enumerate(voices):
            print(f"[{i}] {voice.name} ({voice.id})")


if __name__ == "__main__":
    # Standalone test: run `python core/tts.py` to hear your system's voice
    tts = TextToSpeech()
    tts.list_voices()
    tts.speak("Hello, I am Jarvis. Text to speech is working.")
