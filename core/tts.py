
import re

import pyttsx3

from config import TTS_RATE, TTS_VOICE_INDEX, TTS_PRONUNCIATION_OVERRIDES


class TextToSpeech:
    def __init__(self):
        self.rate = TTS_RATE
        self.voice_index = TTS_VOICE_INDEX

    def _new_engine(self):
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

    def speak(self, text: str) -> None:
        """Speak `text` out loud. Blocks until finished speaking."""
        if not text:
            return
        spoken_text = self._apply_pronunciation_overrides(text)
        print(f"[TTS] Speaking: {text}")
        engine = self._new_engine()
        engine.say(spoken_text)
        engine.runAndWait()
        engine.stop()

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
