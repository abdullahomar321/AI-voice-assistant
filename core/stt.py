import numpy as np
import sounddevice as sd
import whisper

from config import WHISPER_MODEL_SIZE, SAMPLE_RATE, RECORD_SECONDS

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False


class SpeechToText:
    def __init__(self, model_size: str = WHISPER_MODEL_SIZE):
        print(f"[STT] Loading Whisper model '{model_size}' (first run downloads weights)...")
        self.model = whisper.load_model(model_size)
        print("[STT] Whisper ready.")

    def record_audio(self, seconds: int = RECORD_SECONDS) -> np.ndarray:
        print(f"[STT] Listening for {seconds}s...")
        audio = sd.rec(
            int(seconds * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()  # blocks until recording finishes
        return audio.flatten()

    def _reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        if not NOISEREDUCE_AVAILABLE:
            return audio
        try:
            return nr.reduce_noise(y=audio, sr=SAMPLE_RATE, stationary=False)
        except Exception as e:
            print(f"[STT] Noise reduction skipped ({e}), using raw audio.")
            return audio

    def transcribe(self, audio: np.ndarray) -> str:
        rms = float(np.sqrt(np.mean(audio ** 2)))
        SILENCE_THRESHOLD = 0.01  # tune this if it's too strict/loose for your mic

        if rms < SILENCE_THRESHOLD:
            print(f"[STT] Audio too quiet (rms={rms:.4f}), skipping transcription.")
            return ""

        audio = self._reduce_noise(audio)

        result = self.model.transcribe(audio, fp16=False)  # fp16=False = safer on CPU
        text = result.get("text", "").strip()
        print(f"[STT] Heard: {text!r}")
        return text

    def listen_once(self, seconds: int = RECORD_SECONDS) -> str:
        """Convenience: record + transcribe in a single call."""
        audio = self.record_audio(seconds)
        return self.transcribe(audio)


if __name__ == "__main__":
    stt = SpeechToText()
    text = stt.listen_once()
    print("Final transcript:", text)
