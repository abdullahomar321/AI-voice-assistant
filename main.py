from core import dispatcher
from core.startup_brief import build_brief
from core.stt import SpeechToText
from core.tts import TextToSpeech


def run_voice_loop(stt: SpeechToText, tts: TextToSpeech):
    import time
    time.sleep(0.8)
    tts.warm_up()
    display, spoken = build_brief()
    print(display)
    # tag="intro" — startup brief is already long, no filler needed
    tts.speak(spoken, tag="intro")

    while True:
        try:
            input("\n[Press Enter, then speak]")
        except (EOFError, KeyboardInterrupt):
            tts.speak("Shutting down. Take care!", tag="exit")
            tts.close()
            break

        print("[STT] Listening...")
        try:
            import winsound
            winsound.Beep(880, 150)  # quick beep — no TTS engine overhead/delay before recording starts
        except Exception:
            pass  # non-Windows or no sound device; just proceed silently

        text = stt.listen_once()

        if not text:
            print("(Didn't catch anything, try again)")
            continue  # silence / nothing understood, just listen again

        if text.lower().strip(".") in ("quit", "exit", "stop", "goodbye"):
            tts.speak("Goodbye. Talk to you soon.", tag="exit")
            tts.close()
            break

        response = dispatcher.handle(text)
        if isinstance(response, tuple):
            display_text, spoken_summary = response
        else:
            print(f"WARNING: handler returned inconsistent type: {type(response).__name__} - {repr(response)}")
            display_text = str(response)
            spoken_summary = str(response)
        print(f"Jarvis: {display_text}")
        # No tag — short utterances get the default "One moment." filler,
        # long ones are left as-is.
        tts.speak(spoken_summary)


def main():
    print("Loading Whisper + TTS engine (first run may take a moment)...")
    stt = SpeechToText()
    tts = TextToSpeech()

    try:
        run_voice_loop(stt, tts)
    finally:
        tts.close()


if __name__ == "__main__":
    main()
