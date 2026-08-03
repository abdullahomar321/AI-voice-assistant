from core import dispatcher
from core.stt import SpeechToText
from core.tts import TextToSpeech


def run_voice_loop(stt: SpeechToText, tts: TextToSpeech):
    import time
    time.sleep(0.8)

    # warm_up() was already called in main() after creating tts.
    # This primes the Windows audio driver to avoid first-call clipping.
    tts.speak("Jarvis ready.")

    while True:
        try:
            input("\n[Press Enter, then speak]")
        except (EOFError, KeyboardInterrupt):
            tts.speak("Shutting down. Bye!")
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
            tts.speak("Goodbye.")
            break

        response = dispatcher.handle(text)
        if isinstance(response, tuple):
            display_text, spoken_summary = response
        else:
            print(f"WARNING: handler returned inconsistent type: {type(response).__name__} - {repr(response)}")
            display_text = str(response)
            spoken_summary = str(response)
        print(f"Jarvis: {display_text}")
        tts.speak(spoken_summary)


def run_text_loop():
    print("=" * 50)
    print("  JARVIS (text mode)")
    print("  Type a command, or 'quit' to exit.")
    print("=" * 50)

    while True:
        try:
            command = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nShutting down. Bye!")
            break

        if not command:
            continue
        if command.lower() in ("quit", "exit", "stop"):
            print("Jarvis: Goodbye.")
            break

        response = dispatcher.handle(command)
        if isinstance(response, tuple):
            display_text, _ = response
        else:
            print(f"WARNING: handler returned inconsistent type: {type(response).__name__}")
            display_text = str(response)
        print(f"Jarvis: {display_text}")


def main():
    print("Choose mode:")
    print("  1 = Voice (microphone + speaker)")
    print("  2 = Text (type commands, for quick testing)")
    choice = input("> ").strip()

    if choice == "1":
        print("Loading Whisper + TTS engine (first run may take a moment)...")
        stt = SpeechToText()
        tts = TextToSpeech()
        tts.warm_up()
        run_voice_loop(stt, tts)
    else:
        run_text_loop()


if __name__ == "__main__":
    main()
