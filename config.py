import os
import platform

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


WHISPER_MODEL_SIZE = "base"
SAMPLE_RATE = 16000
RECORD_SECONDS = 5

# Speech rate in words-per-minute. 145 is a natural-conversational pace
# for most SAPI5 voices; bump up to ~170 for snappier responses, down to
# ~120 for slower, more deliberate delivery.
TTS_RATE = 145
TTS_VOICE_INDEX = 0

TTS_PRONUNCIATION_OVERRIDES = {
    "spotify": "Spot-if-eye",
    "onenote": "One Note",

}

WAKE_WORD = "jarvis"

CHROMA_DIR = os.path.join(BASE_DIR, "memory", "chroma_store")
INTENT_COLLECTION = "intents"
MEMORY_COLLECTION = "memory"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
INTENT_CONFIDENCE_THRESHOLD = 0.45


TRASH_META_DIR = os.path.join(BASE_DIR, "trash_meta")
TRASH_LOG_FILE = os.path.join(TRASH_META_DIR, "deleted_log.json")


TASKS_FILE = os.path.join(BASE_DIR, "memory", "tasks.json")


RSS_FEEDS = [
    "http://feeds.bbci.co.uk/news/rss.xml",
    "https://feeds.arstechnica.com/arstechnica/index",
]
MAX_HEADLINES = 5


OS_NAME = platform.system()   # 'Windows', 'Linux', 'Darwin'

# --- App name -> launch command map (edit for your own machine) ---
APP_MAP = {
    "Windows": {
        "chrome": "chrome",
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
        "explorer": "explorer.exe",
    },
    "Linux": {
        "chrome": "google-chrome",
        "firefox": "firefox",
        "files": "nautilus",
        "terminal": "gnome-terminal",
    },
    "Darwin": {
        "chrome": "Google Chrome",
        "safari": "Safari",
        "finder": "Finder",
        "terminal": "Terminal",
    },
}

os.makedirs(os.path.dirname(TASKS_FILE), exist_ok=True)
os.makedirs(TRASH_META_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# New: sessions, preferences, reminders, scheduler
# ---------------------------------------------------------------------------

# Where today's and past session logs live.
SESSIONS_DIR = os.path.join(BASE_DIR, "memory", "sessions")
os.makedirs(SESSIONS_DIR, exist_ok=True)

# Single rolling preferences file.
PREFERENCES_FILE = os.path.join(BASE_DIR, "memory", "preferences.json")

# How many past exchanges the interpreter may consult to resolve
# pronouns like "close it" / "delete that file".
HISTORY_LOOKBACK = 20

# Run a startup greeting + day brief when the app launches.
STARTUP_GREETING = True

# How often the reminder scheduler wakes up to check for due tasks.
SCHEDULER_POLL_SECONDS = 30

# When rendering the day brief, include reminders due within this many
# days from today.
REMINDERS_LOOKAHEAD_DAYS = 7

# Default hour for reminders that only specify a date (no time).
DEFAULT_REMINDER_HOUR = 9
