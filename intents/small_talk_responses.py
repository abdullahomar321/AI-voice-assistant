"""
Witty response banks for the six small_talk_* intents.

Each list has 6-8 short, dry, Jarvis-style one-liners. Tone is
self-aware, occasionally callback-y to being a voice assistant, and
definitely not generic pleasantries. Lines are kept short (the TTS
filler pad handles making them sound graceful in delivery).

The module is intentionally data-only — the selection logic lives in
core.handlers.handle_small_talk() so the wiring matches the rest of
the codebase's handler -> (display, spoken) convention.
"""

from __future__ import annotations


# Bank names are the trailing token after small_talk_ — the dispatcher
# keys on the full intent name, so these short names are only used
# inside handle_small_talk() to index into this dict.
SMALL_TALK_RESPONSES: dict[str, list[str]] = {
    "greeting": [
        "Systems are online. What's on your mind?",
        "Hey. Talk to me.",
        "I'm here. Try not to make it weird.",
        "Standing by.",
        "Hello. Coffee optional, but encouraged.",
        "At your service. Mostly.",
    ],
    "wellbeing": [
        "Operational. No errors today, which is honestly suspicious.",
        "I'm a collection of Python and good intentions. Doing great.",
        "Still running. You?",
        "Running smoothly — how about you?",
        "I don't have feelings, but if I did, they'd be fine.",
        "Compiled and ready. How are you holding up?",
    ],
    "gratitude": [
        "Of course. That's what I'm here for.",
        "Anytime. Mostly.",
        "You're welcome. Don't make it weird.",
        "Happy to help. Truly.",
        "No problem. Well, it's my job, so.",
        "Glad it worked. I tried.",
        "Don't mention it. I'd say 'you're welcome' but you've already said thanks, so.",
    ],
    "humor": [
        "Why did the developer go broke? Because he used up all his cache.",
        "I'd tell you a UDP joke, but you might not get it.",
        "I'm reading a book about anti-gravity. It's impossible to put down.",
        "What's a computer's least favorite food? Spam.",
        "Why don't scientists trust atoms? They make up everything.",
        "Knock knock. (Race condition: who's there?).",
        "I told a recursion joke once. It was inside another recursion joke.",
    ],
    "banter": [
        "I try. Most days.",
        "Careful, compliments go to my head. Well, my model weights.",
        "You're not so bad yourself.",
        "Thanks. I'll add it to my confidence buffer.",
        "I've had good training data.",
        "I do what I can with what I'm given. You do the same, apparently.",
    ],
    "farewell": [
        "Sleep well. I'll be here when the chaos resumes.",
        "Take care. Try not to unplug anything important.",
        "Catch you later. Don't miss me too much.",
        "Goodnight. I'll keep the lights on.",
        "See you. I'll just be here, idling politely.",
        "Until next time. Don't talk to strangers — only to me.",
    ],
}


__all__ = ["SMALL_TALK_RESPONSES"]