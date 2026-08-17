"""
Small-talk handlers.

These pick a random witty response from `intents.small_talk_responses`
based on the sub-category and return it in the (display, spoken)
tuple convention every other handler in this codebase uses.

There is one public function (`handle_small_talk`) and six thin
wrappers — one per small_talk_* intent — so the dispatcher can
register each sub-category as its own top-level intent. See the plan
in `.claude/plans/kind-drifting-deer.md` for the rationale (separate
top-level intents keep the architecture uniform with the rest of the
INTENT_HANDLERS map; no special-casing in the dispatcher or the
multi-command aggregator beyond a verb-phrase entry).
"""

from __future__ import annotations

import random

from intents.small_talk_responses import SMALL_TALK_RESPONSES


def handle_small_talk(entity: str, sub_category: str) -> tuple[str, str]:
    """Pick a random response from the sub-category's bank.

    Args:
        entity: The raw user utterance (unused — small talk has no
            entity to extract). Accepted to keep the handler signature
            consistent with the rest of the dispatcher.
        sub_category: The trailing token after `small_talk_` — e.g.
            "greeting", "humor", "farewell". Unknown values fall
            back to the wellbeing bank so we never return nothing.

    Returns:
        (display_text, spoken_summary) — both identical, since
        there's nothing on screen to render separately.
    """
    bank = SMALL_TALK_RESPONSES.get(sub_category,
                                    SMALL_TALK_RESPONSES["wellbeing"])
    line = random.choice(bank)
    return (line, line)


# ---------------------------------------------------------------------------
# One thin wrapper per sub-category. The dispatcher keys
# INTENT_HANDLERS on the full intent name; each wrapper pulls the
# short sub-category token out of the entity's intent name (we could
# also pass it explicitly, but the wrapper pattern keeps the call
# site identical to every other entry in INTENT_HANDLERS).
# ---------------------------------------------------------------------------


def handle_small_talk_greeting(entity: str) -> tuple[str, str]:
    return handle_small_talk(entity, "greeting")


def handle_small_talk_wellbeing(entity: str) -> tuple[str, str]:
    return handle_small_talk(entity, "wellbeing")


def handle_small_talk_gratitude(entity: str) -> tuple[str, str]:
    return handle_small_talk(entity, "gratitude")


def handle_small_talk_humor(entity: str) -> tuple[str, str]:
    return handle_small_talk(entity, "humor")


def handle_small_talk_banter(entity: str) -> tuple[str, str]:
    return handle_small_talk(entity, "banter")


def handle_small_talk_farewell(entity: str) -> tuple[str, str]:
    return handle_small_talk(entity, "farewell")


__all__ = [
    "handle_small_talk",
    "handle_small_talk_greeting",
    "handle_small_talk_wellbeing",
    "handle_small_talk_gratitude",
    "handle_small_talk_humor",
    "handle_small_talk_banter",
    "handle_small_talk_farewell",
]