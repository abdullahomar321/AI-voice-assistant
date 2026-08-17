import json
import os
import re

import chromadb
from sentence_transformers import SentenceTransformer

from config import(
     CHROMA_DIR,
     INTENT_COLLECTION,
     EMBEDDING_MODEL,
     INTENT_CONFIDENCE_THRESHOLD,
     BASE_DIR,
)
INTENTS_JSON_PATH = os.path.join(BASE_DIR, "intents", "data", "intents.json")

# Conjunction-like boundaries that suggest the input contains more
# than one command. When ANY of these appear in the input, the prefix
# override rules below are skipped — we want core.splitter to split
# the input into segments first, and the classifier should only see
# one segment at a time. Otherwise the prefix override returns a
# confidence-1.0 verdict on the WHOLE utterance and the multi-command
# splitter never gets a chance to run.
#
# Matches:
#   " and "           -> "open chrome and spotify"
#   ", and "          -> "open chrome, and open spotify"
#   " then "          -> "open chrome then open spotify"
#   ", then "         -> "open chrome, then open spotify"
#   " also "          -> "open chrome also open spotify"
#   ", also "         -> "open chrome, also open spotify"
_MULTI_COMMAND_BOUNDARY_RE = re.compile(
    r",\s*(?:and|then|also)\s+"
    r"|\s+,\s+"
    r"|\s+(?:then|also)\s+"
    r"|\s+and\s+",
    re.IGNORECASE,
)


def _looks_like_multi_command(text: str) -> bool:
    """True if ``text`` contains conjunction-like boundaries that
    suggest more than one command.

    Cheap pre-filter — we only need it to gate the prefix override.
    The real split-then-validate logic lives in core.splitter.
    """
    return bool(_MULTI_COMMAND_BOUNDARY_RE.search(text))


class IntentClassifier:
    def __init__(self):
        print(f"[Intent] Loading embedding model '{EMBEDDING_MODEL}'...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)

        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = self.client.get_or_create_collection(
            name=INTENT_COLLECTION
        )

        if self.collection.count() == 0:
            self._build_collection()

    def _build_collection(self):
        print("[Intent] Building intent collection from intents.json...")

        with open(INTENTS_JSON_PATH, "r") as f:
            intents_data = json.load(f)

        documents = []
        metadatas = []
        ids = []

        for intent_name, phrases in intents_data.items():
            for i, phrase in enumerate(phrases):
                documents.append(phrase)
                metadatas.append({"intent": intent_name})
                ids.append(f"{intent_name}_{i}")

        embeddings = self.embedder.encode(documents).tolist()

        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

        print(
            f"[Intent] Indexed {len(documents)} example phrases across {len(intents_data)} intents."
        )

    def classify(self, text: str):
        # Lowercase and clean input for matching
        cleaned = text.lower().strip().rstrip(".!?")

        # If the input looks like it contains multiple commands, skip
        # the prefix override entirely. The dispatcher's splitter
        # (core.splitter.split_commands) will split this into segments
        # and call classify() once per segment. Short-circuiting here
        # at confidence 1.0 would let a multi-command input slip past
        # the splitter as one giant "schedule_task" or similar.
        multi_command = _looks_like_multi_command(cleaned)

        # The "add task", "remind me to", "open ", and "launch "
        # prefix overrides are intentionally allowed to fire EVEN when
        # the input contains conjunction boundaries. Reason: an
        # utterance like "add task buy milk and call the dentist"
        # should stay a single add_task segment (verb-led carve-out
        # in split_entities handles "and call the dentist"), and
        # "open vscode and command prompt" should stay a single
        # open_app segment (split_entities carves out two apps). The
        # user's explicit verb at the start is a strong signal — far
        # stronger than letting the embedding classifier guess based
        # on the trailing entity, which can misfire when the entity
        # is poorly transcribed (e.g. "vscode" -> "1 node").
        if cleaned.startswith(("add task", "add a task")):
            print(f"[Intent] Prefix override: '{text}' -> add_task")
            return "add_task", 1.0
        # "remind me to X" routes to schedule_task (not add_task)
        # so a date like "tomorrow" or "in 3 weeks" gets parsed
        # into a due_at. When no date is present,
        # actions.scheduler_actions.schedule_task falls back to a
        # plain add_task, so single-reminder utterances without a
        # time still work end-to-end. Fires for multi-command inputs
        # too — see comment above for "add task".
        if cleaned.startswith(("remind me to",)):
            print(f"[Intent] Prefix override: '{text}' -> schedule_task")
            return "schedule_task", 1.0
        if cleaned.startswith(("open ", "launch ")):
            print(f"[Intent] Prefix override: '{text}' -> open_app")
            return "open_app", 1.0
        # "change task 5 to X" / "rename task 7 to Y" / "update task N to Z"
        # routes to update_task. Fires unconditionally — the user
        # explicitly named the task verb, so we don't need embedding
        # confirmation.
        if cleaned.startswith(("change task", "change the task",
                               "update task", "update the task",
                               "rename task", "rename the task",
                               "edit task", "edit the task")):
            print(f"[Intent] Prefix override: '{text}' -> update_task")
            return "update_task", 1.0

        # High-confidence prefix rules to bypass embedding classification
        if not multi_command:
            if cleaned.startswith(("complete task", "complete the task", "check off task", "mark task", "complete number")):
                print(f"[Intent] Prefix override: '{text}' -> complete_task")
                return "complete_task", 1.0
            if cleaned.startswith(("delete file", "delete the file", "remove file")):
                print(f"[Intent] Prefix override: '{text}' -> delete_file")
                return "delete_file", 1.0
            if cleaned.startswith(("restore file", "restore the file")):
                print(f"[Intent] Prefix override: '{text}' -> restore_file")
                return "restore_file", 1.0
            if cleaned.startswith(("list tasks", "list my tasks", "show me my tasks", "show tasks", "what are my tasks")):
                print(f"[Intent] Prefix override: '{text}' -> list_tasks")
                return "list_tasks", 1.0

            # --- New intents (reminders, brief, preferences, recap) ---
            if cleaned.startswith(("remind me", "schedule ", "set a reminder",
                                   "set reminder")):
                print(f"[Intent] Prefix override: '{text}' -> schedule_task")
                return "schedule_task", 1.0
            if (cleaned.startswith(("what are my reminders",
                                    "what's scheduled", "whats scheduled",
                                    "upcoming reminders", "list reminders",
                                    "list my reminders", "show reminders"))
                    or "what do i have scheduled" in cleaned
                    or "what's coming up" in cleaned):
                print(f"[Intent] Prefix override: '{text}' -> list_reminders")
                return "list_reminders", 1.0
            if cleaned.startswith(("cancel reminder", "cancel the reminder",
                                   "cancel my reminder", "forget the reminder",
                                   "delete reminder", "remove reminder")):
                print(f"[Intent] Prefix override: '{text}' -> cancel_reminder")
                return "cancel_reminder", 1.0

            # --- Small-talk prefix overrides ---
            # These must fire BEFORE greeting_brief (which would otherwise
            # route "good morning" -> greeting_brief, the day-brief
            # handler) and BEFORE any add_task / schedule_task fallbacks
            # that might match casual phrasing. Each phrase below is
            # 100% small talk — no real command starts with these tokens.
            if cleaned.startswith(("good morning", "good afternoon",
                                   "good evening", "hi there", "hey there",
                                   "hey jarvis", "what's up", "whats up",
                                   "hello there")):
                print(f"[Intent] Prefix override: '{text}' -> small_talk_greeting")
                return "small_talk_greeting", 1.0
            # Single-word / short greetings like "hey", "hi", "hello"
            # have low embedding similarity to anything in the index
            # (the model maps them to whichever short command happens
            # to be nearest, not to the small_talk_greeting bank).
            # Match them as standalone inputs so they don't get
            # rejected as unrelated.
            if cleaned in {"hey", "hi", "hello", "yo", "hiya", "heya",
                           "greetings", "howdy"}:
                print(f"[Intent] Prefix override: '{text}' -> small_talk_greeting")
                return "small_talk_greeting", 1.0
            if cleaned.startswith(("good night", "goodnight", "see you",
                                   "catch you", "talk to you", "talk later",
                                   "see ya", "bye for now", "heading out",
                                   "off to bed", "until next time",
                                   "i'm heading out", "im heading out",
                                   "i'm out", "im out")):
                print(f"[Intent] Prefix override: '{text}' -> small_talk_farewell")
                return "small_talk_farewell", 1.0
            if cleaned.startswith(("how are you", "how's it going",
                                   "how is it going", "how do you feel",
                                   "are you okay", "are you alright",
                                   "are you doing okay", "how have you been",
                                   "you doing okay", "you good")):
                print(f"[Intent] Prefix override: '{text}' -> small_talk_wellbeing")
                return "small_talk_wellbeing", 1.0
            if cleaned.startswith(("thank you", "thanks", "appreciate it",
                                   "appreciate that", "cheers",
                                   "much appreciated", "thanks a lot",
                                   "thank you so much", "thanks for that",
                                   "you're a lifesaver", "youre a lifesaver")):
                print(f"[Intent] Prefix override: '{text}' -> small_talk_gratitude")
                return "small_talk_gratitude", 1.0
            if cleaned.startswith(("tell me a joke", "say a joke",
                                   "say something funny", "make me laugh",
                                   "make me smile", "got any jokes",
                                   "do you know any jokes", "cheer me up",
                                   "be funny", "entertain me")):
                print(f"[Intent] Prefix override: '{text}' -> small_talk_humor")
                return "small_talk_humor", 1.0
            if cleaned.startswith(("you're smart", "youre smart",
                                   "you're awesome", "youre awesome",
                                   "you're the best", "youre the best",
                                   "you're helpful", "youre helpful",
                                   "good job", "nice job", "well done",
                                   "you're pretty good", "youre pretty good",
                                   "impressive", "good work",
                                   "you're getting better")):
                print(f"[Intent] Prefix override: '{text}' -> small_talk_banter")
                return "small_talk_banter", 1.0

            if cleaned.startswith(("good morning", "good afternoon",
                                   "good evening", "good night",
                                   "brief me", "day brief", "morning brief",
                                   "what's on for today", "whats on for today",
                                   "what's on today", "whats on today",
                                   "what do i have today")):
                print(f"[Intent] Prefix override: '{text}' -> greeting_brief")
                return "greeting_brief", 1.0
            if (cleaned.startswith(("i prefer", "i always use", "always use",
                                    "always open", "call me", "my name is"))
                    or "set my" in cleaned.split()):
                print(f"[Intent] Prefix override: '{text}' -> set_preference")
                return "set_preference", 1.0
            if (cleaned.startswith(("what did we do last", "what did we do yesterday",
                                    "recap last", "last session",
                                    "previous session", "what happened last time"))
                    or "what did we talk about" in cleaned):
                print(f"[Intent] Prefix override: '{text}' -> recap_session")
                return "recap_session", 1.0

        query_embedding = self.embedder.encode([text]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=1,
        )

        if not results["ids"][0]:
            print(
                f"[Intent] '{text}' had no close matches in the index "
                f"(similarity=0.00, REJECTED - below threshold "
                f"{INTENT_CONFIDENCE_THRESHOLD:.2f})"
            )
            return None, 0.0

        distance = results["distances"][0][0]
        similarity = 1 / (1 + distance)

        matched_intent = results["metadatas"][0][0]["intent"]
        matched_phrase = results["documents"][0][0]

        if similarity < INTENT_CONFIDENCE_THRESHOLD:
            verdict = (f"REJECTED - below threshold "
                       f"{INTENT_CONFIDENCE_THRESHOLD:.2f}")
        else:
            verdict = "ACCEPTED"

        print(
            f"[Intent] '{text}' closest to '{matched_phrase}' -> "
            f"{matched_intent} (similarity={similarity:.2f}, {verdict})"
        )

        if similarity < INTENT_CONFIDENCE_THRESHOLD:
            # Date-detected fallback: even if the embedding classifier
            # doesn't recognize the phrasing, a sentence that contains
            # a recognizable date is almost certainly a reminder
            # ("next Friday I have to go to the doctor", "Monday I need
            # to call mom"). Treat it as schedule_task at moderate
            # confidence. parse_due_date is imported lazily here to
            # avoid a circular import (entity_extractor loads spaCy).
            try:
                from intents.entity_extractor import parse_due_date
                due_at, _cleaned = parse_due_date(cleaned)
            except Exception:
                due_at = None
            if due_at:
                print(
                    f"[Intent] Date-detected fallback: '{text}' -> "
                    f"schedule_task (similarity={similarity:.2f}, "
                    f"date={due_at})"
                )
                return "schedule_task", 0.5
            return None, similarity

        return matched_intent, similarity

    def rebuild(self):
        self.client.delete_collection(name=INTENT_COLLECTION)
        self.collection = self.client.get_or_create_collection(
            name=INTENT_COLLECTION
        )
        self._build_collection()


if __name__ == "__main__":
    classifier = IntentClassifier()

    test_phrases = [
        "could you please open up chrome for me",
        "hey can you launch discord",
        "what do i have to do today",
        "i want to shut this thing down",
        "get rid of my resume file",
        "asdkfjaslkdfj nonsense text",
    ]

    for phrase in test_phrases:
        intent, confidence = classifier.classify(phrase)
        print(f"  '{phrase}' -> {intent} ({confidence:.2f})\n")