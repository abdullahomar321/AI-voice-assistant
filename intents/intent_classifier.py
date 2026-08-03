import json
import os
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
        
        # High-confidence prefix rules to bypass embedding classification
        if cleaned.startswith(("add task", "add a task", "remind me to")):
            print(f"[Intent] Prefix override: '{text}' -> add_task")
            return "add_task", 1.0
        if cleaned.startswith(("complete task", "complete the task", "check off task", "mark task", "complete number")):
            print(f"[Intent] Prefix override: '{text}' -> complete_task")
            return "complete_task", 1.0
        if cleaned.startswith(("delete file", "delete the file", "remove file")):
            print(f"[Intent] Prefix override: '{text}' -> delete_file")
            return "delete_file", 1.0
        if cleaned.startswith(("restore file", "restore the file")):
            print(f"[Intent] Prefix override: '{text}' -> restore_file")
            return "restore_file", 1.0
        if cleaned.startswith(("open ", "launch ")):
            print(f"[Intent] Prefix override: '{text}' -> open_app")
            return "open_app", 1.0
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
            return None, 0.0

        distance = results["distances"][0][0]
        similarity = 1 / (1 + distance)

        matched_intent = results["metadatas"][0][0]["intent"]
        matched_phrase = results["documents"][0][0]

        print(
            f"[Intent] '{text}' matched '{matched_phrase}' -> {matched_intent} (similarity={similarity:.2f})"
        )

        if similarity < INTENT_CONFIDENCE_THRESHOLD:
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