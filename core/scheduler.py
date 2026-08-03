"""
Background reminder scheduler.

A daemon thread that polls the task list every ``SCHEDULER_POLL_SECONDS``
seconds and fires TTS for any task whose ``due_at`` is in the past and
that has not yet been notified. Marks ``notified = True`` so the same
reminder isn't announced twice.
"""

from __future__ import annotations

import threading
from datetime import datetime

from actions import tasks as task_store
from config import SCHEDULER_POLL_SECONDS


class ReminderScheduler:
    def __init__(self, tts) -> None:
        # tts is the core.tts.TextToSpeech instance. The scheduler
        # only uses tts.speak() which is safe to call from any thread
        # (pyttsx3 uses an internal queue).
        self.tts = tts
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="reminder-scheduler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=SCHEDULER_POLL_SECONDS + 1)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._check_and_fire()
            except Exception as exc:  # pragma: no cover
                print(f"[Scheduler] Error during check: {exc}")
            # Wait, but wake up promptly on stop.
            self._stop_event.wait(SCHEDULER_POLL_SECONDS)

    def _check_and_fire(self) -> None:
        now = datetime.now()
        with self._lock:
            for task in task_store.list_pending_with_due():
                due_iso = task.get("due_at")
                if not due_iso:
                    continue
                try:
                    due = datetime.fromisoformat(due_iso)
                except (ValueError, TypeError):
                    continue
                if due <= now and not task.get("notified", False):
                    self._fire(task)
                    task_store.mark_notified(task["id"])

    def _fire(self, task: dict) -> None:
        msg = f"Reminder: {task['description']}"
        print(f"[Scheduler] {msg}")
        try:
            self.tts.speak(msg)
        except Exception as exc:  # pragma: no cover
            print(f"[Scheduler] TTS failed: {exc}")


__all__ = ["ReminderScheduler"]