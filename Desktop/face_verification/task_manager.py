"""
Task Manager
=============
JSON-based task tracking per person. Echo can read and write tasks.
Later this will be replaced by a Jira-like integration.

Storage: tasks.json
"""

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path


TASKS_FILE = Path(__file__).parent / "tasks.json"


class TaskManager:
    """Per-person task CRUD with JSON persistence."""

    def __init__(self, tasks_file: str = None):
        self.tasks_file = Path(tasks_file) if tasks_file else TASKS_FILE
        self._lock = threading.Lock()
        self._tasks = self._load()

    # ── persistence ───────────────────────────────────────
    def _load(self) -> dict:
        if self.tasks_file.exists():
            try:
                with open(self.tasks_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save(self):
        with self._lock:
            with open(self.tasks_file, "w", encoding="utf-8") as f:
                json.dump(self._tasks, f, ensure_ascii=False, indent=2)

    # ── CRUD ──────────────────────────────────────────────
    def add_task(self, person_id: str, title: str,
                 priority: str = "medium", due_date: str = "") -> dict:
        """Add a task for a person. Returns the created task."""
        if person_id not in self._tasks:
            self._tasks[person_id] = []

        task = {
            "id": uuid.uuid4().hex[:8],
            "title": title,
            "status": "todo",
            "priority": priority,
            "due_date": due_date,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "notes": "",
        }
        self._tasks[person_id].append(task)
        self._save()
        print(f"[TASKS] Added for {person_id}: {title} [{priority}]")
        return task

    def update_task(self, person_id: str, task_id: str, **kwargs) -> dict | None:
        """Update a task's fields (status, priority, title, notes, due_date)."""
        tasks = self._tasks.get(person_id, [])
        for task in tasks:
            if task["id"] == task_id:
                for key in ("status", "priority", "title", "notes", "due_date"):
                    if key in kwargs:
                        task[key] = kwargs[key]
                task["updated_at"] = datetime.now().isoformat()
                self._save()
                return task
        return None

    def complete_task(self, person_id: str, task_id: str) -> dict | None:
        """Mark a task as done."""
        return self.update_task(person_id, task_id, status="done")

    def get_tasks(self, person_id: str, status: str = None) -> list[dict]:
        """Get tasks for a person, optionally filtered by status."""
        tasks = self._tasks.get(person_id, [])
        if status:
            tasks = [t for t in tasks if t["status"] == status]
        return tasks

    def get_active_tasks(self, person_id: str) -> list[dict]:
        """Get all non-done tasks for a person."""
        return [t for t in self._tasks.get(person_id, [])
                if t["status"] != "done"]

    def get_all_active_tasks(self) -> dict[str, list[dict]]:
        """Get active tasks for all people."""
        result = {}
        for pid, tasks in self._tasks.items():
            active = [t for t in tasks if t["status"] != "done"]
            if active:
                result[pid] = active
        return result

    def delete_task(self, person_id: str, task_id: str) -> bool:
        """Delete a task."""
        tasks = self._tasks.get(person_id, [])
        before = len(tasks)
        self._tasks[person_id] = [t for t in tasks if t["id"] != task_id]
        if len(self._tasks[person_id]) < before:
            self._save()
            return True
        return False

    # ── formatted output for Echo context ─────────────────
    def format_tasks_for_llm(self, person_id: str) -> str:
        """Format a person's active tasks as context for Echo."""
        active = self.get_active_tasks(person_id)
        if not active:
            return f"{person_id} üçün aktiv tapşırıq yoxdur."

        lines = [f"{person_id} üçün aktiv tapşırıqlar:"]
        for t in active:
            status_icon = {"todo": "⬜", "in_progress": "🔄", "blocked": "🚫"}.get(t["status"], "⬜")
            pri = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(t["priority"], "")
            due = f" (son tarix: {t['due_date']})" if t.get("due_date") else ""
            lines.append(f"  {status_icon} {pri} [{t['id']}] {t['title']}{due} — {t['status']}")
            if t.get("notes"):
                lines.append(f"      Qeyd: {t['notes']}")
        return "\n".join(lines)

    def format_all_tasks_for_llm(self) -> str:
        """Format all active tasks across all people for Echo."""
        all_active = self.get_all_active_tasks()
        if not all_active:
            return "Heç kimin aktiv tapşırığı yoxdur."
        parts = []
        for pid, tasks in all_active.items():
            parts.append(self.format_tasks_for_llm(pid))
        return "\n\n".join(parts)

    # ── parse Echo response for task commands ─────────────
    def parse_and_execute(self, person_id: str, echo_response: str) -> list[str]:
        """
        Parse Echo's response for task commands embedded as [TASK:...] tags.
        Format: [TASK:add|title|priority] or [TASK:done|task_id] or [TASK:update|task_id|status]
        Returns list of action descriptions.
        """
        actions = []
        import re
        pattern = r'\[TASK:(.*?)\]'
        matches = re.findall(pattern, echo_response)

        for match in matches:
            parts = [p.strip() for p in match.split("|")]
            cmd = parts[0].lower() if parts else ""

            if cmd == "add" and len(parts) >= 2:
                title = parts[1]
                priority = parts[2] if len(parts) > 2 else "medium"
                due = parts[3] if len(parts) > 3 else ""
                task = self.add_task(person_id, title, priority, due)
                actions.append(f"Tapşırıq əlavə edildi: {title}")

            elif cmd == "done" and len(parts) >= 2:
                task = self.complete_task(person_id, parts[1])
                if task:
                    actions.append(f"Tapşırıq tamamlandı: {task['title']}")

            elif cmd == "update" and len(parts) >= 3:
                task = self.update_task(person_id, parts[1], status=parts[2])
                if task:
                    actions.append(f"Tapşırıq yeniləndi: {task['title']} → {parts[2]}")

            elif cmd == "note" and len(parts) >= 3:
                task = self.update_task(person_id, parts[1], notes=parts[2])
                if task:
                    actions.append(f"Qeyd əlavə edildi: {task['title']}")

        return actions
