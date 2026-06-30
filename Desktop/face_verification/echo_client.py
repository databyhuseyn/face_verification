"""
Echo LLM Client
================
Wrapper for the Echo (Coze-compatible) chat API with streaming support
and per-person conversation memory.
"""

import json
import os
import time
import threading
import requests
from datetime import datetime
from pathlib import Path


class EchoClient:
    """Client for the Echo LLM API — the brain of the office assistant."""

    def __init__(self, api_url, api_token, bot_id, user_id,
                 memory_file="echo_memory.json", max_memory_per_person=20):
        self.api_url = api_url
        self.api_token = api_token
        self.bot_id = bot_id
        self.user_id = user_id
        self.memory_file = Path(__file__).parent / memory_file
        self.max_memory = max_memory_per_person
        self._lock = threading.Lock()

        # per-person conversation IDs for continuity
        self._conversations: dict[str, str] = {}
        self._memory = self._load_memory()

    # ── memory persistence ────────────────────────────────
    def _load_memory(self) -> dict:
        if self.memory_file.exists():
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_memory(self):
        with self._lock:
            with open(self.memory_file, "w", encoding="utf-8") as f:
                json.dump(self._memory, f, ensure_ascii=False, indent=2)

    def _add_to_memory(self, person_id: str, role: str, content: str):
        if person_id not in self._memory:
            self._memory[person_id] = []
        self._memory[person_id].append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        })
        # trim old messages
        if len(self._memory[person_id]) > self.max_memory:
            self._memory[person_id] = self._memory[person_id][-self.max_memory:]
        self._save_memory()

    def get_conversation_history(self, person_id: str) -> list[dict]:
        """Get recent conversation history for a person."""
        return self._memory.get(person_id, [])

    # ── API call ──────────────────────────────────────────
    def chat(self, message: str, person_id: str = None,
             system_context: str = None, stream: bool = True,
             timeout: tuple = (5, 60)) -> str:
        """
        Send a message to Echo and return the full response.

        Args:
            message: User message text
            person_id: Person ID for memory tracking
            system_context: Additional context to prepend
            stream: Use streaming (recommended)
            timeout: (connect, read) timeout in seconds
        Returns:
            Full response text from Echo
        """
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }

        # Build the message with context
        full_message = ""
        if system_context:
            full_message += system_context + "\n\n"
        full_message += message

        payload = {
            "bot_id": self.bot_id,
            "user_id": self.user_id,
            "stream": stream,
            "additional_messages": [
                {
                    "role": "user",
                    "content": full_message,
                    "content_type": "text",
                }
            ],
        }

        # Include conversation_id for continuity if we have one
        conv_id = self._conversations.get(person_id) if person_id else None
        if conv_id:
            payload["conversation_id"] = conv_id

        try:
            response_text = ""

            if stream:
                with requests.post(
                    self.api_url, headers=headers, json=payload,
                    stream=True, timeout=timeout,
                ) as resp:
                    resp.raise_for_status()
                    resp.encoding = "utf-8"

                    for line in resp.iter_lines(decode_unicode=True):
                        if not line:
                            continue

                        # SSE format: "event:..." or "data:{json}"
                        if line.startswith("event:"):
                            continue

                        data_str = line
                        if data_str.startswith("data:"):
                            data_str = data_str[5:].strip()

                        if not data_str:
                            continue

                        try:
                            msg = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        msg_type = msg.get("type", "")
                        role = msg.get("role", "")

                        # Extract conversation_id for future continuity
                        if msg.get("conversation_id") and person_id:
                            self._conversations[person_id] = msg["conversation_id"]

                        # Only collect "answer" type messages (not "verbose")
                        if role == "assistant" and msg_type == "answer":
                            content = msg.get("content", "")
                            if content:
                                # The completed message has the full text
                                response_text = content

            else:
                resp = requests.post(
                    self.api_url, headers=headers, json=payload,
                    timeout=timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                response_text = data.get("content", "")

            # Store in memory
            if person_id and message:
                self._add_to_memory(person_id, "user", message)
            if person_id and response_text:
                self._add_to_memory(person_id, "assistant", response_text)

            return response_text

        except requests.exceptions.Timeout:
            print("[ECHO] Request timed out")
            return ""
        except requests.exceptions.RequestException as exc:
            print(f"[ECHO] Request failed: {exc}")
            return ""
        except Exception as exc:
            print(f"[ECHO] Unexpected error: {exc}")
            return ""

    # ── convenience methods ───────────────────────────────
    def greet_person(self, person_id: str, person_context: str,
                     event_type: str = "arrival") -> str:
        """
        Generate a contextual greeting for a recognized person.

        Args:
            person_id: The person's enrollment ID
            person_context: Metadata string from GreetingSystem.get_person_context()
            event_type: "arrival", "departure", "return", etc.
        Returns:
            Greeting text from Echo
        """
        now = datetime.now()
        time_str = now.strftime("%H:%M")
        date_str = now.strftime("%Y-%m-%d, %A")

        # Build recent interaction summary
        history = self.get_conversation_history(person_id)
        history_summary = ""
        if history:
            recent = history[-6:]  # last 3 exchanges
            history_lines = []
            for h in recent:
                ts = h.get("timestamp", "")[:16]
                role_label = "Sən" if h["role"] == "assistant" else person_id
                history_lines.append(f"[{ts}] {role_label}: {h['content'][:100]}")
            history_summary = "\n".join(history_lines)

        system_context = (
            "Sən ofis köməkçisisən. Sənin adın Echo-dur. "
            "Sən Azərbaycan dilində danışırsan. "
            "Kameramız vasitəsilə insanları tanıyırıq və sən onları qarşılayırsan. "
            "Qısa, isti və şəxsi salamlama yarat (1-3 cümlə). "
            "Təbii ol, hər dəfə fərqli danış.\n\n"
            f"Tarix: {date_str}\n"
            f"Vaxt: {time_str}\n"
            f"Hadisə: {'Ofisə gəliş' if event_type == 'arrival' else event_type}\n\n"
            f"Şəxs haqqında:\n{person_context}"
        )

        if history_summary:
            system_context += f"\n\nSon söhbətlər:\n{history_summary}"

        message = f"{person_id} ofisə daxil oldu. Onu salamla."

        return self.chat(
            message=message,
            person_id=person_id,
            system_context=system_context,
            timeout=(5, 30),
        )

    def check_in(self, person_id: str, person_context: str,
                 tasks_context: str = "") -> str:
        """
        Proactive check-in — ask the person about progress, mood, etc.
        Called periodically while the person is visible in the office.
        """
        now = datetime.now()
        time_str = now.strftime("%H:%M")
        date_str = now.strftime("%Y-%m-%d, %A")

        history = self.get_conversation_history(person_id)
        history_summary = ""
        if history:
            recent = history[-6:]
            history_lines = []
            for h in recent:
                ts = h.get("timestamp", "")[:16]
                role_label = "Echo" if h["role"] == "assistant" else person_id
                history_lines.append(f"[{ts}] {role_label}: {h['content'][:150]}")
            history_summary = "\n".join(history_lines)

        system_context = (
            "Sən ofis köməkçisisən. Sənin adın Echo-dur. "
            "Sən Azərbaycan dilində danışırsan. "
            "Sən ofisdə insanlarla vaxtaşırı söhbət edirsən — onların əhvalını, "
            "işlərinin gedişatını soruşursan. Sən həm də tapşırıq menecersən.\n\n"
            "Qaydalar:\n"
            "- Qısa danış (1-3 cümlə). Təbii ol.\n"
            "- Hər dəfə fərqli sual ver — bezdirici olma.\n"
            "- Əgər tapşırıq əlavə etmək lazımdırsa, cavabına [TASK:add|başlıq|prioritet] yaz.\n"
            "- Əgər tapşırıq tamamlanıbsa, [TASK:done|task_id] yaz.\n"
            "- Əgər tapşırıq statusunu dəyişmək lazımdırsa, [TASK:update|task_id|status] yaz.\n"
            "- Status dəyərləri: todo, in_progress, blocked, done\n"
            "- Prioritet dəyərləri: high, medium, low\n\n"
            f"Tarix: {date_str}\n"
            f"Vaxt: {time_str}\n\n"
            f"Şəxs haqqında:\n{person_context}"
        )

        if tasks_context:
            system_context += f"\n\n{tasks_context}"

        if history_summary:
            system_context += f"\n\nSon söhbətlər:\n{history_summary}"

        prompts = [
            f"{person_id} hələ ofisdədir. Onun əhvalını soruş, işləri necə gedir.",
            f"{person_id} işləyir. Qısa bir söhbət başla — nə üzərində işlədiyini soruş.",
            f"{person_id} ilə vaxt keçir. Tapşırıqları ilə bağlı soruş, kömək lazımdırmı?",
            f"{person_id} ofisdədir. Motivasiya edici bir söz de, ya da tapşırıqlarını yoxla.",
        ]

        import random
        message = random.choice(prompts)

        return self.chat(
            message=message,
            person_id=person_id,
            system_context=system_context,
            timeout=(5, 30),
        )
