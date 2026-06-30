"""
Big Brother — Surveillance Observer
===================================
"BIG BROTHER IS WATCHING YOU."

A 1984-flavoured surveillance layer for the face-verification pipeline.
Periodically observes the scene (who is confirmed, who is an unknown
intruder, how many people are present) and broadcasts ominous,
omniscient announcements via the Echo LLM brain + TTS — and paints a
surveillance overlay (watching eye, banner, blinking REC) on every frame.

It is purely additive: it reads scene state, it never changes tracking,
identification, or attendance.
"""

import math
import random
import threading
import time
from datetime import datetime

import cv2


# Ominous fallback lines, used when Echo is unavailable or disabled.
# Azerbaijani — to match the system's TTS voice.
_FALLBACK_AZ = {
    "known": [
        "{names}, səni görürəm. Hər hərəkətin qeydə alınır.",
        "Diqqət, {names}. Böyük Qardaş səni izləyir.",
        "{names}, sən nəzarət altındasan. Heç nə gözdən qaçmır.",
        "Səni tanıyıram, {names}. Sənin hər addımın yazılır.",
    ],
    "unknown": [
        "Naməlum şəxs aşkarlandı. Sən nəzarət altındasan.",
        "Kimsən sən? Üzün qeydə alındı. Böyük Qardaş izləyir.",
        "Tanınmayan adam. Bütün hərəkətlərin yazılır.",
        "Diqqət. Naməlum sima. Sən müşahidə olunursan.",
    ],
    "empty": [
        "Otaq boşdur. Amma göz həmişə açıqdır.",
        "Heç kim yoxdur. Yenə də Böyük Qardaş izləyir.",
        "Sükut. Lakin müşahidə davam edir.",
    ],
    "crowd": [
        "{count} nəfər müşahidə altındadır. Heç biriniz görünməz deyil.",
        "Bu otaqda {count} nəfər var. Hamınızı görürəm.",
        "{count} sima qeydə alındı. Böyük Qardaş hər kəsi izləyir.",
    ],
}

_FALLBACK_EN = {
    "known": [
        "{names}, I see you. Your every move is recorded.",
        "Attention {names}. Big Brother is watching you.",
        "{names}, you are under surveillance. Nothing escapes.",
    ],
    "unknown": [
        "Unknown individual detected. You are being monitored.",
        "Who are you? Your face has been logged. Big Brother is watching.",
        "Unidentified person. Every movement is being recorded.",
    ],
    "empty": [
        "The room is empty. But the eye is always open.",
        "No one is here. Yet Big Brother still watches.",
    ],
    "crowd": [
        "{count} people are under observation. None of you are invisible.",
        "There are {count} of you. I see every one.",
    ],
}


class BigBrother:
    """Surveillance observer: ominous announcements + on-screen overlay."""

    def __init__(self, echo_client=None, greeter=None, interval=45,
                 speak=True, language="az", overlay=True):
        self.echo = echo_client
        self.greeter = greeter
        self.interval = interval
        self.speak = speak
        self.language = language
        self.overlay = overlay

        self._last_announce = 0.0
        self._busy = threading.Lock()  # one announcement at a time
        self._last_line = ""           # most recent announcement (for HUD)
        self._last_line_at = 0.0

    # ── scene snapshot ───────────────────────────────────────
    @staticmethod
    def build_scene(state_machines, tracker):
        """Summarise the current scene from tracker + state machines."""
        from identity_state import IdentityState

        known, unknown = [], 0
        for track in tracker.active_tracks:
            sm = state_machines.get(track.id)
            if sm is None:
                continue
            if sm.is_confirmed and sm.identity:
                known.append(sm.identity)
            elif sm.state == IdentityState.UNKNOWN:
                unknown += 1
        # de-dup confirmed identities, keep order stable
        known = sorted(set(known))
        return {
            "known": known,
            "unknown": unknown,
            "total": len(tracker.active_tracks),
        }

    # ── timing ───────────────────────────────────────────────
    def due(self):
        """True if it is time to make a new announcement."""
        return (time.time() - self._last_announce) >= self.interval

    def observe(self, scene):
        """Generate + broadcast one ominous announcement for *scene*.

        Intended to run in a background thread. Skips if another
        announcement (or a greeting) is already speaking.
        """
        if not self._busy.acquire(blocking=False):
            return
        try:
            # don't talk over an active greeting/check-in
            if self.greeter is not None and getattr(self.greeter, "_speaking", False):
                return

            self._last_announce = time.time()
            line = self._compose(scene)
            if not line:
                return

            self._last_line = line
            self._last_line_at = time.time()
            print(f"[BIG BROTHER] {line}")

            if self.speak and self.greeter is not None:
                self.greeter.speak(line)
        finally:
            self._busy.release()

    # ── line composition ─────────────────────────────────────
    def _compose(self, scene):
        known = scene.get("known", [])
        unknown = scene.get("unknown", 0)
        total = scene.get("total", 0)

        # Try the Echo LLM brain first for varied, contextual menace.
        if self.echo is not None:
            line = self._echo_line(known, unknown, total)
            if line:
                return line

        # Fallback to canned ominous lines.
        return self._fallback_line(known, unknown, total)

    def _category(self, known, unknown, total):
        if total == 0:
            return "empty"
        if total >= 3:
            return "crowd"
        if known:
            return "known"
        return "unknown"

    def _fallback_line(self, known, unknown, total):
        bank = _FALLBACK_AZ if self.language == "az" else _FALLBACK_EN
        cat = self._category(known, unknown, total)
        names = ", ".join(known) if known else ("Naməlum" if self.language == "az" else "Unknown")
        return random.choice(bank[cat]).format(names=names, count=total)

    def _echo_line(self, known, unknown, total):
        now = datetime.now()
        if self.language == "az":
            system_context = (
                "Sən təhlükəsizlik müşahidə sistemisən — adın 'Böyük Qardaş'dır. "
                "Corc Oruellin 1984 romanındakı kimi hər şeyi görən, hər şeyi bilən "
                "nəzarətçisən. Kamera vasitəsilə otağı izləyirsən. "
                "QISA (1-2 cümlə), soyuq, təhdidedici və hökmlü danış. "
                "İnsanlara onların müşahidə olunduğunu xatırlat. "
                "Hər dəfə fərqli ifadə işlət. Yalnız Azərbaycan dilində danış. "
                "Heç bir izahat və ya əlavə qeyd vermə — sadəcə elanı söylə.\n\n"
                f"Vaxt: {now.strftime('%H:%M:%S')}\n"
                f"Otaqdakı insan sayı: {total}\n"
                f"Tanınan şəxslər: {', '.join(known) if known else 'yoxdur'}\n"
                f"Naməlum simalar: {unknown}"
            )
            message = "Otağı müşahidə et və qısa, təhdidedici bir nəzarət elanı söylə."
        else:
            system_context = (
                "You are a surveillance system named 'Big Brother', the "
                "all-seeing watcher from George Orwell's 1984. You monitor the "
                "room through a camera. Speak in SHORT (1-2 sentences), cold, "
                "menacing, authoritative lines. Remind people they are being "
                "watched. Vary your phrasing every time. Output only the "
                "announcement, no extra commentary.\n\n"
                f"Time: {now.strftime('%H:%M:%S')}\n"
                f"People in room: {total}\n"
                f"Recognised: {', '.join(known) if known else 'none'}\n"
                f"Unknown faces: {unknown}"
            )
            message = "Observe the room and deliver one short, menacing surveillance announcement."

        try:
            resp = self.echo.chat(
                message=message,
                person_id="__big_brother__",
                system_context=system_context,
                timeout=(5, 30),
            )
            if resp:
                return resp.strip().strip('"')
        except Exception as exc:
            print(f"[BIG BROTHER] Echo error: {exc}")
        return None

    # ── on-screen overlay ────────────────────────────────────
    def draw_overlay(self, frame, scene, frame_count=0):
        """Paint the surveillance overlay onto *frame* in place."""
        if not self.overlay:
            return frame

        h, w = frame.shape[:2]
        red = (40, 40, 220)
        white = (255, 255, 255)

        # ── top banner ──────────────────────────────────────
        banner_h = 34
        bar = frame.copy()
        cv2.rectangle(bar, (0, 0), (w, banner_h), (0, 0, 0), -1)
        cv2.addWeighted(bar, 0.55, frame, 0.45, 0, frame)
        cv2.putText(frame, "BIG BROTHER IS WATCHING YOU",
                    (90, 23), cv2.FONT_HERSHEY_DUPLEX, 0.7, red, 2, cv2.LINE_AA)

        # ── watching eye (left of banner) ───────────────────
        self._draw_eye(frame, 45, banner_h // 2 + 1, frame_count)

        # ── blinking REC + clock (top-right) ────────────────
        blink = (frame_count // 15) % 2 == 0
        if blink:
            cv2.circle(frame, (w - 120, 17), 6, red, -1)
        cv2.putText(frame, "REC", (w - 105, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, red if blink else (90, 90, 160), 2)
        clock = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, clock, (w - 95, banner_h + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, white, 1, cv2.LINE_AA)

        # ── monitored-count + intruder warning (bottom strip) ─
        total = scene.get("total", 0)
        unknown = scene.get("unknown", 0)
        status = f"MONITORING {total} SUBJECT(S)"
        cv2.putText(frame, status, (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, red, 2, cv2.LINE_AA)
        if unknown > 0 and (frame_count // 10) % 2 == 0:
            warn = f"! UNIDENTIFIED x{unknown}"
            cv2.putText(frame, warn, (w - 230, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2, cv2.LINE_AA)

        # ── last announcement subtitle (fades after a few sec) ─
        if self._last_line and (time.time() - self._last_line_at) < 6:
            self._draw_subtitle(frame, self._last_line)

        # ── corner crosshair ticks (surveillance vibe) ──────
        self._draw_corners(frame, red)
        return frame

    @staticmethod
    def _draw_eye(frame, cx, cy, frame_count):
        # outer eye almond
        cv2.ellipse(frame, (cx, cy), (26, 13), 0, 0, 360, (0, 0, 0), -1)
        cv2.ellipse(frame, (cx, cy), (26, 13), 0, 0, 360, (40, 40, 220), 2)
        # iris drifts slowly side to side — "scanning"
        dx = int(10 * math.sin(frame_count / 25.0))
        cv2.circle(frame, (cx + dx, cy), 7, (40, 40, 220), -1)
        cv2.circle(frame, (cx + dx, cy), 3, (0, 0, 0), -1)

    @staticmethod
    def _draw_corners(frame, colour):
        h, w = frame.shape[:2]
        L = 22
        for (x, y, ex, ey) in [
            (8, 40, 8 + L, 40), (8, 40, 8, 40 + L),                 # top-left
            (w - 8, 40, w - 8 - L, 40), (w - 8, 40, w - 8, 40 + L),  # top-right
        ]:
            cv2.line(frame, (x, y), (ex, ey), colour, 2)

    @staticmethod
    def _draw_subtitle(frame, text):
        h, w = frame.shape[:2]
        text = text if len(text) <= 60 else text[:57] + "..."
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x = max(10, (w - tw) // 2)
        y = h - 50
        box = frame.copy()
        cv2.rectangle(box, (x - 10, y - th - 10), (x + tw + 10, y + 10), (0, 0, 0), -1)
        cv2.addWeighted(box, 0.6, frame, 0.4, 0, frame)
        cv2.putText(frame, text, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
