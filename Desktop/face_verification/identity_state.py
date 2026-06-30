"""
Identity State Machine
======================
Tracks the confidence lifecycle of a single face:

    UNKNOWN ──match──▶ TENTATIVE ──N consecutive──▶ CONFIRMED
       ▲                   │                            │
       └───mismatch────────┘                            │
                                                        ▼
    (removed) ◀──timeout── LOST ◀──tracker lost─────────┘
                            │
                            └──re-match──▶ CONFIRMED
"""

from enum import Enum
import time


class IdentityState(Enum):
    UNKNOWN = "unknown"
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"


class IdentityStateMachine:
    def __init__(self, confirm_threshold=3, lost_timeout=5.0):
        self.state = IdentityState.UNKNOWN
        self.identity = None
        self.tentative_identity = None
        self.consecutive_matches = 0
        self.confirm_threshold = confirm_threshold
        self.lost_timeout = lost_timeout
        self.last_seen_time = time.time()
        self.confirmed_time = None
        self._just_confirmed = False

    # ── core transition logic ───────────────────────────────
    def update(self, matched_identity):
        """Feed the latest identification result (name or None)."""
        self._just_confirmed = False
        self.last_seen_time = time.time()

        if self.state == IdentityState.UNKNOWN:
            if matched_identity:
                self.tentative_identity = matched_identity
                self.consecutive_matches = 1
                self.state = IdentityState.TENTATIVE

        elif self.state == IdentityState.TENTATIVE:
            if matched_identity == self.tentative_identity:
                self.consecutive_matches += 1
                if self.consecutive_matches >= self.confirm_threshold:
                    self.identity = self.tentative_identity
                    self.state = IdentityState.CONFIRMED
                    self.confirmed_time = time.time()
                    self._just_confirmed = True
            else:
                # mismatch → restart
                self.consecutive_matches = 0
                self.tentative_identity = matched_identity
                if matched_identity:
                    self.consecutive_matches = 1
                    self.state = IdentityState.TENTATIVE
                else:
                    self.state = IdentityState.UNKNOWN

        elif self.state == IdentityState.CONFIRMED:
            pass  # stay confirmed while visible

        elif self.state == IdentityState.LOST:
            if matched_identity == self.identity:
                self.state = IdentityState.CONFIRMED
                self._just_confirmed = True
            elif matched_identity:
                self.tentative_identity = matched_identity
                self.consecutive_matches = 1
                self.state = IdentityState.TENTATIVE

    def mark_lost(self):
        if self.state in (IdentityState.CONFIRMED, IdentityState.TENTATIVE):
            self.state = IdentityState.LOST

    # ── convenience properties ──────────────────────────────
    @property
    def just_confirmed(self):
        return self._just_confirmed

    @property
    def is_confirmed(self):
        return self.state == IdentityState.CONFIRMED

    @property
    def display_name(self):
        if self.state == IdentityState.CONFIRMED:
            return self.identity
        if self.state == IdentityState.TENTATIVE:
            return f"?{self.tentative_identity}"
        return "Unknown"
