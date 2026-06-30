"""
Attendance Event Writer
=======================
Appends timestamped entries to a daily CSV file.
Duplicate entries within a configurable cooldown window are suppressed.

Log format
----------
timestamp, name, event, confidence
"""

import csv
import os
from datetime import datetime, date


class AttendanceWriter:
    def __init__(self, log_dir="attendance_logs", cooldown_seconds=300):
        self.log_dir = log_dir
        self.cooldown = cooldown_seconds
        self.last_logged: dict[str, datetime] = {}
        os.makedirs(log_dir, exist_ok=True)

    # ── internal ────────────────────────────────────────────
    def _log_path(self):
        return os.path.join(self.log_dir, f"attendance_{date.today().isoformat()}.csv")

    # ── public API ──────────────────────────────────────────
    def log_entry(self, name, confidence=None):
        """
        Record an attendance event.

        Returns True if the event was written, False if suppressed by cooldown.
        """
        now = datetime.now()

        if name in self.last_logged:
            elapsed = (now - self.last_logged[name]).total_seconds()
            if elapsed < self.cooldown:
                return False

        self.last_logged[name] = now

        log_path = self._log_path()
        write_header = not os.path.exists(log_path)

        with open(log_path, "a", newline="") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(["timestamp", "name", "event", "confidence"])
            writer.writerow([
                now.isoformat(),
                name,
                "entry",
                f"{confidence:.4f}" if confidence is not None else "",
            ])

        print(f"[ATTENDANCE] {name} logged at {now.strftime('%H:%M:%S')}")
        return True
