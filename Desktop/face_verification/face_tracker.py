"""
Multi-object face tracker.
Uses IoU-based Hungarian matching on detection frames and
OpenCV KCF trackers for inter-frame tracking.
"""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


class Track:
    """Single tracked face."""

    def __init__(self, track_id, bbox, frame):
        """
        Parameters
        ----------
        track_id : int
        bbox     : list/tuple  (x, y, w, h)
        frame    : np.ndarray  BGR image used to init KCF
        """
        self.id = track_id
        self.bbox = list(bbox)
        self.tracker = cv2.TrackerKCF_create()
        self.tracker.init(frame, tuple(int(v) for v in bbox))
        self.age = 0
        self.hits = 1
        self.misses = 0
        self.embedding = None

    # ── inter-frame KCF update ──────────────────────────────
    def update_tracker(self, frame):
        success, box = self.tracker.update(frame)
        if success:
            self.bbox = [int(v) for v in box]
            self.age += 1
            return True
        self.misses += 1
        return False

    # ── re-initialise KCF with a fresh detection ────────────
    def reinit_tracker(self, frame, bbox):
        self.bbox = [int(v) for v in bbox]
        self.tracker = cv2.TrackerKCF_create()
        self.tracker.init(frame, tuple(int(v) for v in bbox))
        self.hits += 1
        self.misses = 0


# ════════════════════════════════════════════════════════════
class MultiObjectTracker:
    def __init__(self, iou_threshold=0.3, max_misses=15):
        self.tracks: dict[int, Track] = {}
        self.next_id = 0
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses

    # ── IoU helper ──────────────────────────────────────────
    @staticmethod
    def _iou(box1, box2):
        """Both boxes in (x, y, w, h) format."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        union = w1 * h1 + w2 * h2 - inter
        return inter / union if union > 0 else 0

    # ── detection-frame update ──────────────────────────────
    def update_with_detections(self, frame, detections):
        """
        Parameters
        ----------
        detections : list[dict]  each has 'bbox' in [x1, y1, x2, y2]
        """
        det_boxes = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            det_boxes.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1)))

        # Fast-path: no existing tracks → create all
        if not self.tracks:
            for box in det_boxes:
                self._create_track(box, frame)
            return

        # Fast-path: no detections → mark misses
        if not det_boxes:
            for track in self.tracks.values():
                track.misses += 1
            self._cleanup()
            return

        # Build IoU cost matrix  (tracks × detections)
        track_ids = list(self.tracks.keys())
        track_boxes = [self.tracks[tid].bbox for tid in track_ids]

        cost = np.zeros((len(track_boxes), len(det_boxes)))
        for i, tb in enumerate(track_boxes):
            for j, db in enumerate(det_boxes):
                cost[i, j] = 1.0 - self._iou(tb, db)

        row_idx, col_idx = linear_sum_assignment(cost)

        matched_tracks, matched_dets = set(), set()
        for r, c in zip(row_idx, col_idx):
            if cost[r, c] < (1.0 - self.iou_threshold):
                tid = track_ids[r]
                self.tracks[tid].reinit_tracker(frame, det_boxes[c])
                matched_tracks.add(tid)
                matched_dets.add(c)

        for tid in track_ids:
            if tid not in matched_tracks:
                self.tracks[tid].misses += 1

        for j, box in enumerate(det_boxes):
            if j not in matched_dets:
                self._create_track(box, frame)

        self._cleanup()

    # ── inter-frame KCF update ──────────────────────────────
    def update_tracking(self, frame):
        for track in self.tracks.values():
            if not track.update_tracker(frame):
                pass  # misses already incremented inside Track
        self._cleanup()

    # ── helpers ─────────────────────────────────────────────
    def _create_track(self, bbox, frame):
        track = Track(self.next_id, bbox, frame)
        self.tracks[self.next_id] = track
        self.next_id += 1

    def _cleanup(self):
        dead = [tid for tid, t in self.tracks.items() if t.misses > self.max_misses]
        for tid in dead:
            del self.tracks[tid]

    @property
    def active_tracks(self):
        return list(self.tracks.values())
