"""
Anti-Spoofing / Liveness Detection Module
==========================================
Detects presentation attacks (photos, videos, masks) to prevent unauthorized access.

Methods:
1. Texture analysis (LBP-based)
2. Moiré pattern detection (screen/print artifacts)
3. Depth cues from landmarks
4. Motion analysis (optional, requires temporal frames)

For production: consider dedicated models like FAS (Face Anti-Spoofing) or
commercial solutions. This is a lightweight heuristic-based approach.
"""

import cv2
import numpy as np
from collections import deque


class AntiSpoofingDetector:
    def __init__(self, threshold=0.5, history_size=5):
        """
        Parameters
        ----------
        threshold : float
            Liveness score threshold (0-1). Higher = stricter.
        history_size : int
            Number of frames to track for motion analysis.
        """
        self.threshold = threshold
        self.history_size = history_size
        self.landmark_history = {}  # track_id → deque of landmarks

    def check_liveness(self, frame, bbox, landmarks=None, track_id=None):
        """
        Returns (is_live, score, reason)
        
        Parameters
        ----------
        frame : np.ndarray
        bbox : [x1, y1, x2, y2]
        landmarks : np.ndarray (5, 2) or None
        track_id : int or None (for temporal analysis)
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        face_crop = frame[y1:y2, x1:x2]

        if face_crop.size == 0:
            return False, 0.0, "empty_crop"

        scores = []
        reasons = []

        # ── 1. Texture richness (LBP variance) ──────────────
        texture_score = self._check_texture(face_crop)
        scores.append(texture_score)
        if texture_score < 0.3:
            reasons.append("low_texture")

        # ── 2. Moiré pattern detection ──────────────────────
        moire_score = self._check_moire(face_crop)
        scores.append(moire_score)
        if moire_score < 0.3:
            reasons.append("moire_detected")

        # ── 3. Color distribution (skin tone analysis) ──────
        color_score = self._check_color_distribution(face_crop)
        scores.append(color_score)
        if color_score < 0.3:
            reasons.append("abnormal_color")

        # ── 4. Edge sharpness (print attacks have sharp edges) ─
        edge_score = self._check_edge_sharpness(face_crop)
        scores.append(edge_score)
        if edge_score < 0.3:
            reasons.append("sharp_edges")

        # ── 5. Motion analysis (if landmarks + track_id) ────
        if landmarks is not None and track_id is not None:
            motion_score = self._check_motion(landmarks, track_id)
            if motion_score is not None:
                scores.append(motion_score)
                if motion_score < 0.3:
                    reasons.append("no_motion")

        # aggregate score
        final_score = np.mean(scores)
        is_live = final_score >= self.threshold

        reason = ", ".join(reasons) if reasons else "ok"
        return is_live, final_score, reason

    # ══════════════════════════════════════════════════════════
    #  Individual checks
    # ══════════════════════════════════════════════════════════
    def _check_texture(self, face_crop):
        """
        LBP (Local Binary Pattern) variance.
        Real faces have rich micro-textures; printed photos are smoother.
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop
        # simple LBP approximation: gradient variance
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        variance = np.var(grad_x) + np.var(grad_y)
        # normalize to 0-1 (heuristic)
        score = min(1.0, variance / 5000.0)
        return score

    def _check_moire(self, face_crop):
        """
        Moiré patterns appear when photographing screens.
        Detect via FFT high-frequency components.
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop
        h, w = gray.shape
        if h < 32 or w < 32:
            return 1.0  # too small to analyze

        # FFT
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)

        # check for periodic peaks (moiré signature)
        cy, cx = h // 2, w // 2
        r = min(h, w) // 4
        center_region = magnitude[cy - r:cy + r, cx - r:cx + r]
        outer_region = magnitude.copy()
        outer_region[cy - r:cy + r, cx - r:cx + r] = 0

        center_energy = np.sum(center_region)
        outer_energy = np.sum(outer_region)
        ratio = center_energy / (outer_energy + 1e-6)

        # high ratio → natural, low ratio → moiré
        score = min(1.0, ratio / 10.0)
        return score

    def _check_color_distribution(self, face_crop):
        """
        Real skin has specific color distribution in YCrCb space.
        Printed photos often have color shifts.
        """
        ycrcb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]

        # skin tone heuristic: Cr in [133, 173], Cb in [77, 127]
        skin_mask = ((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127))
        skin_ratio = np.sum(skin_mask) / skin_mask.size

        return skin_ratio

    def _check_edge_sharpness(self, face_crop):
        """
        Printed photos have unnaturally sharp edges.
        Real faces have softer transitions.
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # high edge density → likely print
        score = 1.0 - min(1.0, edge_density / 0.3)
        return score

    def _check_motion(self, landmarks, track_id):
        """
        Real faces have micro-movements (eye blinks, slight head motion).
        Static photos don't move.
        """
        if track_id not in self.landmark_history:
            self.landmark_history[track_id] = deque(maxlen=self.history_size)

        self.landmark_history[track_id].append(landmarks.copy())

        if len(self.landmark_history[track_id]) < 3:
            return None  # not enough history

        # compute displacement variance
        history = np.array(list(self.landmark_history[track_id]))
        displacements = np.diff(history, axis=0)
        variance = np.var(displacements)

        # normalize (heuristic)
        score = min(1.0, variance / 10.0)
        return score

    def reset_track(self, track_id):
        """Clear history for a lost track."""
        if track_id in self.landmark_history:
            del self.landmark_history[track_id]
