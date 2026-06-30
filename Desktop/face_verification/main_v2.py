"""
Production-Grade Face Verification & Anti-Spoofing System
==========================================================
[Camera Stream]
      ↓
[RetinaFace Detector (GPU)]
      ↓
[Quality Filtering] ← blur, size, pose checks
      ↓
[Anti-Spoofing] ← liveness detection (CRITICAL)
      ↓
[Face Tracker (Multi-Object)]
      ↓
[ArcFace Embedding (GPU, 512-d)]
      ↓
[FAISS Similarity Search]
      ↓
[Identity State Machine]
      ↓
[Attendance Writer]
      ↓
[Greeting System]
"""

import cv2
import time
import threading
import os
from datetime import datetime

from config import (
    USE_GPU, GPU_ID,
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT,
    DETECT_EVERY_N_FRAMES, DET_SIZE, DET_SCORE_THRESHOLD, DET_SCALE,
    USE_ARCFACE, DLIB_RECOGNITION_MODEL, DLIB_SHAPE_PREDICTOR,
    KNOWN_FACES_DIR, KNOWN_FACES_DB,
    IOU_THRESHOLD, MAX_MISSES,
    EMBEDDING_INTERVAL, MATCH_THRESHOLD, MATCH_THRESHOLD_DLIB,
    USE_FAISS, EMBEDDING_CACHE_SIZE,
    CONFIRM_THRESHOLD, LOST_TIMEOUT,
    ATTENDANCE_LOG_DIR, ATTENDANCE_COOLDOWN,
    USE_TTS, USE_LLM, OPENAI_API_KEY, GREETING_COOLDOWN,
    MIN_FACE_SIZE, MAX_BLUR_VARIANCE, MAX_YAW_ANGLE, MAX_PITCH_ANGLE, MAX_ROLL_ANGLE,
    USE_ANTI_SPOOFING, LIVENESS_THRESHOLD, REQUIRE_LIVENESS_FOR_CONFIRM,
    CAPTURE_SPOOF_ATTEMPTS, SPOOF_CAPTURES_DIR,
    USE_THREADED_PIPELINE,
)
from face_detector import RetinaFaceDetector
from face_tracker import MultiObjectTracker
from face_embedder_v2 import FaceEmbedderV2
from anti_spoofing import AntiSpoofingDetector
from identity_state import IdentityStateMachine, IdentityState
from attendance_writer import AttendanceWriter
from greeting_system import GreetingSystem


def _xywh_to_xyxy(bbox):
    """Convert tracker (x, y, w, h) to (x1, y1, x2, y2)."""
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


# ── colour palette ──────────────────────────────────────────
STATE_COLOURS = {
    IdentityState.CONFIRMED: (0, 255, 0),
    IdentityState.TENTATIVE: (0, 255, 255),
    IdentityState.UNKNOWN: (0, 0, 255),
    IdentityState.LOST: (128, 128, 128),
}


# ════════════════════════════════════════════════════════════
#  Threaded Pipeline Worker
# ════════════════════════════════════════════════════════════
class PipelineWorker:
    def __init__(self, detector, embedder, anti_spoof):
        self.detector = detector
        self.embedder = embedder
        self.anti_spoof = anti_spoof

        self._lock = threading.Lock()
        self._frame = None
        self._frame_ready = threading.Event()
        self._result_ready = threading.Event()

        self._detections = []
        self._embed_results = {}  # track_id → (name, score, embedding, quality_ok, liveness_ok, liveness_score)
        self._track_boxes = {}
        self._tracks_need_embed = {}

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame, track_boxes, tracks_need_embed):
        with self._lock:
            self._frame = frame.copy()
            self._track_boxes = dict(track_boxes)
            self._tracks_need_embed = dict(tracks_need_embed)
        self._frame_ready.set()

    def fetch(self):
        if not self._result_ready.is_set():
            return None
        self._result_ready.clear()
        with self._lock:
            return self._detections, self._embed_results

    def stop(self):
        self._running = False
        self._frame_ready.set()
        self._thread.join(timeout=2)

    def _loop(self):
        while self._running:
            self._frame_ready.wait()
            self._frame_ready.clear()
            if not self._running:
                break

            with self._lock:
                frame = self._frame
                track_boxes = dict(self._track_boxes)
                need_embed = dict(self._tracks_need_embed)

            # detection (returns bbox + aligned embeddings)
            detections = self.detector.detect(frame)

            # build a map of detection embeddings by bbox proximity
            det_embeddings = {}  # tid → embedding from detection
            for det in detections:
                det_emb = det.get("embedding")
                if det_emb is None:
                    continue
                det_bbox = det["bbox"]
                dx1, dy1, dx2, dy2 = det_bbox
                for tid, (bbox, _) in track_boxes.items():
                    tx, ty, tw, th = bbox
                    if abs(dx1 - tx) < 30 and abs(dy1 - ty) < 30:
                        det_embeddings[tid] = det_emb
                        break

            # embedding + quality + anti-spoofing
            embed_results = {}
            for tid, (bbox_xywh, landmarks) in track_boxes.items():
                if not need_embed.get(tid, False):
                    continue

                bbox_xyxy = _xywh_to_xyxy(bbox_xywh)
                try:
                    # quality check
                    quality_ok, quality_reason = self.embedder.check_quality(
                        frame, bbox_xyxy, landmarks
                    )

                    # liveness check
                    liveness_ok, liveness_score, liveness_reason = True, 1.0, "ok"
                    if USE_ANTI_SPOOFING:
                        liveness_ok, liveness_score, liveness_reason = self.anti_spoof.check_liveness(
                            frame, bbox_xyxy, landmarks, tid
                        )

                    if quality_ok:
                        # prefer aligned embedding from detection
                        emb = det_embeddings.get(tid)
                        if emb is None:
                            emb = self.embedder.compute_embedding(frame, bbox_xyxy)
                        name, match_score = self.embedder.identify(emb)
                        embed_results[tid] = (
                            name, match_score, emb,
                            quality_ok, liveness_ok, liveness_score
                        )
                    else:
                        embed_results[tid] = (
                            None, 0.0, None,
                            False, liveness_ok, liveness_score
                        )

                except Exception as e:
                    print(f"[WORKER] Embedding error for track {tid}: {e}")

            with self._lock:
                self._detections = detections
                self._embed_results = embed_results
            self._result_ready.set()


# ════════════════════════════════════════════════════════════
def main():
    # ════════════ 1. Initialize ═════════════════════════════
    gpu_label = "GPU" if USE_GPU else "CPU"
    emb_label = "ArcFace" if USE_ARCFACE else "dlib"
    print(f"[INIT] RetinaFace ({gpu_label}) + {emb_label} embeddings")
    
    detector = RetinaFaceDetector(
        det_size=DET_SIZE, score_threshold=DET_SCORE_THRESHOLD,
        use_gpu=USE_GPU, gpu_id=GPU_ID, scale=DET_SCALE,
    )

    threshold = MATCH_THRESHOLD if USE_ARCFACE else MATCH_THRESHOLD_DLIB
    embedder = FaceEmbedderV2(
        detector_app=detector.app,
        known_faces_dir=KNOWN_FACES_DIR,
        known_faces_db=KNOWN_FACES_DB,
        use_arcface=USE_ARCFACE,
        use_faiss=USE_FAISS,
        embedding_cache_size=EMBEDDING_CACHE_SIZE,
        match_threshold=threshold,
        min_face_size=MIN_FACE_SIZE,
        max_blur_variance=MAX_BLUR_VARIANCE,
        max_yaw=MAX_YAW_ANGLE,
        max_pitch=MAX_PITCH_ANGLE,
        max_roll=MAX_ROLL_ANGLE,
        dlib_model_path=DLIB_RECOGNITION_MODEL,
        dlib_predictor_path=DLIB_SHAPE_PREDICTOR,
    )

    anti_spoof = AntiSpoofingDetector(threshold=LIVENESS_THRESHOLD)

    tracker = MultiObjectTracker(iou_threshold=IOU_THRESHOLD, max_misses=MAX_MISSES)

    attendance = AttendanceWriter(
        log_dir=ATTENDANCE_LOG_DIR, cooldown_seconds=ATTENDANCE_COOLDOWN,
    )

    greeter = GreetingSystem(
        use_tts=USE_TTS, use_llm=USE_LLM,
        openai_api_key=OPENAI_API_KEY, cooldown=GREETING_COOLDOWN,
    )

    # spoof capture setup
    if CAPTURE_SPOOF_ATTEMPTS:
        os.makedirs(SPOOF_CAPTURES_DIR, exist_ok=True)
        print(f"[SECURITY] Spoof capture enabled → {SPOOF_CAPTURES_DIR}/")

    state_machines = {}
    active_greeting = None
    greeting_display_until = 0.0

    # track metadata
    track_quality = {}  # track_id → quality_ok
    track_liveness = {}  # track_id → (liveness_ok, score)
    spoof_captured = set()  # track_ids already captured to avoid duplicates

    worker = None
    if USE_THREADED_PIPELINE:
        worker = PipelineWorker(detector, embedder, anti_spoof)
        print("[INIT] Threaded pipeline enabled")

    # ════════════ 2. Camera ═════════════════════════════════
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    frame_count = 0
    prev_time = 0.0
    embed_cycle = 0

    print(f"[READY] Anti-spoofing: {'ON' if USE_ANTI_SPOOFING else 'OFF'}")
    print("[READY] Press 'q' to quit.\n")

    # ════════════ 3. Main Loop ══════════════════════════════
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # ─────────────────────────────────────────────────
            #  THREADED PATH
            # ─────────────────────────────────────────────────
            if worker:
                if frame_count % DETECT_EVERY_N_FRAMES == 0:
                    embed_cycle += 1
                    track_data = {}
                    needs = {}
                    for t in tracker.active_tracks:
                        sm = state_machines.get(t.id)
                        landmarks = getattr(t, 'landmarks', None)
                        track_data[t.id] = (t.bbox, landmarks)
                        needs[t.id] = (
                            t.embedding is None
                            or (sm is not None and not sm.is_confirmed
                                and embed_cycle % EMBEDDING_INTERVAL == 0)
                        )
                    worker.submit(frame, track_data, needs)

                result = worker.fetch()
                if result is not None:
                    detections, embed_results = result
                    tracker.update_with_detections(frame, detections)

                    # store landmarks on tracks
                    for det in detections:
                        for t in tracker.active_tracks:
                            bbox_det = det["bbox"]
                            x1, y1, x2, y2 = bbox_det
                            tx, ty, tw, th = t.bbox
                            if abs(x1 - tx) < 20 and abs(y1 - ty) < 20:
                                t.landmarks = det.get("landmarks")
                                break

                    for tid, (name, score, emb, quality_ok, liveness_ok, liveness_score) in embed_results.items():
                        track_quality[tid] = quality_ok
                        track_liveness[tid] = (liveness_ok, liveness_score)

                        if tid not in state_machines:
                            state_machines[tid] = IdentityStateMachine(
                                confirm_threshold=CONFIRM_THRESHOLD,
                                lost_timeout=LOST_TIMEOUT,
                            )

                        track = tracker.tracks.get(tid)
                        if track and emb is not None:
                            track.embedding = emb

                        sm = state_machines[tid]

                        # block confirmation if liveness fails
                        if REQUIRE_LIVENESS_FOR_CONFIRM and not liveness_ok:
                            name = None

                        sm.update(name)

                        if sm.just_confirmed and name:
                            embedder.add_to_cache(name, emb)
                            logged = attendance.log_entry(name, confidence=score)
                            if logged:
                                msg = greeter.greet(name)
                                if msg:
                                    active_greeting = msg
                                    greeting_display_until = time.time() + 4.0
                else:
                    tracker.update_tracking(frame)

            # ─────────────────────────────────────────────────
            #  SYNCHRONOUS PATH
            # ─────────────────────────────────────────────────
            else:
                last_det_embeddings = {}
                if frame_count % DETECT_EVERY_N_FRAMES == 0:
                    detections = detector.detect(frame)
                    tracker.update_with_detections(frame, detections)
                    embed_cycle += 1

                    for det in detections:
                        for t in tracker.active_tracks:
                            bbox_det = det["bbox"]
                            x1, y1, x2, y2 = bbox_det
                            tx, ty, tw, th = t.bbox
                            if abs(x1 - tx) < 30 and abs(y1 - ty) < 30:
                                t.landmarks = det.get("landmarks")
                                if det.get("embedding") is not None:
                                    last_det_embeddings[t.id] = det["embedding"]
                                break
                else:
                    tracker.update_tracking(frame)

                for track in tracker.active_tracks:
                    if track.id not in state_machines:
                        state_machines[track.id] = IdentityStateMachine(
                            confirm_threshold=CONFIRM_THRESHOLD,
                            lost_timeout=LOST_TIMEOUT,
                        )
                    sm = state_machines[track.id]
                    should_embed = (
                        track.embedding is None
                        or (not sm.is_confirmed and embed_cycle % EMBEDDING_INTERVAL == 0)
                    )
                    if should_embed and frame_count % DETECT_EVERY_N_FRAMES == 0:
                        try:
                            bbox_xyxy = _xywh_to_xyxy(track.bbox)
                            landmarks = getattr(track, 'landmarks', None)
                            quality_ok, _ = embedder.check_quality(frame, bbox_xyxy, landmarks)
                            track_quality[track.id] = quality_ok

                            liveness_ok, liveness_score, _ = True, 1.0, "ok"
                            if USE_ANTI_SPOOFING:
                                liveness_ok, liveness_score, _ = anti_spoof.check_liveness(
                                    frame, bbox_xyxy, landmarks, track.id
                                )
                            track_liveness[track.id] = (liveness_ok, liveness_score)

                            if quality_ok:
                                # prefer aligned embedding from detection
                                embedding = last_det_embeddings.get(track.id)
                                if embedding is None:
                                    embedding = embedder.compute_embedding(frame, bbox_xyxy)
                                track.embedding = embedding
                                name, match_score = embedder.identify(embedding)

                                if REQUIRE_LIVENESS_FOR_CONFIRM and not liveness_ok:
                                    name = None

                                sm.update(name)
                                if sm.just_confirmed and name:
                                    embedder.add_to_cache(name, embedding)
                                    logged = attendance.log_entry(name, confidence=match_score)
                                    if logged:
                                        msg = greeter.greet(name)
                                        if msg:
                                            active_greeting = msg
                                            greeting_display_until = time.time() + 4.0
                        except Exception as e:
                            print(f"[ERROR] Track {track.id}: {e}")

            # ─────────────────────────────────────────────────
            #  Ensure state machines exist
            # ─────────────────────────────────────────────────
            for track in tracker.active_tracks:
                if track.id not in state_machines:
                    state_machines[track.id] = IdentityStateMachine(
                        confirm_threshold=CONFIRM_THRESHOLD,
                        lost_timeout=LOST_TIMEOUT,
                    )

            # ──── Drawing ───────────────────────────────────
            for track in tracker.active_tracks:
                sm = state_machines.get(track.id)
                if sm is None:
                    continue

                x, y, w, h = track.bbox
                colour = STATE_COLOURS.get(sm.state, (255, 255, 255))

                # label
                if sm.is_confirmed:
                    label = sm.identity
                elif sm.state == IdentityState.TENTATIVE:
                    label = f"?{sm.tentative_identity}"
                else:
                    label = f"ID:{track.id}"

                # quality/liveness indicators
                quality_ok = track_quality.get(track.id, True)
                liveness_ok, liveness_score = track_liveness.get(track.id, (True, 1.0))

                if not quality_ok:
                    label += " [LOW QUALITY]"
                    colour = (0, 165, 255)  # orange

                if USE_ANTI_SPOOFING and not liveness_ok:
                    label += f" [SPOOF! {liveness_score:.2f}]"
                    colour = (0, 0, 255)  # red
                    
                    # Capture spoof attempt photo
                    if CAPTURE_SPOOF_ATTEMPTS and track.id not in spoof_captured:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = f"spoof_{timestamp}_track{track.id}_score{liveness_score:.2f}.jpg"
                        filepath = os.path.join(SPOOF_CAPTURES_DIR, filename)
                        
                        # Save full frame with bounding box
                        capture_frame = frame.copy()
                        cv2.rectangle(capture_frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
                        cv2.putText(capture_frame, f"SPOOF ATTEMPT - Score: {liveness_score:.2f}",
                                    (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        cv2.putText(capture_frame, timestamp, (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                        
                        cv2.imwrite(filepath, capture_frame)
                        spoof_captured.add(track.id)
                        print(f"[SECURITY ALERT] Spoof attempt captured: {filepath}")

                cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
                cv2.putText(frame, sm.state.value, (x, y + h + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)

                # liveness score
                if USE_ANTI_SPOOFING:
                    cv2.putText(frame, f"Live: {liveness_score:.2f}", (x, y + h + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)

            # ── cleanup ─────────────────────────────────────
            active_ids = {t.id for t in tracker.active_tracks}
            for tid in list(state_machines):
                if tid not in active_ids:
                    del state_machines[tid]
                    track_quality.pop(tid, None)
                    track_liveness.pop(tid, None)
                    spoof_captured.discard(tid)  # clear capture flag when track is lost
                    if USE_ANTI_SPOOFING:
                        anti_spoof.reset_track(tid)

            # ── HUD ─────────────────────────────────────────
            now = time.time()
            fps = 1.0 / (now - prev_time) if prev_time else 0.0
            prev_time = now

            mode = f"{'GPU' if USE_GPU else 'CPU'} | {emb_label} | {'threaded' if worker else 'sync'}"
            spoof_mode = f" | Anti-Spoof: {'ON' if USE_ANTI_SPOOFING else 'OFF'}"

            cv2.putText(frame, f"FPS: {int(fps)}  [{mode}{spoof_mode}]", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"Tracks: {len(tracker.active_tracks)}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Known: {len(set(embedder.known_names))} person(s)",
                (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
            )

            if active_greeting and time.time() < greeting_display_until:
                cv2.putText(frame, active_greeting,
                            (10, FRAME_HEIGHT - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                active_greeting = None

            cv2.imshow("Anti-Spoofing Face Verification System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        if worker:
            worker.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
