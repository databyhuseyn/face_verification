"""
Face Verification & Attendance Pipeline  (GPU-accelerated, threaded)
=====================================================================
[Camera Stream]
      ↓
[RetinaFace Detector]          ← GPU (onnxruntime-gpu)
      ↓
[Face Tracker  (Multi-Object Tracking)]
      ↓
[Embedding + Identification]   ← background thread
      ↓
[Identity State Machine]
      ↓
[Attendance Event Writer]
      ↓
[Greeting System + LLM Personalisation]
"""

import cv2
import time
import threading
import copy

from config import (
    USE_GPU, GPU_ID,
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT,
    DETECT_EVERY_N_FRAMES, DET_SIZE, DET_SCORE_THRESHOLD, DET_SCALE,
    DLIB_RECOGNITION_MODEL, DLIB_SHAPE_PREDICTOR, KNOWN_FACES_DIR,
    IOU_THRESHOLD, MAX_MISSES,
    EMBEDDING_INTERVAL, MATCH_THRESHOLD,
    CONFIRM_THRESHOLD, LOST_TIMEOUT,
    ATTENDANCE_LOG_DIR, ATTENDANCE_COOLDOWN,
    USE_TTS, TTS_ENGINE, TTS_LANGUAGE, TTS_DEVICE, TTS_AUDIO_PROMPT, HF_TOKEN,
    TTS_API_URL, TTS_VOICE, TTS_TEMPERATURE,
    USE_LLM, OPENAI_API_KEY, GREETING_COOLDOWN,
    USE_ECHO, ECHO_API_URL, ECHO_API_TOKEN, ECHO_BOT_ID, ECHO_USER_ID,
    CHECKIN_INTERVAL, CHECKIN_MIN_PRESENCE,
    USE_BIG_BROTHER, BIG_BROTHER_INTERVAL, BIG_BROTHER_SPEAK,
    BIG_BROTHER_LANGUAGE, BIG_BROTHER_OVERLAY,
    USE_THREADED_PIPELINE,
)
from face_detector import RetinaFaceDetector
from face_tracker import MultiObjectTracker
from face_embedder import FaceEmbedder
from identity_state import IdentityStateMachine, IdentityState
from attendance_writer import AttendanceWriter
from greeting_system import GreetingSystem
from echo_client import EchoClient
from task_manager import TaskManager
from big_brother import BigBrother


# ── colour palette for states ───────────────────────────────
STATE_COLOURS = {
    IdentityState.CONFIRMED: (0, 255, 0),    # green
    IdentityState.TENTATIVE: (0, 255, 255),   # yellow
    IdentityState.UNKNOWN:   (0, 0, 255),     # red
    IdentityState.LOST:      (128, 128, 128), # grey
}


# ════════════════════════════════════════════════════════════
#  Background detection + embedding worker (threaded mode)
# ════════════════════════════════════════════════════════════
class PipelineWorker:
    """Runs heavy detection & embedding in a daemon thread."""

    def __init__(self, detector, embedder, match_threshold):
        self.detector = detector
        self.embedder = embedder
        self.match_threshold = match_threshold

        self._lock = threading.Lock()
        self._frame = None
        self._frame_ready = threading.Event()
        self._result_ready = threading.Event()

        # latest results (read by main thread)
        self._detections = []
        self._embed_results = {}  # track_id → (name, dist, embedding)

        # track boxes to embed (written by main thread)
        self._track_boxes = {}  # track_id → (x, y, w, h)
        self._tracks_need_embed = {}  # track_id → bool

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ── main thread → worker ────────────────────────────────
    def submit(self, frame, track_boxes, tracks_need_embed):
        with self._lock:
            self._frame = frame.copy()
            self._track_boxes = dict(track_boxes)
            self._tracks_need_embed = dict(tracks_need_embed)
        self._frame_ready.set()

    # ── main thread ← worker ────────────────────────────────
    def fetch(self):
        """Non-blocking fetch of latest results. Returns (detections, embed_results) or None."""
        if not self._result_ready.is_set():
            return None
        self._result_ready.clear()
        with self._lock:
            return self._detections, self._embed_results

    def stop(self):
        self._running = False
        self._frame_ready.set()
        self._thread.join(timeout=2)

    # ── worker loop ─────────────────────────────────────────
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

            # detection
            detections = self.detector.detect(frame)

            # embedding for tracks that need it
            embed_results = {}
            for tid, bbox in track_boxes.items():
                if not need_embed.get(tid, False):
                    continue
                try:
                    emb = self.embedder.compute_embedding(frame, bbox)
                    name, dist = self.embedder.identify(emb, threshold=self.match_threshold)
                    embed_results[tid] = (name, dist, emb)
                except Exception:
                    pass

            with self._lock:
                self._detections = detections
                self._embed_results = embed_results
            self._result_ready.set()


# ════════════════════════════════════════════════════════════
def main():
    # ════════════ 1. Initialise every pipeline stage ════════
    gpu_label = "GPU" if USE_GPU else "CPU"
    print(f"[INIT] Loading RetinaFace detector ({gpu_label}) …")
    detector = RetinaFaceDetector(
        det_size=DET_SIZE, score_threshold=DET_SCORE_THRESHOLD,
        use_gpu=USE_GPU, gpu_id=GPU_ID, scale=DET_SCALE,
    )

    print("[INIT] Loading dlib face embedder …")
    embedder = FaceEmbedder(
        DLIB_RECOGNITION_MODEL, DLIB_SHAPE_PREDICTOR, KNOWN_FACES_DIR,
    )

    tracker = MultiObjectTracker(iou_threshold=IOU_THRESHOLD, max_misses=MAX_MISSES)

    attendance = AttendanceWriter(
        log_dir=ATTENDANCE_LOG_DIR, cooldown_seconds=ATTENDANCE_COOLDOWN,
    )

    # ── Echo LLM (the brain) ─────────────────────────────
    echo = None
    if USE_ECHO:
        echo = EchoClient(
            api_url=ECHO_API_URL,
            api_token=ECHO_API_TOKEN,
            bot_id=ECHO_BOT_ID,
            user_id=ECHO_USER_ID,
        )
        print("[INIT] Echo LLM brain connected")

    task_mgr = TaskManager()
    print(f"[INIT] Task manager loaded ({sum(len(v) for v in task_mgr._tasks.values())} tasks)")

    greeter = GreetingSystem(
        use_tts=USE_TTS, use_llm=USE_LLM,
        openai_api_key=OPENAI_API_KEY, cooldown=GREETING_COOLDOWN,
        tts_engine=TTS_ENGINE, tts_language=TTS_LANGUAGE,
        tts_device=TTS_DEVICE, tts_audio_prompt=TTS_AUDIO_PROMPT,
        hf_token=HF_TOKEN, echo_client=echo,
        tts_api_url=TTS_API_URL, tts_voice=TTS_VOICE,
        tts_temperature=TTS_TEMPERATURE,
    )

    # ── Big Brother surveillance observer ────────────────
    big_brother = None
    if USE_BIG_BROTHER:
        big_brother = BigBrother(
            echo_client=echo, greeter=greeter,
            interval=BIG_BROTHER_INTERVAL, speak=BIG_BROTHER_SPEAK,
            language=BIG_BROTHER_LANGUAGE, overlay=BIG_BROTHER_OVERLAY,
        )
        print("[INIT] Big Brother is watching.")

    state_machines: dict[int, IdentityStateMachine] = {}
    _checkin_last: dict[str, float] = {}      # person_id → last check-in timestamp
    _presence_since: dict[str, float] = {}    # person_id → first seen timestamp

    def fire_greeting(identity, confidence):
        """Run greeting in background thread — Echo generates text, TTS speaks it."""
        logged = attendance.log_entry(identity, confidence=confidence)
        if not logged:
            return
        msg = greeter.greet(identity)
        if msg and echo and task_mgr:
            actions = task_mgr.parse_and_execute(identity, msg)
            for a in actions:
                print(f"[TASKS] {a}")

    def fire_checkin(identity):
        """Proactive check-in via Echo — runs in background thread, speaks via TTS."""
        if not echo:
            return
        person_ctx = greeter.get_person_context(identity)
        tasks_ctx = task_mgr.format_tasks_for_llm(identity)
        msg = echo.check_in(identity, person_ctx, tasks_ctx)
        if msg:
            actions = task_mgr.parse_and_execute(identity, msg)
            for a in actions:
                print(f"[TASKS] {a}")
            # Speak via TTS (strip task tags first)
            if greeter.use_tts:
                import re
                speak_text = re.sub(r'\[TASK:.*?\]', '', msg).strip()
                if speak_text and greeter.tts_engine == "api" and greeter.tts_api_url:
                    threading.Thread(
                        target=greeter._speak_api, args=(speak_text,), daemon=True,
                    ).start()
            _checkin_last[identity] = time.time()

    # optional threaded worker
    worker = None
    if USE_THREADED_PIPELINE:
        worker = PipelineWorker(detector, embedder, MATCH_THRESHOLD)
        print("[INIT] Threaded pipeline enabled")

    # ════════════ 2. Open camera ════════════════════════════
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    frame_count = 0
    prev_time = 0.0
    embed_cycle = 0

    print("[READY] Press 'q' to quit.\n")

    # ════════════ 3. Main loop ══════════════════════════════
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
                    track_boxes = {t.id: tuple(t.bbox) for t in tracker.active_tracks}
                    needs = {}
                    for t in tracker.active_tracks:
                        sm = state_machines.get(t.id)
                        needs[t.id] = (
                            t.embedding is None
                            or (sm is not None and not sm.is_confirmed
                                and embed_cycle % EMBEDDING_INTERVAL == 0)
                        )
                    worker.submit(frame, track_boxes, needs)

                result = worker.fetch()
                if result is not None:
                    detections, embed_results = result
                    tracker.update_with_detections(frame, detections)

                    for tid, (name, dist, emb) in embed_results.items():
                        if tid not in state_machines:
                            state_machines[tid] = IdentityStateMachine(
                                confirm_threshold=CONFIRM_THRESHOLD,
                                lost_timeout=LOST_TIMEOUT,
                            )
                        track = tracker.tracks.get(tid)
                        if track:
                            track.embedding = emb
                        sm = state_machines[tid]
                        sm.update(name)

                        if sm.just_confirmed:
                            confidence = 1.0 - dist if dist is not None else None
                            threading.Thread(
                                target=fire_greeting,
                                args=(sm.identity, confidence),
                                daemon=True,
                            ).start()
                else:
                    tracker.update_tracking(frame)

            # ─────────────────────────────────────────────────
            #  SYNCHRONOUS PATH
            # ─────────────────────────────────────────────────
            else:
                if frame_count % DETECT_EVERY_N_FRAMES == 0:
                    detections = detector.detect(frame)
                    tracker.update_with_detections(frame, detections)
                    embed_cycle += 1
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
                        or (not sm.is_confirmed
                            and embed_cycle % EMBEDDING_INTERVAL == 0)
                    )
                    if should_embed and frame_count % DETECT_EVERY_N_FRAMES == 0:
                        try:
                            embedding = embedder.compute_embedding(frame, track.bbox)
                            track.embedding = embedding
                            name, dist = embedder.identify(embedding, threshold=MATCH_THRESHOLD)
                            sm.update(name)
                            if sm.just_confirmed:
                                confidence = 1.0 - dist if dist is not None else None
                                threading.Thread(
                                    target=fire_greeting,
                                    args=(sm.identity, confidence),
                                    daemon=True,
                                ).start()
                        except Exception:
                            pass

            # ─────────────────────────────────────────────────
            #  Shared: state machines, check-ins, drawing, HUD
            # ─────────────────────────────────────────────────
            for track in tracker.active_tracks:
                if track.id not in state_machines:
                    state_machines[track.id] = IdentityStateMachine(
                        confirm_threshold=CONFIRM_THRESHOLD,
                        lost_timeout=LOST_TIMEOUT,
                    )

            # Proactive check-ins
            if USE_ECHO and frame_count % 30 == 0:
                now_t = time.time()
                confirmed_people = set()
                for sm in state_machines.values():
                    if sm.is_confirmed and sm.identity:
                        confirmed_people.add(sm.identity)

                for pid in confirmed_people:
                    if pid not in _presence_since:
                        _presence_since[pid] = now_t

                for pid in list(_presence_since):
                    if pid not in confirmed_people:
                        del _presence_since[pid]

                for pid in confirmed_people:
                    presence_dur = now_t - _presence_since.get(pid, now_t)
                    last_ci = _checkin_last.get(pid, 0)
                    time_since_ci = now_t - last_ci
                    if (presence_dur >= CHECKIN_MIN_PRESENCE
                            and time_since_ci >= CHECKIN_INTERVAL):
                        _checkin_last[pid] = now_t
                        threading.Thread(
                            target=fire_checkin, args=(pid,), daemon=True,
                        ).start()

            # Big Brother: observe the scene & broadcast on an interval
            if big_brother and big_brother.due():
                scene = BigBrother.build_scene(state_machines, tracker)
                threading.Thread(
                    target=big_brother.observe, args=(scene,), daemon=True,
                ).start()

            # Drawing
            for track in tracker.active_tracks:
                sm = state_machines.get(track.id)
                if sm is None:
                    continue
                x, y, w, h = track.bbox
                colour = STATE_COLOURS.get(sm.state, (255, 255, 255))

                if sm.is_confirmed:
                    label = sm.identity
                elif sm.state == IdentityState.TENTATIVE:
                    label = f"?{sm.tentative_identity}"
                else:
                    label = f"ID:{track.id}"

                cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
                cv2.putText(frame, sm.state.value, (x, y + h + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)

            # Clean up orphaned state machines
            active_ids = {t.id for t in tracker.active_tracks}
            for tid in list(state_machines):
                if tid not in active_ids:
                    del state_machines[tid]

            # HUD
            now = time.time()
            fps = 1.0 / (now - prev_time) if prev_time else 0.0
            prev_time = now
            mode = f"{'GPU' if USE_GPU else 'CPU'} | {'threaded' if worker else 'sync'}"
            cv2.putText(frame, f"FPS: {int(fps)}  [{mode}]", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Tracks: {len(tracker.active_tracks)}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Known: {len(embedder.known_embeddings)} person(s)",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )

            # Big Brother surveillance overlay (drawn last, on top of HUD)
            if big_brother:
                scene = BigBrother.build_scene(state_machines, tracker)
                big_brother.draw_overlay(frame, scene, frame_count)

            cv2.imshow("Face Verification System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        if worker:
            worker.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()