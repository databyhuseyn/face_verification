import os

# ──────────────── GPU / Acceleration ────────────────
USE_GPU = True                  # True → CUDA for RetinaFace (onnxruntime-gpu)
GPU_ID = 0                      # CUDA device index

# ──────────────── Camera ────────────────
CAMERA_INDEX = url = "rtsp://admin:M3rg3nCam1@10.10.120.30:554/h264/ch1/main/av_stream"  # AZAHNX / M3rg3nCam1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ──────────────── Detection (RetinaFace) ────────────────
DETECT_EVERY_N_FRAMES = 5       # run RetinaFace every N frames (lower = more responsive)
DET_SIZE = (640, 480)
DET_SCORE_THRESHOLD = 0.5
DET_SCALE = 0.5                 # downscale factor for detection (0.5 = half-res, faster)

# ──────────────── Models (ArcFace) ────────────────
USE_ARCFACE = True              # True → ArcFace (GPU, 512-d), False → dlib (CPU, 128-d)
DLIB_RECOGNITION_MODEL = "dlib_face_recognition_resnet_model_v1.dat"
DLIB_SHAPE_PREDICTOR = "shape_predictor_68_face_landmarks.dat"
KNOWN_FACES_DIR = "known_faces"
KNOWN_FACES_DB = "known_faces.pkl"  # serialized FAISS index + metadata

# ──────────────── Tracking ────────────────
IOU_THRESHOLD = 0.3
MAX_MISSES = 15

# ──────────────── Embedding / Identification ────────────────
EMBEDDING_INTERVAL = 3          # re-embed every N detection cycles for unconfirmed tracks
MATCH_THRESHOLD = 0.6           # L2 distance for dlib (dlib's standard; impostors here are 0.63+)
MATCH_THRESHOLD_DLIB = 0.6      # L2 distance for dlib (lower = stricter)
USE_FAISS = True                # fast similarity search with FAISS
EMBEDDING_CACHE_SIZE = 5        # temporal smoothing: average last N embeddings per identity

# ──────────────── Identity State Machine ────────────────
CONFIRM_THRESHOLD = 3           # consecutive matches to confirm
LOST_TIMEOUT = 5.0              # seconds before a lost track is forgotten

# ──────────────── Attendance ────────────────
ATTENDANCE_LOG_DIR = "attendance_logs"
ATTENDANCE_COOLDOWN = 300       # seconds before same person can be re-logged

# ──────────────── Echo LLM (Brain) ────────────────
ECHO_API_URL = "http://10.10.70.11:8888/v3/chat"
ECHO_API_TOKEN = "pat_66aa45e53f4421970334146dc6e830845411d4a7ef7c5cfa495109b0ada4ce03"
ECHO_BOT_ID = "7621883627223121920"
ECHO_USER_ID = "7621883462198231040"
USE_ECHO = True                 # use Echo LLM for intelligent greetings
CHECKIN_INTERVAL = 1800         # seconds between proactive check-ins per person (30 min)
CHECKIN_MIN_PRESENCE = 60       # person must be visible for N seconds before first check-in

# ──────────────── Greeting / TTS ────────────────
USE_TTS = True                  # TTS enabled — streaming Azerbaijani voice API
TTS_API_URL = "http://10.10.100.37:4123/v1/audio/speech"
TTS_VOICE = "Qiz2"             # voice preset
TTS_TEMPERATURE = 0.3          # generation temperature
TTS_ENGINE = "api"              # "api" (streaming REST) | "chatterbox" | "pyttsx3"
TTS_LANGUAGE = "az"             # language for greetings
TTS_DEVICE = "cpu"              # "cuda" or "cpu" for Chatterbox model
TTS_AUDIO_PROMPT = ""           # reference WAV for voice cloning (optional)
HF_TOKEN = os.environ.get("HF_TOKEN", os.environ.get("HUGGINGFACE_HUB_TOKEN", ""))
USE_LLM = False                 # OpenAI LLM (legacy, replaced by Echo)
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GREETING_COOLDOWN = 300         # seconds

# ──────────────── Quality Filtering ────────────────
MIN_FACE_SIZE = 80              # minimum face width/height in pixels
MAX_BLUR_VARIANCE = 30.0        # Laplacian variance threshold (reject below this; webcams ~30-80)
MAX_YAW_ANGLE = 30.0            # max head rotation (degrees)
MAX_PITCH_ANGLE = 25.0
MAX_ROLL_ANGLE = 25.0

# ──────────────── Anti-Spoofing (Liveness Detection) ────────────────
USE_ANTI_SPOOFING = True        # enable liveness detection
LIVENESS_THRESHOLD = 0.5        # score threshold (0-1, higher = stricter)
REQUIRE_LIVENESS_FOR_CONFIRM = True  # block confirmation if liveness fails
CAPTURE_SPOOF_ATTEMPTS = True   # save photos of spoofing attempts
SPOOF_CAPTURES_DIR = "spoof_captures"  # directory for spoof attempt photos

# ──────────────── Big Brother (Surveillance Mode) ────────────────
USE_BIG_BROTHER = True          # ominous "you are being watched" announcements + overlay
BIG_BROTHER_INTERVAL = 45       # seconds between surveillance announcements
BIG_BROTHER_SPEAK = True        # speak announcements via TTS
BIG_BROTHER_LANGUAGE = "az"     # "az" (Azerbaijani, matches TTS voice) or "en"
BIG_BROTHER_OVERLAY = True      # draw surveillance overlay (eye, banner, REC) each frame

# ──────────────── Threading ────────────────
USE_THREADED_PIPELINE = True    # run detection + embedding in a background thread
