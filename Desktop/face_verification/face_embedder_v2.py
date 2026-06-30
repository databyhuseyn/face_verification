"""
ArcFace Face Embedder with FAISS, Quality Filtering, and Temporal Smoothing
============================================================================
- Uses the SHARED FaceAnalysis from the detector (zero extra model loads)
- FAISS index for O(log n) similarity search
- Quality filtering: blur, size, pose angle checks
- Temporal smoothing: average embeddings over time for robustness
- Backward compatible with dlib if needed
"""

import os
import cv2
import numpy as np
import pickle
from collections import defaultdict, deque
import faiss


class FaceEmbedderV2:
    def __init__(
        self,
        detector_app,
        known_faces_dir="known_faces",
        known_faces_db="known_faces.pkl",
        use_arcface=True,
        use_faiss=True,
        embedding_cache_size=5,
        match_threshold=0.6,
        # quality thresholds
        min_face_size=80,
        max_blur_variance=100.0,
        max_yaw=30.0,
        max_pitch=25.0,
        max_roll=25.0,
        # dlib fallback
        dlib_model_path=None,
        dlib_predictor_path=None,
    ):
        self.use_arcface = use_arcface
        self.use_faiss = use_faiss
        self.match_threshold = match_threshold
        self.embedding_cache_size = embedding_cache_size
        self.known_faces_dir = known_faces_dir
        self.known_faces_db = known_faces_db
        self.detector_app = detector_app  # shared FaceAnalysis instance

        # quality filters
        self.min_face_size = min_face_size
        self.max_blur_variance = max_blur_variance
        self.max_yaw = max_yaw
        self.max_pitch = max_pitch
        self.max_roll = max_roll

        # temporal smoothing cache
        self.embedding_cache = defaultdict(lambda: deque(maxlen=embedding_cache_size))

        # known faces database
        self.known_names = []
        self.known_embeddings = []
        self.faiss_index = None

        if use_arcface:
            print("[EMBEDDER] Using shared ArcFace from detector (no extra model load)")
            self.embedding_dim = 512
        else:
            print("[EMBEDDER] Loading dlib face recognition …")
            import dlib
            self.face_rec_model = dlib.face_recognition_model_v1(dlib_model_path)
            self.shape_predictor = dlib.shape_predictor(dlib_predictor_path)
            self.dlib_detector = dlib.get_frontal_face_detector()
            self.embedding_dim = 128

        self._load_known_faces()

    # ══════════════════════════════════════════════════════════
    #  Known faces database management
    # ══════════════════════════════════════════════════════════
    def _load_known_faces(self):
        """Load from serialized DB or rebuild from images."""
        if os.path.exists(self.known_faces_db):
            with open(self.known_faces_db, "rb") as f:
                data = pickle.load(f)
                self.known_names = data["names"]
                self.known_embeddings = data["embeddings"]
            print(f"[EMBEDDER] Loaded {len(self.known_names)} identities from {self.known_faces_db}")
        else:
            self._rebuild_database()

        if self.use_faiss and len(self.known_embeddings) > 0:
            self._build_faiss_index()

    def _rebuild_database(self):
        """Scan known_faces/ directory and build database."""
        if not os.path.exists(self.known_faces_dir):
            os.makedirs(self.known_faces_dir, exist_ok=True)
            print(f"[EMBEDDER] Created empty {self.known_faces_dir}")
            return

        files = [f for f in sorted(os.listdir(self.known_faces_dir))
                 if os.path.isfile(os.path.join(self.known_faces_dir, f))]
        total = len(files)
        if total == 0:
            print("[EMBEDDER] No images found in known_faces/")
            return

        print(f"[EMBEDDER] Building database from {total} images...")
        names = []
        embeddings = []

        for i, filename in enumerate(files):
            filepath = os.path.join(self.known_faces_dir, filename)
            img = cv2.imread(filepath)
            if img is None:
                continue

            # extract name (strip _N suffix)
            name = os.path.splitext(filename)[0]
            parts = name.rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                name = parts[0]

            emb = self._compute_embedding_from_image(img)
            if emb is not None:
                names.append(name)
                embeddings.append(emb)

            if (i + 1) % 20 == 0 or (i + 1) == total:
                print(f"[EMBEDDER]   {i+1}/{total} processed...")

        self.known_names = names
        self.known_embeddings = embeddings
        self._save_database()
        print(f"[EMBEDDER] Built database: {len(names)} embeddings for {len(set(names))} person(s)")

    def _save_database(self):
        with open(self.known_faces_db, "wb") as f:
            pickle.dump({"names": self.known_names, "embeddings": self.known_embeddings}, f)

    def _build_faiss_index(self):
        """Build FAISS index for fast similarity search."""
        emb_matrix = np.array(self.known_embeddings, dtype=np.float32)
        if self.use_arcface:
            # normalize for cosine similarity
            faiss.normalize_L2(emb_matrix)
            self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)  # inner product
        else:
            self.faiss_index = faiss.IndexFlatL2(self.embedding_dim)  # L2 distance
        self.faiss_index.add(emb_matrix)
        print(f"[EMBEDDER] Built FAISS index with {len(self.known_embeddings)} vectors")

    def add_known_face(self, name, embedding):
        """Add a new face to the database (runtime enrollment)."""
        self.known_names.append(name)
        self.known_embeddings.append(embedding)
        self._save_database()
        if self.use_faiss:
            self._build_faiss_index()

    # ══════════════════════════════════════════════════════════
    #  Quality checks
    # ══════════════════════════════════════════════════════════
    def check_quality(self, frame, bbox, landmarks=None):
        """
        Returns (is_good, reason_if_bad)
        Checks: size, blur, pose angle
        """
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1

        # size check
        if w < self.min_face_size or h < self.min_face_size:
            return False, f"too_small ({w}x{h})"

        # blur check (Laplacian variance)
        face_crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < self.max_blur_variance:
            return False, f"blurry ({blur_score:.1f})"

        # pose check (if landmarks available)
        if landmarks is not None and len(landmarks) == 5:
            yaw, pitch, roll = self._estimate_pose(landmarks)
            if abs(yaw) > self.max_yaw:
                return False, f"yaw ({yaw:.1f}°)"
            if abs(pitch) > self.max_pitch:
                return False, f"pitch ({pitch:.1f}°)"
            if abs(roll) > self.max_roll:
                return False, f"roll ({roll:.1f}°)"

        return True, None

    def _estimate_pose(self, landmarks):
        """Rough pose estimation from 5-point landmarks.
        
        Uses asymmetry ratios to estimate head rotation angles.
        5-point landmarks: left_eye, right_eye, nose, left_mouth, right_mouth
        """
        left_eye = landmarks[0]
        right_eye = landmarks[1]
        nose = landmarks[2]
        left_mouth = landmarks[3]
        right_mouth = landmarks[4]

        eye_center = (left_eye + right_eye) / 2
        mouth_center = (left_mouth + right_mouth) / 2
        eye_width = np.linalg.norm(right_eye - left_eye)

        if eye_width < 1e-6:
            return 0.0, 0.0, 0.0

        # yaw: nose horizontal offset from eye center, normalised by eye width
        nose_offset_x = (nose[0] - eye_center[0]) / eye_width
        yaw = nose_offset_x * 90.0  # roughly maps [-1..1] to [-90..90]

        # pitch: nose vertical position relative to midpoint of eyes↔mouth
        face_mid_y = (eye_center[1] + mouth_center[1]) / 2
        face_height = abs(mouth_center[1] - eye_center[1])
        if face_height < 1e-6:
            pitch = 0.0
        else:
            nose_offset_y = (nose[1] - face_mid_y) / face_height
            pitch = nose_offset_y * 60.0  # roughly maps offset to degrees

        # roll: eye line tilt
        roll = np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]) * 180 / np.pi

        return yaw, pitch, roll

    # ══════════════════════════════════════════════════════════
    #  Embedding computation
    # ══════════════════════════════════════════════════════════
    def compute_embedding(self, frame, bbox):
        """
        Compute embedding from a bounding box.
        bbox: (x, y, w, h) or [x1, y1, x2, y2]
        Returns: np.ndarray (512-d for ArcFace, 128-d for dlib)
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]

        if self.use_arcface:
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                raise ValueError("Empty face crop")
            # Use shared app's recognition model
            rec_model = self.detector_app.models['recognition']
            face_aligned = cv2.resize(face_crop, (112, 112))
            embedding = rec_model.get_feat([face_aligned])[0]
            return embedding
        else:
            # dlib
            import dlib
            dlib_rect = dlib.rectangle(x1, y1, x2, y2)
            shape = self.shape_predictor(frame, dlib_rect)
            return np.array(self.face_rec_model.compute_face_descriptor(frame, shape))

    def _compute_embedding_from_image(self, img):
        """Helper for enrollment: detect + embed using the SHARED app."""
        if self.use_arcface:
            faces = self.detector_app.get(img)
            if len(faces) == 0:
                return None
            # normed_embedding is already computed by shared app
            return faces[0].normed_embedding
        else:
            import dlib
            dets = self.dlib_detector(img, 1)
            if len(dets) == 0:
                return None
            shape = self.shape_predictor(img, dets[0])
            return np.array(self.face_rec_model.compute_face_descriptor(img, shape))

    # ══════════════════════════════════════════════════════════
    #  Identification
    # ══════════════════════════════════════════════════════════
    def identify(self, embedding):
        """
        Returns (name, similarity_score) or (None, best_score)
        """
        if len(self.known_embeddings) == 0:
            return None, 0.0

        if self.use_faiss and self.faiss_index is not None:
            return self._identify_faiss(embedding)
        else:
            return self._identify_linear(embedding)

    def _identify_faiss(self, embedding):
        query = np.array([embedding], dtype=np.float32)
        if self.use_arcface:
            faiss.normalize_L2(query)
            D, I = self.faiss_index.search(query, 1)
            score = float(D[0, 0])  # cosine similarity
            idx = int(I[0, 0])
            if score >= self.match_threshold:
                return self.known_names[idx], score
            return None, score
        else:
            D, I = self.faiss_index.search(query, 1)
            dist = float(D[0, 0])
            idx = int(I[0, 0])
            if dist < self.match_threshold:
                return self.known_names[idx], dist
            return None, dist

    def _identify_linear(self, embedding):
        best_name = None
        best_score = -1.0 if self.use_arcface else float("inf")

        for name, known_emb in zip(self.known_names, self.known_embeddings):
            if self.use_arcface:
                score = np.dot(embedding, known_emb)  # cosine (already normalized)
                if score > best_score:
                    best_score = score
                    best_name = name
            else:
                dist = np.linalg.norm(embedding - known_emb)
                if dist < best_score:
                    best_score = dist
                    best_name = name

        if self.use_arcface:
            if best_score >= self.match_threshold:
                return best_name, best_score
        else:
            if best_score < self.match_threshold:
                return best_name, best_score

        return None, best_score

    # ══════════════════════════════════════════════════════════
    #  Temporal smoothing
    # ══════════════════════════════════════════════════════════
    def add_to_cache(self, identity, embedding):
        """Add embedding to temporal cache for smoothing."""
        self.embedding_cache[identity].append(embedding)

    def get_smoothed_embedding(self, identity):
        """Return average of cached embeddings."""
        if identity not in self.embedding_cache or len(self.embedding_cache[identity]) == 0:
            return None
        embs = np.array(list(self.embedding_cache[identity]))
        avg = np.mean(embs, axis=0)
        if self.use_arcface:
            avg = avg / np.linalg.norm(avg)  # re-normalize
        return avg
