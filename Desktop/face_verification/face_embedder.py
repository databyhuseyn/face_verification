"""
Face embedding computation using dlib + known-face database.
Place images in the `known_faces/` directory.
File name (without extension) is used as the person's name.
Multiple images per person are supported:  alice.jpg, alice_2.jpg, …
"""

import os
import cv2
import dlib
import numpy as np


class FaceEmbedder:
    def __init__(self, model_path, predictor_path, known_faces_dir="known_faces"):
        self.face_rec_model = dlib.face_recognition_model_v1(model_path)
        self.shape_predictor = dlib.shape_predictor(predictor_path)
        # dlib's own HOG detector — used both for enrollment and at runtime so the
        # face is framed the same way the recognition model expects.
        self.hog_detector = dlib.get_frontal_face_detector()
        self.known_embeddings: dict[str, list[np.ndarray]] = {}
        self._load_known_faces(known_faces_dir)

    # ── enrollment loader ───────────────────────────────────
    def _load_known_faces(self, directory):
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            print(f"[EMBEDDER] Created empty known-faces dir: {directory}")
            return

        detector = self.hog_detector
        loaded = 0

        for filename in sorted(os.listdir(directory)):
            filepath = os.path.join(directory, filename)
            img = cv2.imread(filepath)
            if img is None:
                continue

            # strip trailing _N suffixes so "alice_2.jpg" → "alice"
            name = os.path.splitext(filename)[0]
            parts = name.rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                name = parts[0]

            dets = detector(img, 1)
            for d in dets:
                shape = self.shape_predictor(img, d)
                emb = np.array(self.face_rec_model.compute_face_descriptor(img, shape))
                self.known_embeddings.setdefault(name, []).append(emb)
                loaded += 1

        print(f"[EMBEDDER] Loaded {loaded} embedding(s) for {len(self.known_embeddings)} person(s)")

    # ── runtime embedding ───────────────────────────────────
    def compute_embedding(self, frame, bbox):
        """
        Parameters
        ----------
        frame : np.ndarray   BGR image
        bbox  : (x, y, w, h)   face box from the upstream (RetinaFace) detector

        Returns
        -------
        np.ndarray  128-d face descriptor

        The recognition model is sensitive to how the face is framed, and the
        upstream detector frames faces differently than dlib does. To stay
        consistent with enrollment, we re-detect the face with dlib's own HOG
        detector inside a padded crop and use that rectangle. If dlib finds no
        face (e.g. steep angle), we fall back to the upstream box.
        """
        x, y, w, h = (int(v) for v in bbox)
        H, W = frame.shape[:2]

        # pad the box so the HOG detector sees some margin around the face
        pad = int(0.3 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)

        dlib_rect = None
        crop = frame[y0:y1, x0:x1]
        if crop.size:
            dets = self.hog_detector(crop, 1)
            if dets:
                d = max(dets, key=lambda r: r.width() * r.height())
                # map crop-local rect back to full-frame coordinates
                dlib_rect = dlib.rectangle(
                    d.left() + x0, d.top() + y0, d.right() + x0, d.bottom() + y0,
                )

        if dlib_rect is None:
            dlib_rect = dlib.rectangle(x, y, x + w, y + h)

        shape = self.shape_predictor(frame, dlib_rect)
        return np.array(self.face_rec_model.compute_face_descriptor(frame, shape))

    # ── identification against known DB ─────────────────────
    def identify(self, embedding, threshold=0.5):
        """
        Returns
        -------
        (name, distance)  if match found
        (None, best_distance)  otherwise
        """
        best_name = None
        best_dist = float("inf")

        for name, embeddings in self.known_embeddings.items():
            for known_emb in embeddings:
                dist = np.linalg.norm(known_emb - embedding)
                if dist < best_dist:
                    best_dist = dist
                    best_name = name

        if best_dist < threshold:
            return best_name, best_dist
        return None, best_dist
