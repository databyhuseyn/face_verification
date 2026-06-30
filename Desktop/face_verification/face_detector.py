"""
RetinaFace detector powered by insightface / ONNX Runtime.
On first run the model pack (~300 MB) is downloaded automatically.
Supports GPU via onnxruntime-gpu and optional frame downscaling.
"""

import cv2
import numpy as np
from insightface.app import FaceAnalysis


class RetinaFaceDetector:
    def __init__(self, det_size=(640, 480), score_threshold=0.5,
                 use_gpu=False, gpu_id=0, scale=1.0):
        self.score_threshold = score_threshold
        self.scale = scale
        self.app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection"],
        )
        ctx_id = gpu_id if use_gpu else -1
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)

    def detect(self, frame):
        """
        Parameters
        ----------
        frame : np.ndarray   BGR image

        Returns
        -------
        list[dict]  each dict has:
            bbox       – np.array [x1, y1, x2, y2]  (int, in *original* frame coords)
            landmarks  – np.array (5, 2) or None
            score      – float
        """
        if self.scale != 1.0:
            small = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
        else:
            small = frame

        faces = self.app.get(small)
        inv = 1.0 / self.scale if self.scale != 1.0 else 1.0

        results = []
        for face in faces:
            if face.det_score < self.score_threshold:
                continue
            bbox = (face.bbox * inv).astype(int)
            lms = None
            if hasattr(face, "kps") and face.kps is not None:
                lms = face.kps * inv

            results.append(
                {
                    "bbox": bbox,
                    "landmarks": lms,
                    "score": float(face.det_score),
                }
            )
        return results
