"""
Face Enrollment Utility (ArcFace + Anti-Spoofing)
==================================================
Add known faces with quality checks and liveness verification.

Usage
-----
From an image file:
    python enroll_faces.py <name> <image_path>

Capture from webcam (press SPACE to snap, Q to quit):
    python enroll_faces.py --camera <name>

Rebuild database from known_faces/ directory:
    python enroll_faces.py --rebuild
"""

import sys
import os
import shutil
import cv2
from face_embedder_v2 import FaceEmbedderV2
from anti_spoofing import AntiSpoofingDetector
from config import (
    USE_ARCFACE, USE_GPU, GPU_ID, KNOWN_FACES_DIR, KNOWN_FACES_DB,
    DLIB_RECOGNITION_MODEL, DLIB_SHAPE_PREDICTOR,
    MIN_FACE_SIZE, MAX_BLUR_VARIANCE, MAX_YAW_ANGLE, MAX_PITCH_ANGLE, MAX_ROLL_ANGLE,
    USE_ANTI_SPOOFING, LIVENESS_THRESHOLD,
)


def enroll_from_image(name, image_path):
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    ext = os.path.splitext(image_path)[1]

    # avoid overwriting — append numeric suffix
    dest = os.path.join(KNOWN_FACES_DIR, f"{name}{ext}")
    idx = 0
    while os.path.exists(dest):
        idx += 1
        dest = os.path.join(KNOWN_FACES_DIR, f"{name}_{idx}{ext}")

    shutil.copy2(image_path, dest)
    print(f"✓ Enrolled '{name}' ← {image_path}  →  {dest}")
    print("  Run with --rebuild to update the database")


def enroll_from_camera(name):
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    
    # initialize detector with detection+recognition for enrollment
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=GPU_ID if USE_GPU else -1, det_size=(640, 480))

    from face_detector import RetinaFaceDetector
    detector = RetinaFaceDetector(use_gpu=USE_GPU, gpu_id=GPU_ID)
    embedder = FaceEmbedderV2(
        detector_app=app,
        known_faces_dir=KNOWN_FACES_DIR,
        known_faces_db=KNOWN_FACES_DB,
        use_arcface=USE_ARCFACE,
        min_face_size=MIN_FACE_SIZE,
        max_blur_variance=MAX_BLUR_VARIANCE,
        max_yaw=MAX_YAW_ANGLE,
        max_pitch=MAX_PITCH_ANGLE,
        max_roll=MAX_ROLL_ANGLE,
        dlib_model_path=DLIB_RECOGNITION_MODEL,
        dlib_predictor_path=DLIB_SHAPE_PREDICTOR,
    )
    
    anti_spoof = None
    if USE_ANTI_SPOOFING:
        anti_spoof = AntiSpoofingDetector(threshold=LIVENESS_THRESHOLD)
        print("[ANTI-SPOOF] Liveness detection enabled")
    
    cap = cv2.VideoCapture(1)
    print("Press SPACE to capture (with quality check), Q to finish.")

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        display = frame.copy()
        cv2.putText(display, f"Enrolling: {name} | Press SPACE to capture", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, f"Captured: {count}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow("Enrollment", display)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(" "):
            # detect face for quality check
            faces = detector.detect(frame)
            
            if len(faces) == 0:
                print("  ✗ No face detected")
                continue
            
            if len(faces) > 1:
                print("  ✗ Multiple faces detected, please ensure only one person in frame")
                continue
            
            face = faces[0]
            bbox = face["bbox"]
            landmarks = face.get("landmarks")
            
            # quality check
            quality_ok, quality_reason = embedder.check_quality(frame, bbox, landmarks)
            if not quality_ok:
                print(f"  ✗ Quality check failed: {quality_reason}")
                continue
            
            # liveness check
            if anti_spoof:
                x1, y1, x2, y2 = bbox
                liveness_ok, liveness_score, liveness_reason = anti_spoof.check_liveness(
                    frame, bbox, landmarks, track_id=0
                )
                if not liveness_ok:
                    print(f"  ✗ Liveness check failed: {liveness_reason} (score: {liveness_score:.2f})")
                    continue
                print(f"  ✓ Liveness OK (score: {liveness_score:.2f})")
            
            # save
            path = os.path.join(KNOWN_FACES_DIR, f"{name}_{count}.jpg")
            cv2.imwrite(path, frame)
            print(f"  ✓ Saved {path}")
            count += 1
            
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✓ Enrolled {count} image(s) for '{name}'")
    print("  Run with --rebuild to update the database")

    # auto-create metadata profile if it doesn't exist
    from manage_metadata import load_metadata, ensure_profile, save_metadata
    data = load_metadata()
    if name not in data:
        data = ensure_profile(data, name)
        save_metadata(data)
        print(f"  ✓ Created metadata profile for '{name}'")
        print(f"    Edit with: python manage_metadata.py --edit {name}")


def rebuild_database():
    print("[REBUILD] Rebuilding face database from known_faces/ directory...")
    
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=GPU_ID if USE_GPU else -1, det_size=(640, 480))
    
    # force rebuild
    if os.path.exists(KNOWN_FACES_DB):
        os.remove(KNOWN_FACES_DB)
    
    embedder = FaceEmbedderV2(
        detector_app=app,
        known_faces_dir=KNOWN_FACES_DIR,
        known_faces_db=KNOWN_FACES_DB,
        use_arcface=USE_ARCFACE,
        dlib_model_path=DLIB_RECOGNITION_MODEL,
        dlib_predictor_path=DLIB_SHAPE_PREDICTOR,
    )
    
    print(f"✓ Database rebuilt: {len(set(embedder.known_names))} identities")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    if sys.argv[1] == "--rebuild":
        rebuild_database()
    elif sys.argv[1] == "--camera":
        if len(sys.argv) < 3:
            print("Usage: python enroll_faces.py --camera <name>")
            sys.exit(1)
        enroll_from_camera(sys.argv[2])
    else:
        if len(sys.argv) < 3:
            print("Usage: python enroll_faces.py <name> <image_path>")
            sys.exit(1)
        enroll_from_image(sys.argv[1], sys.argv[2])
