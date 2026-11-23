import os

import cv2
import numpy as np

from src.perception.paths import ROOT


class FaceRecognizer:
    """LBPH face recognition of ENROLLED people only.

    Put photos in  known_faces/<person name>/*.jpg  (5-10 clear frontal photos each).
    Only enrol people who agreed to it.  With no enrolled faces every face is "Unknown"
    (the original code crashed in that case).
    """

    def __init__(self, known_faces_dir=None, threshold=80.0):
        self.known_faces_dir = str(known_faces_dir or (ROOT / "src" / "face" / "known_faces"))
        self.face_size = (200, 200)
        self.threshold = threshold               # LBPH: LOWER distance = better match
        self.trained = False

        if not hasattr(cv2, "face"):
            raise RuntimeError("cv2.face not found. Install opencv-contrib-python (not opencv-python).")

        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        except AttributeError as exc:
            raise RuntimeError(
                "cv2.face.LBPHFaceRecognizer_create is missing (OpenCV 5.x moved it). "
                "Use:  pip install \"opencv-contrib-python>=4.8,<5\"") from exc
        self.face_cascade = self._make_cascade()
        self.label_map = {}
        self.inverse_label_map = {}
        self._train_model()

    @staticmethod
    def _make_cascade():
        """Haar cascade used to cut faces out of enrolment photos (None if this OpenCV lacks it)."""
        try:
            c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            return None if c.empty() else c
        except (AttributeError, cv2.error):
            print("[WARN] OpenCV has no Haar cascade support; enrolment photos cannot be processed")
            return None

    @property
    def enrolled(self):
        return sorted(self.label_map)

    def _extract_face(self, img):
        if self.face_cascade is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        return cv2.resize(gray[y:y + h, x:x + w], self.face_size)

    def _train_model(self):
        faces, labels, current = [], [], 0

        if not os.path.isdir(self.known_faces_dir):
            os.makedirs(self.known_faces_dir, exist_ok=True)
            print(f"[INFO] Created folder: {self.known_faces_dir}")
            return

        for person in sorted(os.listdir(self.known_faces_dir)):
            path = os.path.join(self.known_faces_dir, person)
            if not os.path.isdir(path):
                continue
            count = 0
            for fn in sorted(os.listdir(path)):
                if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img = cv2.imread(os.path.join(path, fn))
                if img is None:
                    continue
                face = self._extract_face(img)
                if face is None:
                    print(f"[WARN] No face found in {os.path.join(path, fn)}")
                    continue
                faces.append(face)
                labels.append(current)
                count += 1
            if count:
                self.label_map[person] = current
                self.inverse_label_map[current] = person
                print(f"[INFO] Enrolled {person}: {count} photos")
                current += 1

        if not faces:
            print("[WARN] No training faces found; every face will be reported as Unknown.")
            return
        self.recognizer.train(faces, np.array(labels))
        self.trained = True

    def recognize(self, frame, bbox):
        """Returns (name, distance).  Name is "Unknown" when nobody matches or none are enrolled."""
        if not self.trained:
            return "Unknown", 999.0
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size == 0:
            return "Unknown", 999.0
        gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), self.face_size)
        label_id, distance = self.recognizer.predict(gray)
        if distance > self.threshold:
            return "Unknown", float(distance)
        return self.inverse_label_map.get(label_id, "Unknown"), float(distance)
