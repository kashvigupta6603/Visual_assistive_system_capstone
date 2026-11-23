import os
import cv2
import numpy as np


class FaceRecognizer:
    def __init__(self, known_faces_dir="src/face/known_faces"):
        self.known_faces_dir = known_faces_dir
        self.face_size = (200, 200)

        if not hasattr(cv2, "face"):
            raise RuntimeError(
                "cv2.face not found. Install opencv-contrib-python."
            )

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        self.label_map = {}
        self.inverse_label_map = {}

        self._train_model()

    def _extract_face(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        )

        if len(faces) == 0:
            return None

        # largest face
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, self.face_size)
        return face

    def _train_model(self):
        faces = []
        labels = []
        current_label = 0

        if not os.path.exists(self.known_faces_dir):
            os.makedirs(self.known_faces_dir, exist_ok=True)
            print(f"[INFO] Created folder: {self.known_faces_dir}")
            return

        for person_name in os.listdir(self.known_faces_dir):
            person_path = os.path.join(self.known_faces_dir, person_name)
            if not os.path.isdir(person_path):
                continue

            self.label_map[person_name] = current_label
            self.inverse_label_map[current_label] = person_name

            for file in os.listdir(person_path):
                if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                img_path = os.path.join(person_path, file)
                img = cv2.imread(img_path)

                if img is None:
                    continue

                face = self._extract_face(img)
                if face is None:
                    print(f"[WARN] No face found in {img_path}")
                    continue

                faces.append(face)
                labels.append(current_label)

            print(f"[INFO] Loaded person: {person_name}")
            current_label += 1

        if len(faces) == 0:
            print("[WARN] No training faces found.")
            return

        self.recognizer.train(faces, np.array(labels))
        print("[INFO] Face recognizer trained successfully.")

    def recognize(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        h, w, _ = frame.shape

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return "Unknown", 999.0

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, self.face_size)

        label_id, confidence = self.recognizer.predict(gray)

        # lower confidence = better match in LBPH
        if confidence > 80:
            return "Unknown", confidence

        name = self.inverse_label_map.get(label_id, "Unknown")
        return name, confidence