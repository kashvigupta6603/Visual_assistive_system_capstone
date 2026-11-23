import cv2
import numpy as np

class LowLightEnhancer:

    def __init__(self, threshold=80):
        # brightness threshold (tune later)
        self.threshold = threshold

    def is_low_light(self, frame):
        # convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # average brightness
        brightness = np.mean(gray)

        return brightness < self.threshold

    def enhance(self, frame):
        # CLAHE enhancement
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)

        enhanced_lab = cv2.merge((l, a, b))
        enhanced_frame = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

        return enhanced_frame

    def process(self, frame):
        if self.is_low_light(frame):
            return self.enhance(frame), True
        else:
            return frame, False