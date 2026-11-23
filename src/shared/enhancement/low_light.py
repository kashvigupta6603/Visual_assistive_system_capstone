import cv2
import numpy as np


class LowLightEnhancer:

    def __init__(self, threshold=80, blur_threshold=35.0):
        self.threshold = threshold              # mean gray level below which a frame is "dark"
        self.blur_threshold = blur_threshold    # variance of the Laplacian below which it is "blurry"
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def brightness(self, frame):
        return float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))

    def sharpness(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (320, max(1, int(320 * gray.shape[0] / gray.shape[1]))))
        return float(cv2.Laplacian(small, cv2.CV_64F).var())

    def is_low_light(self, frame):
        return self.brightness(frame) < self.threshold

    def enhance(self, frame):
        """CLAHE on the lightness channel (keeps colours natural)."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    def process(self, frame):
        if self.is_low_light(frame):
            return self.enhance(frame), True
        return frame, False
