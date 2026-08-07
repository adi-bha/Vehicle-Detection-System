"""
Car detection via HAAR cascade.

Logic preserved from the original notebook (grayscale -> Gaussian blur ->
dilate -> morphological close -> cascade detectMultiScale). No algorithm
changes at this tier.
"""

import cv2
import numpy as np


class CarDetector:
    def __init__(self, cascade_path: str):
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise ValueError(f"Failed to load cascade file: {cascade_path}")

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """
        Run car detection on a single frame.

        Returns a list of (x, y, w, h) bounding boxes. Empty list if no
        cars detected in this frame.
        """
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(grey, (5, 5), 0)
        dilated = cv2.dilate(blur, np.ones((3, 3)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        closing = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)

        cars = self.cascade.detectMultiScale(closing, 1.1, 1)
        return [tuple(box) for box in cars]
