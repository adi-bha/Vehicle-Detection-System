"""
Plate localization + text extraction.

Logic preserved from the original notebook (bilateral filter -> Canny edges
-> contour search for a 4-point shape -> mask/crop -> EasyOCR). Runs
independently per frame — not scoped to car detection boxes. No algorithm
changes at this tier.
"""

import cv2
import easyocr
import imutils
import numpy as np


class PlateNotFoundError(Exception):
    """Raised when no 4-point (rectangular) contour is found in the frame."""


class PlateReader:
    def __init__(self):
        # download_enabled=False: weights are baked into the image at build
        # time, not fetched at runtime.
        self.reader = easyocr.Reader(["en"], download_enabled=False)

    def read(self, frame: np.ndarray) -> tuple[str, float]:
        """
        Locate a plate-shaped region in the frame and OCR it.

        Returns (plate_text, confidence). Raises PlateNotFoundError if no
        4-point contour is found — caller decides how to handle a frame
        with no readable plate.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bfilter = cv2.bilateralFilter(gray, 11, 17, 17)
        edged = cv2.Canny(bfilter, 30, 200)

        keypoints = cv2.findContours(
            edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = imutils.grab_contours(keypoints)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

        location = None
        for contour in contours:
            approx = cv2.approxPolyDP(contour, 10, True)
            if len(approx) == 4:
                location = approx
                break

        if location is None:
            raise PlateNotFoundError("No 4-point contour found in frame")

        mask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask, [location], 0, 255, -1)
        (x, y) = np.where(mask == 255)
        (x1, y1) = (np.min(x), np.min(y))
        (x2, y2) = (np.max(x), np.max(y))
        cropped = gray[x1 : x2 + 1, y1 : y2 + 1]

        result = self.reader.readtext(cropped)
        if not result:
            raise PlateNotFoundError("Contour found but OCR returned no text")

        _, text, confidence = result[0]
        return text, confidence
