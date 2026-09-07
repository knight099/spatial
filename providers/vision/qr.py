import cv2
import numpy as np


class QRCodeScanner:
    """Local QR scanner that never sends camera frames off-device."""

    name = "opencv-qr"

    def __init__(self) -> None:
        self._detector = cv2.QRCodeDetector()

    def scan(self, frame: np.ndarray) -> list[str]:
        return [value for value, _corners in self.scan_with_corners(frame)]

    def scan_with_corners(self, frame: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """Payloads with the four camera-pixel corners each was found at.

        Corners are what places a symbol on the desk, so a caller that has to ask "is this
        label on *this* part" needs them. `scan` stays payload-only for the callers that do
        not — `routes/vision.py` and `routes/workflow.py` — so neither had to change.
        """
        try:
            detected, values, points, _ = self._detector.detectAndDecodeMulti(frame)
            if detected and points is not None:
                return [
                    (value, np.asarray(quad, dtype=np.float64))
                    for value, quad in zip(values, points, strict=False)
                    if value
                ]
        except cv2.error:
            pass
        try:
            value, quad, _ = self._detector.detectAndDecode(frame)
        except cv2.error:
            return []
        if not value or quad is None:
            return []
        return [(value, np.asarray(quad, dtype=np.float64).reshape(-1, 2))]
