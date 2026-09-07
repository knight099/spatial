import cv2

from core.perception.rgb import Detection2D
from devices.sensors.base import Observation


class ContourObjectDetector:
    """Small deterministic baseline detector for high-contrast RGB test scenes."""

    def __init__(self, min_area: int = 200, max_area_ratio: float = 0.35) -> None:
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio

    async def detect(self, observation: Observation) -> list[Detection2D]:
        if observation.rgb is None:
            return []
        grayscale = cv2.cvtColor(observation.rgb, cv2.COLOR_BGR2GRAY)
        _, threshold = cv2.threshold(grayscale, 32, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        height, width = grayscale.shape
        detections: list[Detection2D] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > width * height * self.max_area_ratio:
                continue
            x, y, box_width, box_height = cv2.boundingRect(contour)
            detections.append(Detection2D("object", min(1.0, area / (width * height)), ((x + box_width / 2) / width, (y + box_height / 2) / height), (x / width, y / height, box_width / width, box_height / height)))
        return detections
