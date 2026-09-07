from collections.abc import Sequence
from typing import Any

from core.perception.rgb import Detection2D
from devices.sensors.base import Observation


class YOLOObjectDetector:
    """Ultralytics-backed detector kept behind the provider-agnostic contract."""

    def __init__(self, model: str = "yolo11n.pt", confidence: float = 0.25) -> None:
        self.model_name = model
        self.confidence = confidence
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)
        return self._model

    async def detect(self, observation: Observation) -> Sequence[Detection2D]:
        if observation.rgb is None:
            return []
        import asyncio

        return await asyncio.to_thread(self._detect_sync, observation.rgb)

    def _detect_sync(self, frame: Any) -> list[Detection2D]:
        model = self._load()
        height, width = frame.shape[:2]
        results = model.predict(frame, conf=self.confidence, verbose=False)
        detections: list[Detection2D] = []
        for result in results:
            names = result.names
            boxes = result.boxes
            if boxes is None:
                continue
            for box, confidence, class_id in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
                x1, y1, x2, y2 = box
                detections.append(Detection2D(names[int(class_id)], float(confidence), ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height)), (x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height)))
        return detections
