from __future__ import annotations

from typing import List

import numpy as np
from ultralytics import YOLO

from models.detection import Detection


class YOLODetector:
    def __init__(self, weights_path: str, device: str | None = None) -> None:
        self.model = YOLO(weights_path)
        if device is not None:
            self.model.to(device)

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        results = self.model.predict(source=frame_bgr, verbose=False)
        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        names = result.names

        detections: List[Detection] = []
        if boxes is None:
            return detections

        for box in boxes:
            xyxy = box.xyxy[0].tolist()
            class_id = int(box.cls[0].item())
            label = names.get(class_id, str(class_id))
            confidence = float(box.conf[0].item()) if box.conf is not None else None
            detections.append(
                Detection(
                    box_xyxy=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                    label=label,
                    confidence=confidence,
                )
            )

        return detections
