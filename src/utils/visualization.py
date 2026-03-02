from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from models.detection import Detection


def _color_for_id(idx: int) -> tuple[int, int, int]:
    palette = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (255, 127, 0),
        (127, 0, 255),
        (0, 127, 255),
        (127, 255, 0),
    ]
    return palette[idx % len(palette)]


def draw_detections(frame: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    output = frame
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.box_xyxy]
        color = _color_for_id(det.track_id or 0)

        if det.mask is not None:
            mask = det.mask.astype(bool)
            overlay = np.zeros_like(output, dtype=np.uint8)
            overlay[mask] = color
            output = cv2.addWeighted(output, 1.0, overlay, 0.4, 0)

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = det.label
        if det.confidence is not None:
            label = f"{label} {det.confidence:.2f}"
        if det.track_id is not None:
            label = f"{label} id:{det.track_id}"
        cv2.putText(
            output,
            label,
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return output
