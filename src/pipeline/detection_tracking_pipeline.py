from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from detectors.yolo_detector import YOLODetector
from preprocessors.base_preprocessor import BasePreprocessor
from preprocessors.identity_preprocessor import IdentityPreprocessor
from trackers.sam2_tracker import SAM2Tracker
from utils.video_io import VideoReader, VideoWriter
from utils.visualization import draw_detections


@dataclass
class DebugWriters:
    annotated_preprocessed: Optional[VideoWriter] = None
    raw_preprocessed: Optional[VideoWriter] = None


class DetectionTrackingPipeline:
    def __init__(
        self,
        detector: YOLODetector,
        tracker: SAM2Tracker,
        reader: VideoReader,
        writer: VideoWriter,
        preprocessor: BasePreprocessor | None = None,
        refresh_interval: int = 10,
        debug_writers: DebugWriters | None = None,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.reader = reader
        self.writer = writer
        self.preprocessor = preprocessor or IdentityPreprocessor()
        self.refresh_interval = max(1, refresh_interval)
        self.debug_writers = debug_writers or DebugWriters()

    def run(self) -> None:
        self.tracker.reset()

        for frame_idx, frame in self.reader.frames():
            preprocessed = self.preprocessor.process(frame)

            if self.debug_writers.raw_preprocessed is not None:
                self.debug_writers.raw_preprocessed.write(preprocessed)

            detections = self.detector.detect(preprocessed)
            if frame_idx == 0 or frame_idx % self.refresh_interval == 0:
                self.tracker.reset()
                tracked = self.tracker.init_tracking(preprocessed, detections)
            else:
                tracked = self.tracker.propagate(preprocessed)

            annotated_original = draw_detections(frame.copy(), tracked)
            self.writer.write(annotated_original)

            if self.debug_writers.annotated_preprocessed is not None:
                annotated_pre = draw_detections(preprocessed.copy(), tracked)
                self.debug_writers.annotated_preprocessed.write(annotated_pre)
