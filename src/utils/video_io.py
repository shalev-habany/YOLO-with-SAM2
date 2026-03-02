from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int


class VideoReader:
    def __init__(self, video_path: str) -> None:
        self.video_path = video_path
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> "VideoReader":
        self._cap = cv2.VideoCapture(self.video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.video_path}")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._cap is not None:
            self._cap.release()

    def info(self) -> VideoInfo:
        if self._cap is None:
            raise RuntimeError("VideoReader not opened")
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return VideoInfo(fps=fps, width=width, height=height)

    def frames(self):
        if self._cap is None:
            raise RuntimeError("VideoReader not opened")
        frame_idx = 0
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break
            yield frame_idx, frame
            frame_idx += 1


class VideoWriter:
    def __init__(self, output_path: str, fps: float, width: int, height: int) -> None:
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height
        self._writer: cv2.VideoWriter | None = None

    def __enter__(self) -> "VideoWriter":
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            self.output_path,
            fourcc,
            self.fps,
            (self.width, self.height),
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open output video: {self.output_path}")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._writer is not None:
            self._writer.release()

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            raise RuntimeError("VideoWriter not opened")
        self._writer.write(frame)
