from __future__ import annotations

import argparse
from pathlib import Path

from detectors.yolo_detector import YOLODetector
from pipeline.detection_tracking_pipeline import DebugWriters, DetectionTrackingPipeline
from preprocessors.identity_preprocessor import IdentityPreprocessor
from trackers.sam2_tracker import SAM2Tracker
from utils.video_io import VideoReader, VideoWriter


def _derive_debug_path(output_path: str, suffix: str) -> str:
    path = Path(output_path)
    return str(path.with_name(f"{path.stem}_{suffix}{path.suffix}"))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO + SAM2 real-time tracking")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--output", required=True, help="Path to output video")
    parser.add_argument("--yolo-weights", required=True, help="YOLO weights path")
    parser.add_argument("--sam2-weights", required=True, help="SAM2 checkpoint path")
    parser.add_argument("--sam2-config", required=True, help="SAM2 config yaml path")
    parser.add_argument(
        "--refresh-interval",
        type=int,
        default=10,
        help="Frames between YOLO re-prompting SAM2",
    )
    parser.add_argument(
        "--debug-annotated-preprocessed",
        action="store_true",
        help="Save annotated video of preprocessed frames",
    )
    parser.add_argument(
        "--debug-raw-preprocessed",
        action="store_true",
        help="Save raw preprocessed frames without annotations",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    detector = YOLODetector(args.yolo_weights)
    tracker = SAM2Tracker(args.sam2_weights, args.sam2_config)

    with VideoReader(args.video) as reader:
        info = reader.info()

        with VideoWriter(args.output, info.fps, info.width, info.height) as writer:
            debug_writers = DebugWriters()

            if args.debug_annotated_preprocessed:
                debug_path = _derive_debug_path(args.output, "debug_annotated")
                debug_writers.annotated_preprocessed = VideoWriter(
                    debug_path, info.fps, info.width, info.height
                )

            if args.debug_raw_preprocessed:
                debug_path = _derive_debug_path(args.output, "debug_raw")
                debug_writers.raw_preprocessed = VideoWriter(
                    debug_path, info.fps, info.width, info.height
                )

            debug_annotated_cm = (
                debug_writers.annotated_preprocessed
                if debug_writers.annotated_preprocessed is not None
                else _nullcontext()
            )
            debug_raw_cm = (
                debug_writers.raw_preprocessed
                if debug_writers.raw_preprocessed is not None
                else _nullcontext()
            )

            with debug_annotated_cm:
                with debug_raw_cm:
                    pipeline = DetectionTrackingPipeline(
                        detector=detector,
                        tracker=tracker,
                        reader=reader,
                        writer=writer,
                        preprocessor=IdentityPreprocessor(),
                        refresh_interval=args.refresh_interval,
                        debug_writers=debug_writers,
                    )
                    pipeline.run()


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


if __name__ == "__main__":
    main()
