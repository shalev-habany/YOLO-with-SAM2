from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

from models.detection import Detection


class SAM2Tracker:
    def __init__(
        self,
        checkpoint_path: str,
        config_path: str,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.predictor = build_sam2_video_predictor(config_path, checkpoint_path)
        self.predictor.to(self.device)
        self._state: Optional[dict] = None
        self._frame_idx = -1
        self._object_ids: List[int] = []
        self._has_objects = False

    def reset(self) -> None:
        self._state = None
        self._frame_idx = -1
        self._object_ids = []
        self._has_objects = False

    def init_tracking(
        self, frame_bgr: np.ndarray, detections: List[Detection]
    ) -> List[Detection]:
        self._state = self._ensure_state(frame_bgr)
        if self._frame_idx < 0:
            self._append_frame(frame_bgr)

        if not detections:
            self._has_objects = False
            return []

        self._has_objects = True
        object_ids = list(range(len(detections)))
        self._object_ids = object_ids

        for obj_id, det in zip(object_ids, detections):
            box = np.array(det.box_xyxy, dtype=np.float32)
            self.predictor.add_new_points_or_box(
                self._state,
                frame_idx=self._frame_idx,
                obj_id=obj_id,
                box=box,
            )

        self.predictor.propagate_in_video_preflight(self._state)
        return self._detections_from_state(detections, frame_idx=self._frame_idx)

    def propagate(self, frame_bgr: np.ndarray) -> List[Detection]:
        self._state = self._ensure_state(frame_bgr)
        if self._frame_idx < 0:
            self._append_frame(frame_bgr)
        if not self._has_objects:
            return []

        for frame_idx, obj_ids, masks in self.predictor.propagate_in_video(
            self._state,
            start_frame_idx=self._frame_idx,
            max_frame_num_to_track=1,
        ):
            self._object_ids = list(obj_ids)
            return self._detections_from_masks(masks)

        return []

    def _ensure_state(self, frame_bgr: np.ndarray) -> dict:
        if self._state is None:
            self._state = self._create_state(frame_bgr)
            self._append_frame(frame_bgr)
            self.predictor._get_image_feature(self._state, frame_idx=0, batch_size=1)
        else:
            self._append_frame(frame_bgr)
        return self._state

    def _create_state(self, frame_bgr: np.ndarray) -> dict:
        height, width = frame_bgr.shape[:2]
        inference_state: dict = {}
        inference_state["images"] = []
        inference_state["num_frames"] = 0
        inference_state["offload_video_to_cpu"] = False
        inference_state["offload_state_to_cpu"] = False
        inference_state["video_height"] = height
        inference_state["video_width"] = width
        inference_state["device"] = self.device
        inference_state["storage_device"] = torch.device(self.device)
        inference_state["point_inputs_per_obj"] = {}
        inference_state["mask_inputs_per_obj"] = {}
        inference_state["cached_features"] = {}
        inference_state["constants"] = {}
        inference_state["obj_id_to_idx"] = {}
        inference_state["obj_idx_to_id"] = {}
        inference_state["obj_ids"] = []
        inference_state["output_dict_per_obj"] = {}
        inference_state["temp_output_dict_per_obj"] = {}
        inference_state["frames_tracked_per_obj"] = {}
        return inference_state

    def _append_frame(self, frame_bgr: np.ndarray) -> None:
        if self._state is None:
            return
        frame_tensor = self._frame_to_tensor(frame_bgr)
        self._state["images"].append(frame_tensor)
        self._state["num_frames"] = len(self._state["images"])
        self._frame_idx += 1

    def _frame_to_tensor(self, frame_bgr: np.ndarray) -> torch.Tensor:
        image_size = self.predictor.image_size
        resized = cv2.resize(frame_bgr, (image_size, image_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = rgb.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        img = (img - mean) / std
        return img.to(self.device)

    def _detections_from_state(
        self,
        detections: List[Detection],
        frame_idx: int,
    ) -> List[Detection]:
        masks = self._get_masks_for_frame(frame_idx)
        if masks is None:
            return detections
        return self._merge_detections_masks(detections, masks)

    def _get_masks_for_frame(self, frame_idx: int) -> Optional[torch.Tensor]:
        if self._state is None:
            return None
        obj_ids = self._state.get("obj_ids", [])
        pred_masks = []
        for obj_idx in range(len(obj_ids)):
            obj_output_dict = self._state["output_dict_per_obj"][obj_idx]
            out = obj_output_dict["cond_frame_outputs"].get(frame_idx)
            if out is None:
                out = obj_output_dict["non_cond_frame_outputs"].get(frame_idx)
            if out is None:
                pred_masks.append(None)
                continue
            mask = out["pred_masks"]
            if mask is None:
                pred_masks.append(None)
            else:
                pred_masks.append(mask)

        if not pred_masks:
            return None
        valid_masks = [m for m in pred_masks if m is not None]
        if not valid_masks:
            return None
        masks_tensor = torch.cat(valid_masks, dim=0)
        _, video_res_masks = self.predictor._get_orig_video_res_output(
            self._state, masks_tensor
        )
        return video_res_masks

    def _merge_detections_masks(
        self, detections: List[Detection], masks: torch.Tensor
    ) -> List[Detection]:
        merged: List[Detection] = []
        mask_np = masks.detach().cpu().numpy()
        for idx, det in enumerate(detections):
            mask = mask_np[idx] if idx < mask_np.shape[0] else None
            if mask is not None:
                mask = mask[0] > 0
            merged.append(
                Detection(
                    box_xyxy=det.box_xyxy,
                    label=det.label,
                    confidence=det.confidence,
                    track_id=idx,
                    mask=mask,
                )
            )
        return merged

    def _detections_from_masks(self, masks: torch.Tensor) -> List[Detection]:
        mask_np = masks.detach().cpu().numpy()
        detections: List[Detection] = []
        for idx in range(mask_np.shape[0]):
            mask = mask_np[idx][0] > 0
            ys, xs = np.where(mask)
            if len(xs) == 0 or len(ys) == 0:
                continue
            x1, x2 = float(xs.min()), float(xs.max())
            y1, y2 = float(ys.min()), float(ys.max())
            label = f"obj_{idx}"
            detections.append(
                Detection(
                    box_xyxy=(x1, y1, x2, y2),
                    label=label,
                    confidence=None,
                    track_id=idx,
                    mask=mask,
                )
            )
        return detections
