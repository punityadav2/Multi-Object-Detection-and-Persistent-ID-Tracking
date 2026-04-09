"""
detector.py
===========
YOLOv8-based person detection wrapper.
Loads the model once and provides a clean detect() interface
that returns filtered Supervision Detections objects.
"""

import numpy as np
from typing import Optional

import supervision as sv
from ultralytics import YOLO

# Import project config
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.config import (
    MODEL_NAME,
    PERSON_CLASS_ID,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
)


class PersonDetector:
    """
    Wraps YOLOv8 to detect only 'person' class objects in a frame.

    Attributes:
        model_name (str): YOLOv8 model variant (e.g. 'yolov8s.pt').
        conf       (float): Minimum confidence threshold.
        iou        (float): NMS IoU threshold.
        device     (str): 'cpu' or 'cuda' or '0','1',...
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        conf:       float = CONFIDENCE_THRESHOLD,
        iou:        float = IOU_THRESHOLD,
        device:     str   = "cpu",
    ):
        """
        Initialises and loads the YOLOv8 model.

        Args:
            model_name: Name of the .pt file (auto-downloaded if not cached).
            conf:       Confidence threshold for detections.
            iou:        IoU threshold for Non-Maximum Suppression.
            device:     'cpu' or 'cuda'.
        """
        self.model_name = model_name
        self.conf       = conf
        self.iou        = iou
        self.device     = device

        print(f"[Detector] Loading model: {model_name} on {device}...")
        self.model = YOLO(model_name)
        print(f"[Detector] Model loaded ✓")

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """
        Runs inference on a single frame and returns person detections.

        Args:
            frame: BGR numpy array (H, W, 3) from OpenCV.

        Returns:
            sv.Detections filtered to 'person' class only.
            Empty sv.Detections if no persons are found.
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            classes=[PERSON_CLASS_ID],   # Only detect 'person'
            device=self.device,
            verbose=False,               # Suppress per-frame YOLO output
        )

        # Convert to Supervision Detections (handles empty results gracefully)
        detections = sv.Detections.from_ultralytics(results[0])
        return detections

    def detect_batch(self, frames: list) -> list:
        """
        Runs inference on a list of frames (more efficient than frame-by-frame).

        Args:
            frames: List of BGR numpy arrays.

        Returns:
            List of sv.Detections, one per input frame.
        """
        results = self.model.predict(
            source=frames,
            conf=self.conf,
            iou=self.iou,
            classes=[PERSON_CLASS_ID],
            device=self.device,
            verbose=False,
        )
        return [sv.Detections.from_ultralytics(r) for r in results]

    def __repr__(self) -> str:
        return (
            f"PersonDetector(model={self.model_name}, "
            f"conf={self.conf}, iou={self.iou}, device={self.device})"
        )
