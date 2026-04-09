"""
tracker.py
==========
Multi-Object Tracking wrapper using Ultralytics built-in trackers.
Supports both BoT-SORT (primary) and ByteTrack (comparison).

BoT-SORT  → Camera Motion Compensation (CMC) + appearance Re-ID.
            Best for broadcast sports videos with panning cameras.
ByteTrack → Speed-optimised, low-confidence detection recovery.
            Used as the comparison/baseline tracker.
"""

import numpy as np
from typing import Optional

import supervision as sv
from ultralytics import YOLO

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.config import (
    MODEL_NAME,
    PERSON_CLASS_ID,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    DEFAULT_TRACKER,
)


class MultiObjectTracker:
    """
    Wraps Ultralytics model.track() to provide persistent ID tracking.

    Ultralytics natively bundles both BoT-SORT and ByteTrack, so
    switching trackers is just a config string: 'botsort.yaml' or 'bytetrack.yaml'.

    The tracker maintains internal state per instance — always create
    a fresh instance when switching tracker types.

    Attributes:
        tracker_config (str): e.g. 'botsort.yaml' or 'bytetrack.yaml'.
        tracker_name   (str): Human-readable name for logging.
    """

    SUPPORTED_TRACKERS = {
        "botsort":   os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "custom_botsort.yaml"),
        "bytetrack": os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "custom_bytetrack.yaml"),
    }

    def __init__(
        self,
        model_name:     str   = MODEL_NAME,
        tracker:        str   = DEFAULT_TRACKER,
        conf:           float = CONFIDENCE_THRESHOLD,
        iou:            float = IOU_THRESHOLD,
        device:         str   = "cpu",
    ):
        """
        Args:
            model_name:     YOLOv8 variant (.pt file).
            tracker:        Tracker config — 'botsort.yaml' or 'bytetrack.yaml'
                            (or shorthand 'botsort' / 'bytetrack').
            conf:           Confidence threshold.
            iou:            IoU threshold.
            device:         'cpu' or 'cuda'.
        """
        # Resolve shorthand
        if tracker in self.SUPPORTED_TRACKERS:
            tracker = self.SUPPORTED_TRACKERS[tracker]

        self.tracker_config = tracker
        self.tracker_name   = tracker.replace(".yaml", "").upper()
        self.conf           = conf
        self.iou            = iou
        self.device         = device

        print(f"[Tracker] Loading {self.tracker_name} on {device}...")
        self.model = YOLO(model_name)
        print(f"[Tracker] {self.tracker_name} ready ✓")

    def track(self, frame: np.ndarray) -> sv.Detections:
        """
        Runs detection + tracking on a single frame.
        Returns Supervision Detections with .tracker_id populated.

        Args:
            frame: BGR numpy array from OpenCV.

        Returns:
            sv.Detections with tracker_id assigned.
            tracker_id is None for detections that could not be matched.
        """
        results = self.model.track(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            classes=[PERSON_CLASS_ID],
            tracker=self.tracker_config,
            persist=True,          # Critical: maintains track history across frames
            device=self.device,
            verbose=False,
        )

        detections = sv.Detections.from_ultralytics(results[0])

        # Attach tracker IDs from the raw result boxes
        if results[0].boxes is not None and results[0].boxes.id is not None:
            detections.tracker_id = results[0].boxes.id.cpu().numpy().astype(int)
        else:
            # No tracked IDs this frame (can happen on first frame or empty scene)
            detections.tracker_id = np.array([], dtype=int)

        return detections

    def reset(self) -> None:
        """
        Resets tracker state (clears all active tracks).
        Call this when starting a new video or switching tracker configs.
        """
        # Re-instantiate the YOLO model to clear internal tracker state
        self.model = YOLO(MODEL_NAME)
        print(f"[Tracker] {self.tracker_name} state reset.")

    def __repr__(self) -> str:
        return (
            f"MultiObjectTracker(tracker={self.tracker_name}, "
            f"conf={self.conf}, device={self.device})"
        )
