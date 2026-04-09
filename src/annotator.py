"""
annotator.py
============
Frame annotation utilities.
Draws bounding boxes, track ID labels, and trajectory traces
on video frames using the Supervision library.
"""

import numpy as np
import cv2
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import supervision as sv

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.config import (
    BOX_THICKNESS,
    LABEL_TEXT_SCALE,
    TRACE_LENGTH,
)


# ─────────────────────────────────────────────────────────
# Colour palette — consistent colour per track ID
# ─────────────────────────────────────────────────────────

def _id_to_color(track_id: int) -> Tuple[int, int, int]:
    """
    Maps a track ID to a deterministic BGR colour.
    Uses the HSV colour wheel for maximum visual separation.
    """
    hue = int((track_id * 47) % 180)
    color_hsv = np.uint8([[[hue, 220, 255]]])
    color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))


# ─────────────────────────────────────────────────────────
# Main Annotator Class
# ─────────────────────────────────────────────────────────

class TrackAnnotator:
    """
    Draws bounding boxes, labels ("ID: N"), and trajectory trails
    on video frames for all tracked subjects.

    Attributes:
        trace_length (int): Number of past frames to show in trail.
        tracker_name (str): Shown in the HUD overlay.
    """

    def __init__(
        self,
        trace_length: int = TRACE_LENGTH,
        tracker_name: str = "BOT-SORT",
    ):
        self.trace_length  = trace_length
        self.tracker_name  = tracker_name

        # Track history: dict[track_id → list of (cx, cy) centres]
        self._history: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

        # Supervision annotators
        self._box_annotator   = sv.BoxAnnotator(thickness=BOX_THICKNESS)
        self._label_annotator = sv.LabelAnnotator(
            text_scale=LABEL_TEXT_SCALE,
            text_thickness=1,
            text_padding=4,
        )

    def annotate(
        self,
        frame:      np.ndarray,
        detections: sv.Detections,
        frame_idx:  int = 0,
        fps:        float = 25.0,
    ) -> np.ndarray:
        """
        Draws all annotations onto the frame and returns the annotated copy.

        Args:
            frame:      Original BGR frame.
            detections: sv.Detections with .tracker_id populated.
            frame_idx:  Current frame index (for HUD timestamp).
            fps:        Video FPS (for timestamp calculation).

        Returns:
            Annotated BGR frame (copy of input).
        """
        annotated = frame.copy()

        if detections is None or len(detections) == 0:
            self._draw_hud(annotated, count=0, frame_idx=frame_idx, fps=fps)
            return annotated

        # ── Build per-ID colour list ──────────────────────────────────
        colors = []
        labels = []

        valid_mask = detections.tracker_id is not None and len(detections.tracker_id) > 0

        if valid_mask:
            for tid in detections.tracker_id:
                colors.append(_id_to_color(int(tid)))
                labels.append(f"ID:{int(tid)}")
        else:
            for _ in range(len(detections)):
                colors.append((200, 200, 200))
                labels.append("ID:?")

        # ── Update trajectory history ─────────────────────────────────
        if valid_mask:
            for tid, xyxy in zip(detections.tracker_id, detections.xyxy):
                x1, y1, x2, y2 = map(int, xyxy)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                self._history[int(tid)].append((cx, cy))
                # Keep only recent N frames
                if len(self._history[int(tid)]) > self.trace_length:
                    self._history[int(tid)].pop(0)

        # ── Draw trajectory trails ────────────────────────────────────
        for tid, pts in self._history.items():
            color = _id_to_color(tid)
            if len(pts) >= 2:
                for i in range(1, len(pts)):
                    alpha = i / len(pts)                       # fade older points
                    thickness = max(1, int(2 * alpha))
                    c = tuple(int(v * alpha) for v in color)
                    cv2.line(annotated, pts[i-1], pts[i], c, thickness, cv2.LINE_AA)

        # ── Draw bounding boxes ───────────────────────────────────────
        for i, (xyxy, label, color) in enumerate(
            zip(detections.xyxy, labels, colors)
        ):
            x1, y1, x2, y2 = map(int, xyxy)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, BOX_THICKNESS)

            # Label background + text
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, LABEL_TEXT_SCALE, 1
            )
            cv2.rectangle(
                annotated,
                (x1, y1 - th - 8),
                (x1 + tw + 6, y1),
                color, -1
            )
            cv2.putText(
                annotated, label,
                (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, LABEL_TEXT_SCALE,
                (255, 255, 255), 1, cv2.LINE_AA
            )

        # ── HUD overlay ───────────────────────────────────────────────
        self._draw_hud(
            annotated,
            count=len(detections),
            frame_idx=frame_idx,
            fps=fps,
        )

        return annotated

    def _draw_hud(
        self,
        frame:     np.ndarray,
        count:     int,
        frame_idx: int,
        fps:       float,
    ) -> None:
        """
        Draws a heads-up display (HUD) in the top-left corner showing:
        - Tracker name
        - Person count
        - Timestamp
        """
        timestamp = frame_idx / max(fps, 1)
        lines = [
            f"Tracker : {self.tracker_name}",
            f"Players : {count}",
            f"Time    : {timestamp:.2f}s",
        ]
        x, y = 10, 24
        for line in lines:
            # Dark shadow
            cv2.putText(
                frame, line, (x+1, y+1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA
            )
            # White text
            cv2.putText(
                frame, line, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
            )
            y += 22

    def get_history(self) -> Dict[int, List[Tuple[int, int]]]:
        """Returns the full trajectory history dict."""
        return dict(self._history)

    def reset_history(self) -> None:
        """Clears trajectory history (call between different videos/trackers)."""
        self._history.clear()
