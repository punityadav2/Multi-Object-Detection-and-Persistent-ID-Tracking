"""
utils.py
========
Video I/O helper utilities: VideoReader, VideoWriter, frame saving,
and video metadata extraction.
"""

import cv2
import os
import sys
from pathlib import Path
from typing import Generator, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────
# Video Info
# ─────────────────────────────────────────────────────────

def get_video_info(video_path: str) -> dict:
    """
    Returns basic metadata about a video file.

    Args:
        video_path: Absolute or relative path to the video file.

    Returns:
        dict with keys: width, height, fps, total_frames, duration_seconds
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    info = {
        "width":           int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height":          int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps":             cap.get(cv2.CAP_PROP_FPS),
        "total_frames":    int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "duration_seconds": cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1),
    }
    cap.release()
    return info


def print_video_info(video_path: str) -> None:
    """Prints a formatted summary of video metadata to stdout."""
    info = get_video_info(video_path)
    print("\n" + "="*45)
    print(f"  Video : {Path(video_path).name}")
    print(f"  Size  : {info['width']}×{info['height']} px")
    print(f"  FPS   : {info['fps']:.2f}")
    print(f"  Frames: {info['total_frames']}")
    print(f"  Duration: {info['duration_seconds']:.1f}s")
    print("="*45 + "\n")


# ─────────────────────────────────────────────────────────
# Video Reader (context manager)
# ─────────────────────────────────────────────────────────

class VideoReader:
    """
    Context manager around cv2.VideoCapture.
    Yields (frame_index, frame) tuples with optional frame-skip support.

    Usage:
        with VideoReader(path, skip=2) as reader:
            for frame_idx, frame in reader:
                process(frame)
    """

    def __init__(self, path: str, skip: int = 1):
        """
        Args:
            path: Path to the input video.
            skip: Process every Nth frame (1 = every frame, 2 = every other).
        """
        self.path  = path
        self.skip  = max(1, skip)
        self._cap  = None

    def __enter__(self):
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {self.path}")
        return self

    def __iter__(self) -> Generator[Tuple[int, np.ndarray], None, None]:
        frame_idx = 0
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break
            if frame_idx % self.skip == 0:
                yield frame_idx, frame
            frame_idx += 1

    def __exit__(self, *args):
        if self._cap:
            self._cap.release()

    @property
    def fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS) if self._cap else 0.0

    @property
    def total_frames(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self._cap else 0

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if self._cap else 0

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self._cap else 0


# ─────────────────────────────────────────────────────────
# Video Writer (context manager)
# ─────────────────────────────────────────────────────────

class VideoWriter:
    """
    Context manager around cv2.VideoWriter.
    Writes annotated frames to an output .mp4 file.

    Usage:
        with VideoWriter(out_path, fps, width, height) as writer:
            writer.write(annotated_frame)
    """

    def __init__(self, path: str, fps: float, width: int, height: int):
        """
        Args:
            path:   Output video file path (.mp4).
            fps:    Frames per second for the output video.
            width:  Frame width in pixels.
            height: Frame height in pixels.
        """
        self.path   = path
        self.fps    = fps
        self.width  = width
        self.height = height
        self._writer = None

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def __enter__(self):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            self.path, fourcc, self.fps, (self.width, self.height)
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Cannot open VideoWriter for: {self.path}")
        return self

    def write(self, frame: np.ndarray) -> None:
        """Write a single BGR frame to the output video."""
        self._writer.write(frame)

    def __exit__(self, *args):
        if self._writer:
            self._writer.release()


# ─────────────────────────────────────────────────────────
# Frame Screenshot Saver
# ─────────────────────────────────────────────────────────

def save_screenshot(frame: np.ndarray, frame_idx: int, output_dir: str) -> str:
    """
    Saves a single annotated frame as a PNG screenshot.

    Args:
        frame:      BGR frame (numpy array).
        frame_idx:  Frame index (used in filename).
        output_dir: Directory to save the screenshot.

    Returns:
        Path to the saved file.
    """
    os.makedirs(output_dir, exist_ok=True)
    filename = f"frame_{frame_idx:05d}.png"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, frame)
    return filepath


# ─────────────────────────────────────────────────────────
# Progress Helpers
# ─────────────────────────────────────────────────────────

def progress_bar(current: int, total: int, bar_len: int = 40) -> str:
    """Returns a simple ASCII progress bar string."""
    filled = int(bar_len * current / max(total, 1))
    bar    = "█" * filled + "░" * (bar_len - filled)
    pct    = 100 * current / max(total, 1)
    return f"\r[{bar}] {pct:5.1f}%  frame {current}/{total}"


def check_video_exists(path: str) -> None:
    """Raises FileNotFoundError with a helpful message if the video is missing."""
    if not os.path.isfile(path):
        msg = (
            f"\n[ERROR] Input video not found: {path}\n"
            "  → Download the video first using:\n"
            "      python main.py --download-only\n"
            "  → Or place your cricket .mp4 at the path above.\n"
        )
        print(msg, file=sys.stderr)
        raise FileNotFoundError(msg)
