"""
config.py
=========
Central configuration for the Multi-Object Tracking pipeline.
All hyperparameters, paths, and model choices are defined here.
"""

import os

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
INPUT_DIR   = os.path.join(DATA_DIR, "input")
OUTPUT_DIR  = os.path.join(DATA_DIR, "output")
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")

INPUT_VIDEO  = os.path.join(INPUT_DIR,  "input_video.mp4")
OUTPUT_VIDEO_BOTSORT   = os.path.join(OUTPUT_DIR, "output_botsort.mp4")
OUTPUT_VIDEO_BYTETRACK = os.path.join(OUTPUT_DIR, "output_bytetrack.mp4")

HEATMAP_PATH      = os.path.join(OUTPUT_DIR, "heatmap.png")
TRAJECTORY_PATH   = os.path.join(OUTPUT_DIR, "trajectory_map.png")
COUNT_PLOT_PATH   = os.path.join(OUTPUT_DIR, "count_over_time.png")
COMPARISON_PATH   = os.path.join(OUTPUT_DIR, "tracker_comparison.png")

# Ensure directories exist at import time
for _dir in [INPUT_DIR, OUTPUT_DIR, SCREENSHOTS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ─────────────────────────────────────────────
# Model Settings
# ─────────────────────────────────────────────
# yolov8s.pt → best speed/accuracy trade-off for CPU-only environments
# Switch to yolov8m.pt or yolov8l.pt if GPU is available
MODEL_NAME       = "yolov8s.pt"

# COCO class ID for 'person'
PERSON_CLASS_ID  = 0

# Detection thresholds
CONFIDENCE_THRESHOLD = 0.25   # Lowered to keep track of blurred/occluded players
IOU_THRESHOLD        = 0.45   # NMS IoU threshold

# ─────────────────────────────────────────────
# Tracker Settings
# ─────────────────────────────────────────────
# Set to custom config paths
DEFAULT_TRACKER = os.path.join(BASE_DIR, "configs", "custom_botsort.yaml")

# ─────────────────────────────────────────────
# Processing Settings
# ─────────────────────────────────────────────
# Process every Nth frame (1 = every frame, 2 = every other frame, etc.)
# On CPU, set to 2 or 3 to improve speed without losing much tracking quality
FRAME_SKIP = 1  # Process EVERY frame — critical for keeping IDs stable on short videos

# ─────────────────────────────────────────────
# Annotation Settings
# ─────────────────────────────────────────────
# Trail length for trajectory traces (in frames)
TRACE_LENGTH = 30

# Bounding box thickness (pixels)
BOX_THICKNESS = 2

# Label text scale
LABEL_TEXT_SCALE = 0.5

# Save a screenshot every N processed frames
SCREENSHOT_INTERVAL = 50

# Max screenshots to save
MAX_SCREENSHOTS = 5

# ─────────────────────────────────────────────
# Analytics Settings
# ─────────────────────────────────────────────
# Heatmap resolution (fraction of original frame size)
HEATMAP_ALPHA = 0.6

# Public cricket video source (YouTube) — update after downloading
# Sanju Samson YouTube Short
# Source: Publicly accessible YouTube Shorts
VIDEO_SOURCE_URL = "https://youtube.com/shorts/2a0n6PDfYtY?si=AomTkBXTA-34k9vu"
