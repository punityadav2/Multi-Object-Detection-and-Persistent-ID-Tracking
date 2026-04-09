"""
analytics.py
============
Post-processing analytics for the tracking pipeline.

Generates:
1. Heatmap         — spatial density of all player positions
2. Trajectory Map  — movement paths overlaid on a blank field
3. Count Over Time — line chart of player count per frame
4. Tracker Comparison — side-by-side metric table (ID switches, etc.)
"""

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict
from typing import Dict, List, Tuple

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.config import (
    HEATMAP_PATH,
    TRAJECTORY_PATH,
    COUNT_PLOT_PATH,
    COMPARISON_PATH,
    HEATMAP_ALPHA,
)


# ─────────────────────────────────────────────────────────
# 1. Player Count Over Time
# ─────────────────────────────────────────────────────────

def plot_count_over_time(
    count_log:   List[Tuple[int, int]],   # [(frame_idx, count), ...]
    fps:         float,
    output_path: str = COUNT_PLOT_PATH,
    tracker_name: str = "BOT-SORT",
) -> str:
    """
    Saves a line chart showing detected player count per frame.

    Args:
        count_log:   List of (frame_index, player_count) tuples.
        fps:         Video FPS (used to convert frame idx → seconds).
        output_path: Where to save the PNG.
        tracker_name: Label for the chart.

    Returns:
        Path to saved PNG.
    """
    if not count_log:
        print("[Analytics] No count data — skipping count plot.")
        return ""

    frames, counts = zip(*count_log)
    times = [f / max(fps, 1) for f in frames]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(times, counts, color="#00C9A7", linewidth=1.8, alpha=0.9)
    ax.fill_between(times, counts, alpha=0.25, color="#00C9A7")

    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Player Count", fontsize=12)
    ax.set_title(f"Player Count Over Time — {tracker_name}", fontsize=14, fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#16213e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    ax.spines[:].set_color("#444")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Analytics] Count plot saved → {output_path}")
    return output_path


# ─────────────────────────────────────────────────────────
# 2. Spatial Heatmap
# ─────────────────────────────────────────────────────────

def generate_heatmap(
    track_history: Dict[int, List[Tuple[int, int]]],
    frame_shape:   Tuple[int, int],    # (height, width)
    output_path:   str = HEATMAP_PATH,
    tracker_name:  str = "BOT-SORT",
) -> str:
    """
    Generates a 2-D spatial heatmap of all player movements.

    Args:
        track_history: {track_id: [(cx, cy), ...]} from TrackAnnotator.
        frame_shape:   (height, width) of the video frames.
        output_path:   Where to save the heatmap PNG.
        tracker_name:  Label for the chart.

    Returns:
        Path to saved PNG.
    """
    if not track_history:
        print("[Analytics] No track history — skipping heatmap.")
        return ""

    h, w = frame_shape
    heatmap = np.zeros((h, w), dtype=np.float32)

    for pts in track_history.values():
        for (cx, cy) in pts:
            # Clamp to valid pixel range
            cx = max(0, min(w - 1, cx))
            cy = max(0, min(h - 1, cy))
            heatmap[cy, cx] += 1.0

    # Gaussian blur to smooth the heatmap
    heatmap_blur = cv2.GaussianBlur(heatmap, (51, 51), 0)
    heatmap_norm = cv2.normalize(heatmap_blur, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_uint8 = heatmap_norm.astype(np.uint8)
    heatmap_colour = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # Create green field background
    field_bg = np.full((h, w, 3), fill_value=(34, 139, 34), dtype=np.uint8)
    blended  = cv2.addWeighted(field_bg, 1 - HEATMAP_ALPHA, heatmap_colour, HEATMAP_ALPHA, 0)

    # Add title
    cv2.putText(
        blended, f"Player Heatmap — {tracker_name}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cv2.imwrite(output_path, blended)
    print(f"[Analytics] Heatmap saved → {output_path}")
    return output_path


# ─────────────────────────────────────────────────────────
# 3. Trajectory Map
# ─────────────────────────────────────────────────────────

def draw_trajectory_map(
    track_history: Dict[int, List[Tuple[int, int]]],
    frame_shape:   Tuple[int, int],
    output_path:   str = TRAJECTORY_PATH,
    tracker_name:  str = "BOT-SORT",
) -> str:
    """
    Draws all player movement paths on a dark field background.

    Args:
        track_history: {track_id: [(cx, cy), ...]} from TrackAnnotator.
        frame_shape:   (height, width) of the video.
        output_path:   Where to save the PNG.
        tracker_name:  Label for the image.

    Returns:
        Path to saved PNG.
    """
    if not track_history:
        print("[Analytics] No track history — skipping trajectory map.")
        return ""

    h, w = frame_shape
    canvas = np.full((h, w, 3), fill_value=(20, 40, 20), dtype=np.uint8)

    # Draw field lines (simplified cricket pitch lines)
    cv2.line(canvas, (w//2, 0), (w//2, h), (50, 120, 50), 1)
    cv2.ellipse(canvas, (w//2, h//2), (w//6, h//3), 0, 0, 360, (50, 120, 50), 1)

    def _id_color(tid: int) -> Tuple[int, int, int]:
        hue = int((tid * 47) % 180)
        c   = cv2.cvtColor(np.uint8([[[hue, 220, 240]]]), cv2.COLOR_HSV2BGR)[0][0]
        return (int(c[0]), int(c[1]), int(c[2]))

    for tid, pts in track_history.items():
        color = _id_color(tid)
        if len(pts) < 2:
            continue
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i-1], pts[i], color, 2, cv2.LINE_AA)
        # Mark start and end
        cv2.circle(canvas, pts[0],  5, (255, 255, 255), -1)
        cv2.circle(canvas, pts[-1], 5, color,           -1)
        # Label
        cx, cy = pts[-1]
        cv2.putText(
            canvas, f"ID:{tid}",
            (cx+5, cy-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA
        )

    cv2.putText(
        canvas, f"Trajectory Map — {tracker_name}",
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cv2.imwrite(output_path, canvas)
    print(f"[Analytics] Trajectory map saved → {output_path}")
    return output_path


# ─────────────────────────────────────────────────────────
# 4. Tracker Comparison Chart
# ─────────────────────────────────────────────────────────

def plot_tracker_comparison(
    results:     Dict[str, Dict],
    output_path: str = COMPARISON_PATH,
) -> str:
    """
    Saves a bar chart comparing ByteTrack vs BoT-SORT on key metrics.

    Args:
        results: {
            "BOT-SORT":   {"unique_ids": int, "avg_count": float, "id_switches": int},
            "BYTETRACK":  {"unique_ids": int, "avg_count": float, "id_switches": int},
        }
        output_path: Where to save the PNG.

    Returns:
        Path to saved PNG.
    """
    if not results or len(results) < 2:
        print("[Analytics] Need at least 2 trackers for comparison — skipping.")
        return ""

    trackers = list(results.keys())
    metrics  = ["unique_ids", "avg_count", "id_switches"]
    labels   = ["Unique IDs Assigned", "Avg Players/Frame", "Estimated ID Switches"]
    colors   = ["#00C9A7", "#FF6B6B"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor("#16213e")

    for ax, metric, label in zip(axes, metrics, labels):
        vals  = [results[t].get(metric, 0) for t in trackers]
        bars  = ax.bar(trackers, vals, color=colors, width=0.5, edgecolor="#444")
        ax.set_title(label, color="white", fontsize=10, fontweight="bold")
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#444")
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.2,
                f"{val:.1f}" if isinstance(val, float) else str(val),
                ha="center", va="bottom", color="white", fontsize=10, fontweight="bold"
            )

    plt.suptitle(
        "Tracker Comparison: ByteTrack vs BoT-SORT",
        color="white", fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Analytics] Comparison chart saved → {output_path}")
    return output_path


# ─────────────────────────────────────────────────────────
# Helper: Compute ID switch estimate from history
# ─────────────────────────────────────────────────────────

def estimate_id_switches(
    count_log: List[Tuple[int, int]],
    unique_ids: int,
    avg_count:  float,
) -> int:
    """
    Estimates ID switches as (unique IDs assigned) - (avg players per frame).
    A perfect tracker would have unique_ids == avg_count.
    Each extra ID assigned is likely a re-ID failure (new ID after re-entry).
    """
    return max(0, unique_ids - round(avg_count))
