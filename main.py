"""
main.py
=======
CLI entry point for the Multi-Object Detection & Persistent ID Tracking pipeline.

Usage examples:
    # Download the public cricket video
    python main.py --download-only

    # Run with default tracker (BoT-SORT)
    python main.py

    # Run with ByteTrack
    python main.py --tracker bytetrack

    # Run both trackers and compare
    python main.py --compare

    # Custom input/output
    python main.py --input data/input/my_video.mp4 --output data/output/result.mp4

    # Only process first 30 seconds
    python main.py --max-seconds 30
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Tuple

# ── Project imports ──────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from configs.config import (
    INPUT_VIDEO, OUTPUT_VIDEO_BOTSORT, OUTPUT_VIDEO_BYTETRACK,
    SCREENSHOTS_DIR, FRAME_SKIP, SCREENSHOT_INTERVAL, MAX_SCREENSHOTS,
    VIDEO_SOURCE_URL,
)
from src.tracker   import MultiObjectTracker
from src.annotator import TrackAnnotator
from src.analytics import (
    plot_count_over_time,
    generate_heatmap,
    draw_trajectory_map,
    plot_tracker_comparison,
    estimate_id_switches,
)
from src.utils import (
    VideoReader, VideoWriter,
    get_video_info, print_video_info,
    save_screenshot, check_video_exists,
    progress_bar,
)


# ═════════════════════════════════════════════════════════
# Video Download
# ═════════════════════════════════════════════════════════

def download_video(url: str, output_path: str) -> None:
    """
    Downloads a public YouTube video using yt-dlp.

    Args:
        url:         YouTube video URL.
        output_path: Where to save the .mp4 file.
    """
    import subprocess
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # yt-dlp: download best mp4 up to 720p (manageable size for CPU processing)
    cmd = [
        "yt-dlp",
        "-f", "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4][height<=720]",
        "--merge-output-format", "mp4",
        "-o", output_path,
        "--no-playlist",
        url,
    ]
    print(f"\n[Download] Fetching video from:\n  {url}\n")
    result = subprocess.run(cmd, check=True)
    if result.returncode == 0:
        print(f"[Download] Saved to: {output_path} ✓")
    else:
        raise RuntimeError("yt-dlp download failed. Check the URL and your internet connection.")


# ═════════════════════════════════════════════════════════
# Core Pipeline
# ═════════════════════════════════════════════════════════

def run_pipeline(
    input_path:   str,
    output_path:  str,
    tracker_name: str   = "botsort",
    frame_skip:   int   = FRAME_SKIP,
    max_seconds:  float = None,
    save_shots:   bool  = True,
) -> Dict:
    """
    Runs the full detection → tracking → annotation pipeline on a video.

    Args:
        input_path:   Path to the input .mp4 video.
        output_path:  Path for the annotated output .mp4.
        tracker_name: 'botsort' or 'bytetrack'.
        frame_skip:   Process every Nth frame (1 = all frames).
        max_seconds:  Stop after this many seconds (None = full video).
        save_shots:   Whether to save sample screenshots.

    Returns:
        dict with pipeline stats: {
            unique_ids, avg_count, id_switches, fps, duration, count_log, track_history
        }
    """
    check_video_exists(input_path)
    print_video_info(input_path)

    info       = get_video_info(input_path)
    video_fps  = info["fps"]
    vid_w      = info["width"]
    vid_h      = info["height"]
    total_frms = info["total_frames"]

    max_frames = int(max_seconds * video_fps) if max_seconds else total_frms

    # Output FPS accounts for frame skipping (keep playback speed correct)
    out_fps = video_fps / frame_skip

    # Tracker label
    tracker_label = tracker_name.upper().replace("BOTSORT", "BOT-SORT")

    print(f"\n{'='*50}")
    print(f"  Running pipeline with {tracker_label}")
    print(f"  Frame skip : {frame_skip}  |  Output FPS : {out_fps:.1f}")
    print(f"{'='*50}\n")

    tracker    = MultiObjectTracker(tracker=tracker_name, device="cpu")
    annotator  = TrackAnnotator(tracker_name=tracker_label)

    count_log: List[Tuple[int, int]] = []
    seen_ids:  set = set()
    shot_count = 0
    t_start    = time.time()

    with VideoReader(input_path, skip=frame_skip) as reader, \
         VideoWriter(output_path, out_fps, vid_w, vid_h) as writer:

        for frame_idx, frame in reader:
            # Stop if max duration reached
            if frame_idx >= max_frames:
                break

            # ── Track ────────────────────────────────────────────
            detections = tracker.track(frame)

            # Collect unique IDs
            if detections.tracker_id is not None and len(detections.tracker_id) > 0:
                for tid in detections.tracker_id:
                    seen_ids.add(int(tid))

            # Log player count
            n_players = len(detections) if detections is not None else 0
            count_log.append((frame_idx, n_players))

            # ── Annotate ─────────────────────────────────────────
            annotated = annotator.annotate(
                frame=frame,
                detections=detections,
                frame_idx=frame_idx,
                fps=video_fps,
            )

            # ── Write frame ──────────────────────────────────────
            writer.write(annotated)

            # ── Screenshot ───────────────────────────────────────
            if save_shots and shot_count < MAX_SCREENSHOTS:
                if (frame_idx // frame_skip) % SCREENSHOT_INTERVAL == 0 and frame_idx > 0:
                    save_screenshot(annotated, frame_idx, SCREENSHOTS_DIR)
                    shot_count += 1

            # ── Progress ─────────────────────────────────────────
            print(progress_bar(frame_idx, min(max_frames, total_frms)), end="", flush=True)

    elapsed = time.time() - t_start
    print(f"\n\n[Pipeline] Done in {elapsed:.1f}s")
    print(f"[Pipeline] Output saved → {output_path}")

    avg_count = (
        sum(c for _, c in count_log) / len(count_log) if count_log else 0
    )
    unique_ids = len(seen_ids)
    id_switches = estimate_id_switches(count_log, unique_ids, avg_count)

    print(f"\n[Stats — {tracker_label}]")
    print(f"  Unique IDs assigned   : {unique_ids}")
    print(f"  Avg players per frame : {avg_count:.1f}")
    print(f"  Est. ID switches      : {id_switches}")

    return {
        "unique_ids":    unique_ids,
        "avg_count":     avg_count,
        "id_switches":   id_switches,
        "fps":           video_fps,
        "duration":      info["duration_seconds"],
        "count_log":     count_log,
        "track_history": annotator.get_history(),
        "frame_shape":   (vid_h, vid_w),
        "tracker_label": tracker_label,
    }


# ═════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Object Detection & Persistent ID Tracking — Cricket Video Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", default=INPUT_VIDEO,
        help="Path to input video (.mp4)"
    )
    parser.add_argument(
        "--output", default=OUTPUT_VIDEO_BOTSORT,
        help="Path for annotated output video"
    )
    parser.add_argument(
        "--tracker", default="botsort",
        choices=["botsort", "bytetrack"],
        help="Tracking algorithm to use"
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Run BOTH trackers and generate a comparison chart"
    )
    parser.add_argument(
        "--skip", type=int, default=FRAME_SKIP,
        help="Process every Nth frame (higher = faster, less smooth)"
    )
    parser.add_argument(
        "--max-seconds", type=float, default=None,
        help="Only process first N seconds of the video"
    )
    parser.add_argument(
        "--download-only", action="store_true",
        help="Only download the video (uses VIDEO_SOURCE_URL from config)"
    )
    parser.add_argument(
        "--url", default=VIDEO_SOURCE_URL,
        help="YouTube URL to download (overrides config)"
    )
    return parser.parse_args()


# ═════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()

    # ── Download-only mode ────────────────────────────────
    if args.download_only:
        if "PLACEHOLDER" in args.url:
            print(
                "\n[ERROR] No video URL configured.\n"
                "  Edit VIDEO_SOURCE_URL in configs/config.py, or pass --url <YouTube URL>\n"
            )
            sys.exit(1)
        download_video(args.url, args.input)
        return

    # ── Single tracker run ───────────────────────────────
    if not args.compare:
        result = run_pipeline(
            input_path=args.input,
            output_path=args.output,
            tracker_name=args.tracker,
            frame_skip=args.skip,
            max_seconds=args.max_seconds,
        )
        # Generate analytics
        plot_count_over_time(
            result["count_log"], result["fps"],
            tracker_name=result["tracker_label"]
        )
        generate_heatmap(
            result["track_history"], result["frame_shape"],
            tracker_name=result["tracker_label"]
        )
        draw_trajectory_map(
            result["track_history"], result["frame_shape"],
            tracker_name=result["tracker_label"]
        )

    # ── Comparison run (both trackers) ──────────────────
    else:
        print("\n[Main] Running comparison mode: BoT-SORT vs ByteTrack\n")

        result_bot = run_pipeline(
            input_path=args.input,
            output_path=OUTPUT_VIDEO_BOTSORT,
            tracker_name="botsort",
            frame_skip=args.skip,
            max_seconds=args.max_seconds,
        )
        result_byte = run_pipeline(
            input_path=args.input,
            output_path=OUTPUT_VIDEO_BYTETRACK,
            tracker_name="bytetrack",
            frame_skip=args.skip,
            max_seconds=args.max_seconds,
        )

        # Analytics for primary tracker (BoT-SORT)
        plot_count_over_time(
            result_bot["count_log"], result_bot["fps"],
            tracker_name="BOT-SORT"
        )
        generate_heatmap(
            result_bot["track_history"], result_bot["frame_shape"],
            tracker_name="BOT-SORT"
        )
        draw_trajectory_map(
            result_bot["track_history"], result_bot["frame_shape"],
            tracker_name="BOT-SORT"
        )

        # Comparison chart
        comparison_data = {
            "BOT-SORT":   {
                "unique_ids":  result_bot["unique_ids"],
                "avg_count":   result_bot["avg_count"],
                "id_switches": result_bot["id_switches"],
            },
            "BYTETRACK": {
                "unique_ids":  result_byte["unique_ids"],
                "avg_count":   result_byte["avg_count"],
                "id_switches": result_byte["id_switches"],
            },
        }
        plot_tracker_comparison(comparison_data)
        print("\n[Main] Comparison complete. Check data/output/ for all results.")

    print("\n✅ Pipeline finished successfully!\n")
    print("  Annotated video   → data/output/")
    print("  Heatmap           → data/output/heatmap.png")
    print("  Trajectory map    → data/output/trajectory_map.png")
    print("  Count over time   → data/output/count_over_time.png")
    print("  Screenshots       → screenshots/")


if __name__ == "__main__":
    main()
