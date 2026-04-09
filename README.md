# Multi-Object Detection and Persistent ID Tracking in Public Sports/Event Footage

**Assignment | AI / Computer Vision / Data Science**

---

## 📋 Overview

This project implements a **modular, production-quality computer vision pipeline** that:

- **Detects** all cricket players in a broadcast video using **YOLOv8s**
- **Tracks** each player with a **persistent unique ID** across all frames using **BoT-SORT with Re-ID**
- **Annotates** the video with bounding boxes, ID labels, and trajectory trails
- **Generates analytics**: spatial heatmaps, trajectory maps, player count charts
- **Compares** two trackers side-by-side: BoT-SORT (primary) vs ByteTrack (baseline)

**Video Source**: [Public YouTube Short](https://youtube.com/shorts/2a0n6PDfYtY)

---

## 🧠 Model & Tracker Choices

| Component | Choice | Reason |
|---|---|---|
| **Detector** | `YOLOv8s` (Ultralytics) | Best CPU speed/accuracy trade-off; COCO pretrained — works out of the box for `person` class |
| **Primary Tracker** | `BoT-SORT` (custom config) | Camera Motion Compensation for broadcast pan/zoom; appearance Re-ID for stable IDs after re-entry |
| **Comparison Tracker** | `ByteTrack` (custom config) | Speed baseline; no CMC or Re-ID — used to demonstrate BoT-SORT's superiority |
| **Annotations** | `supervision` (Roboflow) | Clean, robust bounding box, label, and trajectory trace API |

---

## 📁 Project Structure

```
multi_object_tracking/
│
├── main.py                   ← CLI entry point (argparse)
├── requirements.txt
├── README.md
│
├── configs/
│   ├── config.py             ← ALL hyperparameters and file paths
│   ├── custom_botsort.yaml   ← Tuned BoT-SORT config (ReID enabled, track_buffer=240)
│   └── custom_bytetrack.yaml ← Tuned ByteTrack config (track_buffer=240)
│
├── src/
│   ├── detector.py           ← YOLOv8 person detection wrapper
│   ├── tracker.py            ← BoT-SORT / ByteTrack multi-object tracker wrapper
│   ├── annotator.py          ← Bounding boxes, ID labels, trajectory trails, HUD
│   ├── analytics.py          ← Heatmap, trajectory map, count plot, comparison chart
│   └── utils.py              ← VideoReader/Writer context managers, metadata, screenshots
│
├── notebooks/
│   └── demo.ipynb            ← Step-by-step Jupyter walkthrough
│
├── report/
│   └── technical_report.md   ← 2-page technical writeup
│
├── data/
│   ├── input/input_video.mp4     ← Downloaded source video
│   └── output/                   ← All generated outputs (videos + charts)
│
└── screenshots/              ← Auto-saved annotated sample frames
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone <https://github.com/punityadav2/Multi-Object-Detection-and-Persistent-ID-Tracking>
cd multi_object_tracking
```

### 2. Create a Virtual Environment

> **⚠️ Windows Note:** If your project path contains spaces or is deeply nested, Python's 260-character path limit will break pip. Use a short-path venv:

```powershell
# Windows (recommended)
python -m venv C:\mot_venv
C:\mot_venv\Scripts\activate
```

```bash
# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `lapx` is required by BoT-SORT/ByteTrack's LAP solver on Windows and is included in `requirements.txt`.  
> For GPU acceleration, install CUDA-enabled PyTorch first:  
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`

---

## 🎬 Download the Video

The video is a public cricket YouTube Short. Download it automatically:

```bash
python main.py --download-only
```

Or manually place any `.mp4` file at `data/input/input_video.mp4`.

---

## 🚀 How to Run

### Default run — BoT-SORT, full video
```bash
python main.py
```

### Quick test — first 30 seconds only
```bash
python main.py --max-seconds 30
```

### Run with ByteTrack
```bash
python main.py --tracker bytetrack
```

### Run both trackers + generate comparison chart
```bash
python main.py --compare
```

### Custom input/output paths
```bash
python main.py --input path/to/video.mp4 --output path/to/output.mp4
```

### All CLI options
```
python main.py --help

  --input         Path to input video (default: data/input/input_video.mp4)
  --output        Path for output video (default: data/output/output_botsort.mp4)
  --tracker       botsort | bytetrack  (default: botsort)
  --compare       Run BOTH trackers and generate comparison chart
  --max-seconds   Stop after N seconds (useful for quick tests)
  --download-only Download the configured video and exit
  --url           Override the default video download URL
```

---

## 📊 Output Files

| File | Description |
|---|---|
| `data/output/output_botsort.mp4` | Annotated video — BoT-SORT with Re-ID |
| `data/output/output_bytetrack.mp4` | Annotated video — ByteTrack (comparison) |
| `data/output/heatmap.png` | Spatial heatmap of all player positions |
| `data/output/trajectory_map.png` | Movement paths for all tracked IDs |
| `data/output/count_over_time.png` | Player count line chart across the video |
| `data/output/tracker_comparison.png` | BoT-SORT vs ByteTrack side-by-side bar chart |
| `screenshots/frame_*.png` | Sample annotated frames |

---

## 🔧 Key Configuration

All settings live in `configs/config.py`:

```python
MODEL_NAME            = "yolov8s.pt"   # YOLO variant: n/s/m/l/x
CONFIDENCE_THRESHOLD  = 0.25           # Lowered to catch blurred/occluded players
IOU_THRESHOLD         = 0.45           # NMS IoU threshold
FRAME_SKIP            = 1             # Process every frame (best for ID stability)
TRACE_LENGTH          = 30            # Trajectory trail length in frames
```

Tracker hyperparameters are in `configs/custom_botsort.yaml`:

```yaml
track_buffer:      240    # Frames to remember a lost player (~8 seconds)
match_thresh:      0.9    # IoU match threshold (higher = more lenient)
with_reid:         True   # Appearance Re-ID using YOLO backbone features
appearance_thresh: 0.4    # Appearance similarity threshold (lower = more lenient)
gmc_method:        sparseOptFlow  # Camera motion compensation
```

---

## 📌 Design Decisions

| Decision | Rationale |
|---|---|
| `BoT-SORT` over `ByteTrack` | BoT-SORT has CMC (handles panning cameras) and Re-ID (re-identifies returning players) |
| `YOLOv8s` over nano/medium | Best balance of CPU speed and person detection accuracy |
| `with_reid: True` | Uses YOLO backbone features to match a player's appearance after re-entry — no external model needed |
| `track_buffer: 240` | Accounts for long camera cuts / off-screen durations in sports shorts |
| `FRAME_SKIP = 1` | Processes every frame; critical for tight ID continuity on a short video |
| `CONFIDENCE_THRESHOLD: 0.25` | Allows the tracker to use low-confidence detections to maintain track continuity |

---

## ⚠️ Limitations

1. **CPU speed**: ~5–10 FPS on YOLOv8s without GPU
2. **No fine-tuned model**: Pretrained COCO weights may miss very distant or small players
3. **ID switches on complete re-entry**: When a player fully exits and re-enters the frame, ReID helps but cannot guarantee ID recovery without a dedicated cricket Re-ID model
4. **Umpires tracked**: The `person` class includes umpires — no role-based filtering implemented
5. **Team clustering not implemented**: Requires jersey-colour segmentation

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `ultralytics>=8.2.0` | YOLOv8 detection + built-in BoT-SORT/ByteTrack |
| `supervision>=0.21.0` | Annotation utilities (boxes, labels, trails) |
| `opencv-python>=4.9.0` | Video I/O |
| `torch>=2.2.0` | PyTorch (CPU build by default) |
| `lapx>=0.5.5` | LAP solver for BoT-SORT/ByteTrack Hungarian algorithm |
| `numpy, pandas, matplotlib, seaborn` | Analytics and visualization |
| `yt-dlp` | YouTube video download |
| `tqdm` | Progress bars |

---

## 📄 Technical Report

See [`report/technical_report.md`](report/technical_report.md) for the full writeup covering model choice, tracking strategy, ID consistency method, failure cases, and future improvements.

---

## 👤 Author

**Punit** — AI / Computer Vision Assignment Submission
