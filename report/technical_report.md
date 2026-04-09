# Technical Report
## Multi-Object Detection and Persistent ID Tracking in Public Sports/Event Footage

---

## 1. Problem Statement

The objective is to build a computer vision pipeline capable of:

- Detecting all moving players visible in a cricket broadcast video
- Assigning each player a **unique persistent ID** that remains stable across the full video duration
- Handling real-world challenges: camera pan/zoom, motion blur, occlusion, players leaving and re-entering the frame, and multiple similar-looking people

The pipeline is evaluated on **ID consistency** (how few times the same person gets a new ID), **detection coverage** (how many players are found), and **visual clarity** of the annotated output.

---

## 2. Detector: YOLOv8s

### Choice Rationale

**YOLOv8** (You Only Look Once, version 8 by Ultralytics) is the current industry standard for real-time single-stage object detection, providing an excellent balance between speed and accuracy.

The **small variant** (`yolov8s.pt`) was selected for the following reasons:

| Consideration | Decision |
|---|---|
| **Hardware** | CPU-only environment; YOLOv8s achieves ~5–10 FPS on CPU, acceptable for offline processing |
| **Pretrained weights** | COCO-trained, includes `person` (class 0) — no fine-tuning required |
| **Confidence threshold** | Set to `0.25` (lower than default `0.5`) to catch blurred or partially occluded players |
| **Class filtering** | Only `class_id = 0` (person) detections are passed to the tracker |

### Alternatives Considered

- **`YOLOv8n` (nano)**: Faster but noticeably lower accuracy on mid-field and distant players
- **`YOLOv8m` (medium)**: Better accuracy but ~2× slower — not suitable for CPU-only inference
- **`YOLOv9 / RT-DETR`**: State-of-the-art accuracy but significantly slower; ecosystem integration with Ultralytics trackers is less mature

---

## 3. Tracking Algorithm

### Primary Tracker: BoT-SORT (with Custom Configuration)

**BoT-SORT** (Bootstrapped Object Tracking with SORT) was selected as the primary tracker. It extends the classic SORT algorithm with two critical enhancements specifically beneficial for sports broadcast footage:

#### 3.1 Camera Motion Compensation (CMC)

Cricket broadcast cameras continuously pan, tilt, and zoom — especially on boundaries and fast deliveries. Standard IoU-based tracking assumes a **stationary camera**: when the camera moves, the Kalman filter's predicted position drifts away from the actual player position, causing false ID switches.

BoT-SORT uses **sparse optical flow** (`sparseOptFlow` via OpenCV) to estimate the global motion between consecutive frames. This motion is subtracted from the Kalman filter prediction before IoU association, effectively "stabilising" the view for the tracker. This is the single most important feature for broadcast sports tracking.

#### 3.2 Appearance Re-Identification (Re-ID)

When a player exits the frame (e.g., a fielder runs near the boundary) and re-enters seconds later, a motion-only tracker will assign them a **new ID** because there is no spatial continuity.

BoT-SORT's Re-ID module compares the **visual appearance** (feature embeddings from the YOLO backbone, via `model: auto`) of the returning detection against the embeddings of all recently-lost tracks. If the appearance similarity is above `appearance_thresh: 0.4`, the old ID is re-assigned.

Key tuned parameters:

```yaml
track_buffer:       240     # Remembers lost players for ~8 seconds at 30fps
match_thresh:       0.9     # Lenient IoU matching for fast-moving players  
with_reid:          True    # Enables appearance-based re-identification
appearance_thresh:  0.4     # Lowered from default 0.8 for more lenient re-ID
gmc_method:         sparseOptFlow  # Camera motion compensation
```

#### 3.3 Two-Stage Detection Association

BoT-SORT performs a two-stage matching process:
1. **Stage 1**: Match existing tracks to high-confidence detections first
2. **Stage 2**: Attempt to recover remaining unmatched tracks using low-confidence detections

This prevents tracks from being dropped when a player is partially occluded and their detection confidence drops temporarily.

### Comparison Tracker: ByteTrack

ByteTrack was implemented as a **baseline comparison** to fulfil the optional enhancement of evaluating two approaches. It is faster than BoT-SORT but lacks CMC and Re-ID, resulting in more ID switches in panning broadcast footage.

| Property | BoT-SORT | ByteTrack |
|---|---|---|
| Camera Motion Compensation | ✅ Yes (optical flow) | ❌ No |
| Appearance Re-ID | ✅ Yes (YOLO features) | ❌ No |
| Two-stage detection recovery | ✅ Yes | ✅ Yes |
| CPU Speed | Moderate | Fast |
| ID Stability in Broadcast | **Superior** | Lower |

Both trackers use the same custom `track_buffer: 240` configuration to ensure a fair comparison of the base algorithms.

---

## 4. How ID Consistency is Maintained

ID stability is achieved through a **layered, multi-mechanism strategy**:

1. **Kalman Filter** — Each active track uses a Kalman filter to predict where the player will be in the next frame, even without a detection. This bridges 1–2 missed frames during minor occlusions.

2. **Camera Motion Compensation** — Global frame motion is subtracted from Kalman predictions before IoU matching, preventing the camera movement from breaking associations.

3. **IoU Association (Hungarian Algorithm)** — Detections are matched to predicted track positions by maximising total IoU overlap. The `match_thresh: 0.9` setting allows more lenient matching for fast-moving players.

4. **Appearance Re-ID** — If a player returns to the frame within the `track_buffer` window (240 frames, ~8 seconds), their visual embedding is compared to lost tracks and the best appearance match restores the original ID.

5. **Extended Track Memory** — `track_buffer: 240` (increased from the default `30`) keeps "lost" tracks alive much longer, giving Re-ID more opportunity to reconnect returning players.

6. **Per-Frame Processing** — `FRAME_SKIP = 1` ensures every single frame is processed. Skipping frames creates prediction gaps that cause tracks to diverge, increasing ID switches.

---

## 5. Challenges Encountered

**5.1 Camera Panning on a Sports Short**
The chosen YouTube Short features rapid camera movement following Sanju Samson. Without CMC, IoU matching fails almost immediately. BoT-SORT's sparse optical flow was the direct solution.

**5.2 Players Exiting and Re-Entering Frame**
Short-format sports clips often cut quickly between angles. A player fully visible in one shot may disappear and reappear from a different edge. This required enabling `with_reid: True` and a large `track_buffer`.

**5.3 Windows Path-Length Limit**
The Windows 260-character path limit prevented pip from creating a virtual environment inside the project folder (which is on a long Desktop path). Resolved by creating the venv at `C:\mot_venv`.

**5.4 Missing LAP Solver**
Ultralytics' BoT-SORT and ByteTrack require the `lap` package for the Hungarian algorithm. The standard `lap` package does not have Windows wheels for Python 3.10+. Resolved using `lapx`, a Windows-compatible drop-in replacement.

**5.5 Similar Appearance (Same Team)**
Players in the same team wear identical jerseys. When two players are close together and both run out of view, Re-ID based on generic YOLO features may swap their IDs on return. A dedicated cricket-jersey Re-ID model would be needed to fully solve this.

---

## 6. Failure Cases

| Failure Case | Cause | Mitigation Applied |
|---|---|---|
| Player re-given new ID after full frame exit | Motion-only trackers fail at re-entry | Re-ID enabled (`with_reid: True`) |
| ID swap between two same-jersey players | Identical appearance; insufficient feature discriminability | `appearance_thresh` lowered; future: fine-tuned Re-ID model |
| Umpire tracked alongside players | `person` class includes umpires | Out of scope; role classification not implemented |
| Missed detection on distant fielders | Small pixel area (~10×30px) below YOLO's reliable range | `CONFIDENCE_THRESHOLD` lowered to `0.25` |
| Brief ID switch on fast camera pan | Optical flow estimate imperfect on extreme motion | Accepted limitation; CMC partially mitigates |

---

## 7. Future Improvements

1. **Fine-tune YOLOv8 on Cricket Data** — Datasets such as CricketDet or custom-annotated footage would dramatically improve detection of distant fielders.

2. **Cricket-Specific Re-ID Model** — Replace generic YOLO backbone features with a dedicated person Re-ID model (e.g., OSNet) fine-tuned on cricket jersey embeddings to resolve same-team confusion.

3. **Jersey Colour Team Clustering** — Use per-bounding-box HSV colour histograms to cluster detections into two teams (batting vs. fielding) and overlay team labels.

4. **Bird's-Eye View Projection** — Apply a homography transform (calibrated from known pitch length: 20.12 m) to project detections to a top-down tactical view for movement analytics.

5. **Speed Estimation** — Combine the homography calibration with trajectory deltas to compute player speed in metres-per-second.

6. **Pose Estimation** — Integrate `yolov8-pose` to detect 17 body keypoints per player and classify actions (bowling, batting, catching, running).

---

## 8. Pipeline Architecture

```
[Cricket Video (MP4)]
        │
        ▼
[VideoReader — process every frame (FRAME_SKIP=1)]
        │
        ▼
[YOLOv8s Detector — conf=0.25, class=person only]
        │  Detections: bounding boxes + confidence scores
        ▼
[BoT-SORT Tracker — CMC + Re-ID + track_buffer=240]
        │  Detections + Tracker IDs
        ▼
[TrackAnnotator — boxes, ID labels, trajectory trails, HUD]
        │  Annotated frame
        ▼
[VideoWriter → output_botsort.mp4]
        │
        ▼
[Analytics Engine]
    ├── heatmap.png            (spatial player density)
    ├── trajectory_map.png     (movement paths per ID)
    ├── count_over_time.png    (number of players per frame)
    └── tracker_comparison.png (BoT-SORT vs ByteTrack)
```

---

*Report prepared as part of the AI / Computer Vision assignment submission.*
