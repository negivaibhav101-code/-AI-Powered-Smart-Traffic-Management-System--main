# Smart Traffic Signal Control System 🚦

A Python demo that detects vehicles in intersection video with **Ultralytics YOLO**, counts them in four approach regions, and runs a **simplified two-phase, max-pressure-style signal controller**. It writes an annotated output video with a dashboard showing what the controller sees and decides.

---

## Overview

For each frame of the input video, the program:

1. detects vehicles with an Ultralytics YOLO model;
2. counts the vehicles whose box centre falls inside each of five regions: North, South, East, West and CENTER;
3. passes the counts to the controller, which keeps the current green phase or starts a switch;
4. draws the regions, vehicle trails, signal state and a dashboard, and writes the frame to an output video.

The automatic regions assume a four-way intersection centred in the frame, with each approach entering from one edge (North at the top). For other camera views, provide your own regions in a JSON file (`--roi`).

---

## Features

- Vehicle detection with **Ultralytics YOLO** (default `yolov8n.pt`; any Ultralytics detection model can be passed with `--model`).
- **Simple multi-object tracking**: each vehicle gets an ID and a motion trail (used for display only).
- **Automatic regions** for North (N), South (S), East (E), West (W) and CENTER, or custom regions from a JSON file.
- **Max-pressure-style controller** with two phases:
  - compares the vehicle counts of the NS and EW approaches;
  - enforces minimum and maximum green times and a clearance interval between switches;
  - includes a CENTER spillback term (see [Known limitations](#known-limitations));
  - supports a manual emergency window that forces a chosen phase.
- **Dashboard** next to the video showing the phase, counts, pressures, timers, a sparkline of the total count and the live FPS.

---

## Key Components

### Vehicle Detection

- Uses Ultralytics YOLO (default `yolov8n.pt`; any Ultralytics detection model can be passed with `--model`).
- Keeps detections labelled car, truck, bus, motorcycle (or motorbike) and bicycle; all other classes are ignored.
- Confidence threshold (`--conf`, default 0.25) and input image size (`--imgsz`, default 640) are configurable.
- The device can be set with `--device` (`cpu`, `cuda` or `mps`); if it is not set, Ultralytics uses its default.

![Sample detection output](https://github.com/user-attachments/assets/eecde89c-e063-4478-924a-035085140206)

### Regions (ROIs)

- By default the frame is split along its two diagonals into four triangles (N at the top, S at the bottom, W on the left, E on the right). A CENTER rectangle, 26% of the frame's width and height, sits in the middle.
- A vehicle is counted in every region that contains the centre of its box, so a vehicle in CENTER is also counted in one of the four triangles.
- Counts are smoothed with a moving average over about 0.4 s of video and rounded down.
- Custom regions can be loaded with `--roi regions.json`. The file must define `N`, `S`, `E` and `W` as lists of `[x, y]` pixel points; if `CENTER` is missing, the default rectangle is added. Example:

  ```json
  {
    "N": [[0, 0], [1280, 0], [640, 360]],
    "S": [[0, 720], [1280, 720], [640, 360]],
    "E": [[1280, 0], [1280, 720], [640, 360]],
    "W": [[0, 0], [0, 720], [640, 360]]
  }
  ```

### Tracking (`tracker.py`)

- On each frame, every existing track takes the nearest unmatched detection within 48 pixels (greedy matching, one track at a time).
- A detection that no track takes starts a new track with a new ID.
- A track that goes unmatched for more than 10 frames is removed. (The 48-pixel and 10-frame values are set in `main.py`.)
- Each track keeps its last 32 positions as a trail and a smoothed per-frame velocity.
- The tracker is used only for drawing: a trail is orange when the vehicle moves mostly horizontally and green when it moves mostly vertically. Velocity is not used to tell moving traffic from queued vehicles, and the controller uses the per-frame detection counts, not the tracks.

### Controller (`controller.py`)

A simplified two-phase, max-pressure-style controller for one intersection:

- **Phase 0:** NS green, EW red.
- **Phase 1:** EW green, NS red.

Each phase's pressure is the summed vehicle count of its two approaches, minus a spillback term:

$$P_{NS} = (N + S) - \alpha \cdot C \cdot [C \ge L], \qquad P_{EW} = (E + W) - \alpha \cdot C \cdot [C \ge L]$$

where C is the CENTER count, α is `--alpha` (default 0.3), L is `--spill_limit` (default 14), and [C ≥ L] is 1 when the CENTER count has reached the limit and 0 otherwise.

- Every `--epoch` seconds (default 2.0), the controller compares the two pressures. If the phase that is not green has the higher pressure (a tie counts for NS) and the current phase has been green for at least `--min_green` seconds (default 4.0), it starts a switch.
- When a phase has been green for `--max_green` seconds (default 18.0), the controller switches regardless of the pressures.
- Every switch goes through an all-yellow clearance interval of `--clearance` seconds (default 2.0) before the new phase turns green.
- All timings are in video time (frame number ÷ the video's frame rate), not wall-clock time.

The idea comes from max-pressure signal control (Varaiya, 2013), which was inspired by the back-pressure scheduling result for networks of Tassiulas & Ephremides (1992). This version is much simpler: it uses only the counts on the incoming approaches (no downstream queues) and controls a single intersection.

### Emergency Mode (manual)

- A manual time window set by three flags: `--emergency_at` (start, in seconds of video), `--emergency_for` (length, in seconds) and `--emergency_dir` (`NS` or `EW`, default `EW`).
- During the window, if the chosen phase is not green, the controller waits until the current phase has had its minimum green, runs the clearance interval, then switches to the chosen phase. It holds that phase until the window ends; pressure decisions and the max-green limit are paused meanwhile.
- It is off by default (both values are 0), and the window must start after 0 s.
- Automatic emergency-vehicle detection is not implemented. The dashboard does not show when emergency mode is active.

### Dashboard Visualization

A panel (32% of the video's width) is added to the right of each frame. It shows:

- the current phase (NS or EW) in a coloured badge
- the vehicle counts in N, S, E, W and CENTER
- the NS and EW pressures, as bars
- timers: time in the current phase, remaining clearance, and the epoch / min green / max green settings
- a sparkline of the total count (N + S + E + W) over the last 80 frames
- the live FPS, measured as each frame is processed
- captions explaining the decision rule

On the video itself, the regions are shaded and labelled, vehicle trails are drawn, and coloured bars along the edges show the signals: the top and bottom bars for NS, the left and right bars for EW (green, red, or yellow during clearance).

---

## System Architecture

1. **Input and detection**
   - Reads frames with OpenCV from `--video`, which accepts any file path or URL that OpenCV's `VideoCapture` can open. Streaming (for example RTSP) has not been tested.
   - Runs the YOLO model on each frame and keeps car, truck, bus, motorcycle/motorbike and bicycle detections.
   - Counts the box centres that fall inside the N, S, E, W and CENTER regions.

2. **Tracking**
   - Matches each detection to the nearest existing track within 48 pixels, or starts a new track.
   - Used only to draw vehicle trails; it does not affect the counts or the controller.

3. **Control**
   - Phase 0 (NS green) and Phase 1 (EW green).
   - Pressure per phase = summed count of its two approaches, minus the spillback term (see [Controller](#controller-controllerpy)).
   - Decides every `--epoch` seconds, switches only after `--min_green`, and always switches at `--max_green`.

4. **Output**
   - Writes the annotated frames and dashboard to `--out` (default `out_1decision.mp4`) at the input video's frame rate, and prints `[OK] Saved: <file>` when done. There is no live preview window.

---

## Engineering Highlights

- **Two-phase max-pressure-style control:** gives green to the direction whose two approaches hold more vehicles, within minimum/maximum green times and with a clearance interval between switches.
- **Detection plus a lightweight tracker:** Ultralytics YOLO detections are paired with a greedy nearest-centroid tracker that draws vehicle trails. The dashboard shows live FPS; performance has not been benchmarked.
- **Spillback term:** when the CENTER count reaches `--spill_limit`, α × CENTER count is subtracted from both pressures. Because both are reduced by the same amount, it does not change the decision yet (see [Known limitations](#known-limitations)).
- **Manual emergency override:** a time window set on the command line forces a chosen phase after minimum green and clearance. Automatic emergency-vehicle detection is not implemented.

---

## Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Bring your own intersection video: no input video is included in this repo. Then run:

```bash
python main.py --video path/to/your_intersection.mp4
```

The annotated video is saved as `out_1decision.mp4` (change it with `--out`). If `--video` is not given, `main.py` looks for `Surveillance Camera Footage.mp4` in the current folder.

Example with more options:

```bash
python main.py --video path/to/your_intersection.mp4 --out out_1decision.mp4 --device cuda --conf 0.25 --epoch 2.0
```

Example with a manual emergency window (NS green from 30 s to 45 s of video):

```bash
python main.py --video path/to/your_intersection.mp4 --emergency_at 30 --emergency_for 15 --emergency_dir NS
```

All options (from `main.py`):

| Flag | Default | Meaning |
|---|---|---|
| `--video` | `Surveillance Camera Footage.mp4` | Input video file path or URL |
| `--out` | `out_1decision.mp4` | Output video file |
| `--roi` | none | Optional ROI JSON file (automatic regions if not given) |
| `--model` | `yolov8n.pt` | Ultralytics detection model |
| `--device` | none | `cpu`, `cuda` or `mps` |
| `--imgsz` | 640 | Detection input size |
| `--conf` | 0.25 | Detection confidence threshold |
| `--epoch` | 2.0 | Seconds between decisions |
| `--min_green` | 4.0 | Minimum green time (s) |
| `--max_green` | 18.0 | Maximum green time (s) |
| `--clearance` | 2.0 | Clearance interval (s) |
| `--alpha` | 0.3 | Weight of the CENTER spillback term |
| `--spill_limit` | 14 | CENTER count at which the spillback term applies |
| `--emergency_at` | 0.0 | Emergency window start (s of video; 0 = off) |
| `--emergency_for` | 0.0 | Emergency window length (s; 0 = off) |
| `--emergency_dir` | `EW` | Phase to force during the window (`NS` or `EW`) |
| `--max_frames` | 0 | Stop after this many frames (0 = whole video) |

---

## Known limitations

- The CENTER spillback penalty is currently subtracted equally from both phases, so it does not change the phase decision.
- Emergency mode is manual: it runs only in a time window set on the command line.
- FPS has not been benchmarked.
- RTSP streams are untested.

---

## Future work

- Evaluate against fixed-time control in SUMO.

---

## References

- P. Varaiya, "Max pressure control of a network of signalized intersections," *Transportation Research Part C: Emerging Technologies*, vol. 36, pp. 177–195, 2013.
- L. Tassiulas and A. Ephremides, "Stability properties of constrained queueing systems and scheduling policies for maximum throughput in multihop radio networks," *IEEE Transactions on Automatic Control*, vol. 37, no. 12, pp. 1936–1948, 1992.
