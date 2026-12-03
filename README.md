# Military Target Movement Detector

Automatic **detection of military vehicles** (tanks, armoured vehicles, military trucks,
artillery) in **drone / aerial video**, with a persistent ID for each target and a decision,
frame by frame, whether the target is **MOVING** or **STATIONARY**, also when the camera
itself is moving. It is **ready to use: no training is needed**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/albajawee/military-movement-detector/blob/main/colab_demo.ipynb)

![Example output on public-domain drone footage](docs/demo_frames.jpg)

*Red = MOVING (arrow = direction, speed in px/s), amber = STATIONARY, grey = still being
analysed. Coloured masks = segmentation of each vehicle; lines = trajectory over the ground.*

---

## 1. Quick start

### Option A: in the browser with Google Colab (nothing to install)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/albajawee/military-movement-detector/blob/main/colab_demo.ipynb)

Click the badge (you need a Google account), choose **Runtime → Change runtime type → T4 GPU**,
then **Runtime → Run all**. If Colab warns that the notebook was not written by Google, click
**Run anyway**. The notebook installs everything, runs the detector on a sample drone video,
plays the result, and lets you upload your own video.

### Option B: on your own computer

Needs Python 3.9 or newer and git (pip uses git to install the CLIP tokenizer). Tested on
macOS with an Apple M4.

macOS / Linux:

```bash
git clone https://github.com/albajawee/military-movement-detector.git
cd military-movement-detector
bash setup.sh                       # once: creates .venv and installs the dependencies
source .venv/bin/activate
python detect_movement.py --source samples/bradley_aerial.webm
```

Windows (PowerShell; not tested):

```powershell
git clone https://github.com/albajawee/military-movement-detector.git
cd military-movement-detector
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python detect_movement.py --source samples/bradley_aerial.webm
```

Results are written to `outputs/bradley_aerial/`. The first run downloads the model files
(~330 MB) into `weights/`. The results of every test in section 4 are already in `outputs/`,
so you can watch the annotated videos without running anything.

* **Speed.** The GPU is used automatically (NVIDIA CUDA or Apple Silicon): about 4 frames/s on
  an Apple M4. Without a GPU it is much slower, so try `--imgsz 640 --duration 10` first.
* **Windows with an NVIDIA GPU.** pip installs the CPU-only PyTorch on Windows. Install the
  CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) first, then run
  `pip install -r requirements.txt`.
* **"running scripts is disabled on this system"** when activating on Windows: run
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same PowerShell window,
  then activate again.
* **An OpenCV error about the `avc1` / H.264 encoder** (common on Linux and Windows) is
  harmless: the video is then saved as MPEG-4 instead. If your browser cannot play it, use VLC.

| Example | What it does |
|---|---|
| `--source my_video.mp4` | any video (mp4, mov, avi, webm, …) |
| `--source my_folder/` | every image and video in a folder |
| `--source my_video.mp4 --show` | live preview window while processing (press `q` to stop) |
| `--source 0 --show` | webcam / live camera (not tested in this project) |
| `--imgsz 640` | about 2× faster; fine when targets are large in the frame |
| `--start 30 --duration 20` | process only 20 s starting at 0:30 |
| `--mpp 0.12` | metres per pixel (known for nadir aerial footage), speeds shown in km/h |
| `--model path/to/best.pt` | use a **custom trained** YOLO model instead |
| `--classes "tank=tank\|battle tank, truck=military truck"` | change what to look for (text prompts) |
| `--no-cmc` | switch camera-motion compensation off (ablation) |

`python detect_movement.py --help` lists every option.

## 2. Outputs

| File | Content |
|---|---|
| `<name>_annotated.mp4` | H.264 video (MPEG-4 where H.264 is not available) with boxes, masks, IDs, MOVING/STATIONARY, direction arrows, trails and a status panel |
| `<name>_tracks.csv` | one row per target per frame: `frame, time_s, track_id, label, conf, x1, y1, x2, y2, cx, cy, state, speed_px_s, speed_bodylen_s, heading_deg, direction, speed_kmh, radial_rate, cam_dx_px, cam_dy_px` |
| `<name>_summary.json` | one entry per target: label, first/last seen, duration, mean confidence, % of time moving, max speed, path length, verdict |
| `image_detections.csv`, `*_detected.jpg` | when the input is still images (detection only, no movement) |

## 3. Method

```
 video frame
     │
     ▼
 [1] DETECT    YOLOE-26L open-vocabulary detector + instance segmentation (Ultralytics).
     │         Text prompts ("tank", "armored personnel carrier", "military truck",
     │         "self-propelled howitzer", "military vehicle", ...) are encoded by
     │         MobileCLIP2, so no training on military data is needed.
     ▼
 [2] TRACK     BoT-SORT multi-object tracker (Kalman filter + IoU association + its own
     │         camera-motion model): each vehicle keeps the same ID; low-score boxes are
     │         used only to continue existing tracks (ByteTrack-style two-stage matching).
     ▼
 [3] CAMERA    a) global: Shi-Tomasi corners on the background (vehicles masked out),
     MOTION       pyramidal Lucas-Kanade optical flow with a forward-backward check,
     │            RANSAC similarity transform (pan, zoom, rotation).
     │         b) local: median optical flow of the ground in a ring around EACH vehicle,
     │            from 0.4x to 1.5x the box size away (the vehicle's own shadow and dust
     │            are skipped). In oblique drone views the near ground moves faster than
     │            the horizon (parallax), so each vehicle is compared with its own
     │            surroundings. Falls back to (a) when the ring has too little texture.
     ▼
 [4] MOVEMENT  ground-relative path of each vehicle, least-squares velocity:
     │         MOVING if speed over 1 s > 0.10 body-lengths/s (stays MOVING until < 0.06),
     │         or, for slow but steady vehicles, speed over 3 s > 0.05 body-lengths/s.
     │         Body-lengths/s makes the rule scale-invariant (near and far targets).
     │         Apparent-size change is a second cue (approach / recede). Boxes cut by the
     │         image border are not used for the decision (their centre is unreliable).
     ▼
 [5] OUTPUT    annotated video, CSV log, JSON summary
```

Why an open-vocabulary detector? A detector trained from a small military dataset tends to
over-fit and generalise poorly to new footage. YOLOE was pre-trained on millions of images
with text descriptions, so it already knows what "a tank" or "an armoured personnel carrier"
looks like, from the ground and from the air, and new vehicle types can be added by changing
the text prompts.

## 4. Evaluation

### 4.1 Choice of detector and settings

17 test images (5 photos + 12 video frames, aerial and ground level, 1 image with no vehicle),
counting vehicle detections with confidence ≥ 0.25 (all detections checked visually):

| Model | Input size | Detections ≥ 0.25 | Time / image (Apple M4) |
|---|---|---|---|
| YOLOE-26L | 640 | 19 | 0.10 s |
| **YOLOE-26L** | **1280** | **30** | 0.20 s |
| YOLOE-26X | 1280 | 24–27 | 0.39 s |

* **1280 input** is needed for drone footage: the small, distant vehicles are only found at 1280.
* **YOLOE-26L** is as accurate as the larger 26X and twice as fast, so it is the default.
* Adding civilian look-alike classes (car, tractor, …) as decoys **hurt** recall in aerial
  footage (distant military vehicles were labelled "tractor"), so decoys are off by default
  (`--distractors "car,bus"` turns them on for footage with civilian traffic).
* The image with no vehicle produced no detection; one false alarm was seen in 17 images
  (a guard hut next to a tank).

### 4.2 Movement decision against ground truth (synthetic test)

`python tools/synthetic_motion_test.py` builds a video from one still drone frame: a virtual
camera pans (~110 px/s) and zooms in 10 %, so the 2 vehicles in the still are truly
**stationary**; a third vehicle is blended in and driven over the ground at a known speed
(128.5 px/s, heading 79.5°). Every per-frame decision is compared with the ground truth:

| Per-frame decision correct | Parked vehicles (2) | Moving vehicle (1) |
|---|---|---|
| **Camera-motion compensation ON (default)** | **100 %** (231 / 231 frames) | **100 %** (137 / 137 frames) |
| Compensation OFF (ablation, `--no-cmc`) | 0 % (0 / 231) | 100 % (137 / 137) |

* With compensation, the parked vehicles' measured speed is 0.017 body-lengths/s (median;
  95th percentile 0.025), about 6x below the 0.10 threshold. The moving vehicle measures
  0.53 body-lengths/s, and its direction is 78.7° (median) against the true 79.5°.
* Without compensation, the camera pan alone makes the parked vehicles appear to move at
  0.54 body-lengths/s, *faster* than the real mover appears (0.31). No threshold can
  separate them, so camera-motion compensation is what makes the decision possible from a
  moving drone.
* The first ~1 s of each track is shown as "analysing…" and is not counted (39 rows).

![Camera-motion compensation on vs off](docs/ablation_cmc.jpg)

### 4.3 Real drone video

`samples/bradley_aerial.webm`: 27 s of U.S. Army drone footage, 3 scenes, Bradley fighting
vehicles manoeuvring on snow while the drone pans, orbits and follows them. All vehicles are
moving. A long-baseline check (frames 3–4 s apart registered with an ORB + RANSAC homography)
measured the ground speed of the slow, distant vehicles in scene 2 at only 0.11–0.21
body-lengths/s, which is why a second, longer (3 s) window is used for slow movers.

Result with the default settings (`python detect_movement.py --source samples/bradley_aerial.webm`,
820 frames, 4.0 frames/s on an Apple M4):

| ID | Label (zero-shot) | Seen | Frames decided | Frames MOVING | Verdict |
|---|---|---|---|---|---|
| 1 | military vehicle | 0.0–10.5 s | 302 | 100 % | MOVING |
| 2 | military vehicle | 0.0–10.5 s | 302 | 100 % | MOVING |
| 4 | armored vehicle | 10.6–18.8 s | 231 | 100 % | MOVING |
| 5 | military vehicle | 10.6–18.8 s | 231 | 100 % | MOVING |
| 6 | military vehicle | 10.7–13.1 s | 0 | – | no decision (box cut by the image border the whole time) |
| 7 | military vehicle | 17.1–18.8 s | 10 | 100 % | MOVING |
| 8 | military vehicle | 18.9–22.4 s | 92 | 100 % | MOVING |
| 9 | military vehicle | 22.5–27.3 s | 132 | 65 % | MOVING |
| 10 | military vehicle | 24.1–27.3 s | 84 | 100 % | MOVING |

**All 8 vehicles that received a decision are reported as MOVING (correct), and 96.7 % of all
decided frames (1338 / 1384) are MOVING.** (ID 3 was a 0.2 s track, shorter than the 0.5 s
minimum, so it is not in the summary.)

Design choices, compared by replaying the same detections through each variant
(`% of frames MOVING`, mean over the 7 vehicles with ≥ 20 decided frames; synthetic accuracy is for
stationary / moving vehicles):

| Movement-logic variant | Real video (all moving) | Synthetic test |
|---|---|---|
| global camera model only, 1 s window | 88 % | 100 % / 100 % |
| local ring next to the vehicle, 1 s window | 59 % (shadows move with the vehicle) | 100 % / 100 % |
| local ring 0.6–2.0x box, + 3 s window | 87 % | 100 % / 100 % |
| **local ring 0.4–1.5x box, + 3 s window (final)** | **95 %** | **100 % / 100 %** |

(The ring and window settings were chosen on this clip; the synthetic test is an independent
check, and neighbouring settings give 85–91 %, so the result is not fragile.)

### 4.4 Ground-level video with parked and moving vehicles

`samples/tank_demo_poland.webm`, 0:14–1:00: a U.S. Army tank demonstration filmed from the
ground (tripod camera, shots of ~5 s), with both parked and driving vehicles. The movement
settings were not changed for this clip; only the input size was lowered because the video
is 480p:

```bash
python detect_movement.py --source samples/tank_demo_poland.webm --start 14 --duration 46 --vid-stride 2 --imgsz 960
```

![Ground-level results: parked and moving vehicles](docs/ground_level.jpg)

26 targets were tracked for at least 0.5 s. The camera is static here, so each verdict could
be checked against how the box edges moved over the whole track (a parked vehicle's box must
stay put):

| Verdict | Targets | Check |
|---|---|---|
| MOVING | 14 | **13 correct**: both sides of the box moved the same way, by 0.1–2.1 body-lengths. **1 probably wrong**: a distant, low-confidence box (0.20–0.28) half-hidden by smoke, where only one side of the box moved |
| STATIONARY | 6 | **6 correct** (hull did not move). One of the six is not a vehicle: a guard hut detected as "armored vehicle" (a false detection) |
| no decision | 6 | vehicles entering or leaving the picture: the box touched the image border for (almost) the whole track, so by design no decision is made |

The failure case (bottom right in the figure): a parked vehicle turned its turret. The hull did
not move, but the top of its box did, so the box centre shifted and 44 % of its frames were
MOVING (its final verdict was still STATIONARY).

### 4.5 Second drone video: parked and moving vehicles

`samples/marines_aerial.mp4`: 34 s of U.S. Marine Corps drone footage (public domain), filmed
looking straight down while the drone flies fast and low over a row of parked tanks, two
parked amphibious assault vehicles (AAVs), and AAVs driving on sand. Default settings were
used; nothing was tuned on this clip.

![Second drone video: parked and moving vehicles](docs/marines_aerial.jpg)

Real footage has no labels, so the verdicts were checked with an independent measurement,
`tools/ground_truth_check.py`. Two frames 1.5 s apart are aligned with a homography fitted to
the ground (ORB features + RANSAC, vehicles masked out), and the displacement of the vehicle
that is left over is its own motion over the ground. The reference is MOVING above 0.15
body-lengths/s and STATIONARY below 0.05; anything in between is not scored.

```bash
python tools/ground_truth_check.py --video samples/marines_aerial.mp4 --tracks outputs/marines_aerial/marines_aerial_tracks.csv
```

| Vehicles | Reference speed (body-lengths/s) | Detector verdict |
|---|---|---|
| 3 AAVs driving | 0.30–0.50 | **3 MOVING** (100 % of frames), correct |
| 2 AAVs parked side by side | 0.02–0.04 | **2 STATIONARY**, correct |
| Row of parked tanks (5 with a verdict) | 0.04–0.08 | **3 STATIONARY** correct, **2 MOVING wrong** |
| 1 AAV that may be creeping | 0.15 (0.03–0.20 over the track) | STATIONARY (unclear) |

Two more boxes were drawn around a group of vehicles instead of one vehicle (both
STATIONARY), and 3 tracks got no verdict (at the image edge, or shorter than 1 s). Of the 46
individual measurements that could be scored, the detector agreed with the reference in 41
(89 %).

**8 of the 10 vehicles with a clear answer got the right verdict.** The two errors are worth
understanding. The tanks look parked (crew are standing next to them), yet both methods
measure them at 0.04–0.08 body-lengths/s. The drone crosses the row at about 12 px per frame
(1.5–7 px per frame in the first drone clip), and the tops of the 2–3 m tall tanks are closer
to the camera than the ground, so they slide against the ground (parallax). The slow-mover
rule (above 0.05 over 3 s) then turns this into a false MOVING.

Raising that threshold is only a partial fix. With `--slow-thresh 0.08`, one of the two
tanks becomes STATIONARY (9 of the 10 vehicles correct) but the other stays MOVING, and 41 of
the 46 measurements still agree. On the first drone clip it changes nothing (all 8 vehicles
still MOVING, in 96.7 % of frames). The default stays at 0.05, so this clip remains a test
the settings were not tuned on; all other results in this README use 0.05.

## 5. Limitations (honest)

* **Class names are approximate.** Zero-shot labels separate "tank" / "armoured vehicle" /
  "military vehicle" only roughly (the Bradleys in the demo are infantry fighting vehicles
  and are labelled "military vehicle" or "armored vehicle"; an Abrams tank with its gun raised
  was labelled "artillery"). Exact vehicle types need a model trained on labelled data.
* **False detections.** Vehicle-shaped objects can be detected (a guard hut in section 4.4).
  A higher `--conf` removes more of them but also loses small, distant vehicles.
* **Movement is measured at the box centre.** When a parked vehicle turns its turret, or
  smoke hides part of it, the box changes shape and its centre shifts, which can give short
  false MOVING periods (section 4.4). Tracking the bottom edge of the box or the hull mask
  would be more robust.
* **Parallax from a fast, low drone.** When the drone flies quickly past tall vehicles, their
  tops slide against the ground even when they are parked. In section 4.5 this gave 2 parked
  tanks a MOVING verdict. `--slow-thresh 0.08` removes one of the two; a motion model that
  accounts for parallax (plane plus parallax) would fix the cause.
* **Close-range follow shots.** When the drone flies along with a vehicle at close range, the
  vehicle's motion relative to the ground is small compared with its size in the image, so a
  slowly moving vehicle can be reported as STATIONARY for part of the time (one vehicle in
  the demo: 65 % of frames MOVING). `--move-thresh 0.06` makes the rule more sensitive.
* **Speeds are in pixels/s** unless the ground resolution is given with `--mpp`.
  Directions are relative to the image (N = up in the image), not compass directions.
* **Processing speed:** about 4 frames/s at 1280 input on an Apple M4 (offline processing),
  about 2x faster with `--imgsz 640` (not tested on an NVIDIA GPU).
* Targets of only a few pixels (high-altitude / satellite imagery) are beyond this detector.

## 6. Using a custom dataset / trained model

The pipeline accepts any Ultralytics YOLO detection or segmentation model:

```bash
python detect_movement.py --source video.mp4 --model runs/detect/train/weights/best.pt
```

All classes of a custom model are treated as targets. Typical reasons a small custom YOLO
training gives poor results, and the fixes:

| Problem | Fix |
|---|---|
| training from scratch (`yolo11n.yaml`) | start from pre-trained weights (`yolo11s.pt` / `yolo11m.pt`) |
| small aerial targets at `imgsz=640` | train and predict at `imgsz=1024`–`1280` |
| too few epochs / early stop | `epochs=100`, `patience=30` |
| wrong labels (class ids, coordinates not normalised to 0–1) | draw the boxes on a few images and check |
| few images, one environment | add other datasets, keep augmentations on |

## 7. Files

```
detect_movement.py              main program (detection, tracking, camera motion, movement)
tools/synthetic_motion_test.py  ground-truth test of the movement logic (section 4.2)
tools/ground_truth_check.py     independent check of the verdicts on real aerial footage (section 4.5)
colab_demo.ipynb                the same in Google Colab, nothing to install (section 1)
requirements.txt, setup.sh      installation
LICENSE                         AGPL-3.0
weights/                        YOLOE-26L model + MobileCLIP2 text encoder (downloaded on the
                                first run, not stored in the repository)
samples/                        public-domain test footage (see samples/CREDITS.md)
outputs/                        results: annotated videos, CSV logs, JSON summaries
  bradley_aerial/                 drone video (section 4.3)
  tank_demo_poland/               ground-level video (section 4.4)
  marines_aerial/                 second drone video, parked and moving vehicles (section 4.5)
  synthetic_test/                 ground-truth test, compensation on and off (section 4.2)
  photos/                         detections on the 5 still photos in samples/
docs/                           figures for this README
```

## 8. Credits and licences

* Code in this repository: AGPL-3.0 (`LICENSE`), the same licence as Ultralytics, which it
  builds on.
* Detector: [Ultralytics YOLOE](https://docs.ultralytics.com/models/yoloe/) (AGPL-3.0);
  tracker: BoT-SORT (Aharon et al., 2022); text encoder: MobileCLIP2 (Apple).
* Sample footage: U.S. Army, U.S. Marine Corps / DoD, public domain, via Wikimedia Commons; training exercises
  only (`samples/CREDITS.md`).
