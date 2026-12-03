#!/usr/bin/env python3
"""
Military Target Movement Detector
=================================
A ready-to-use pipeline (no training required) that detects military vehicles in
video, gives each one a persistent ID, and decides whether it is MOVING or
STATIONARY, even when the camera itself moves (drone, pan, zoom).

  1. DETECT  Open-vocabulary YOLOE (Ultralytics) prompted with text such as
             "tank", "armored personnel carrier", "military truck".
             A closed-set YOLO .pt that you trained yourself also works (--model).
  2. TRACK   BoT-SORT multi-object tracker -> persistent IDs across frames.
  3. CAMERA  Global camera motion between frames: Shi-Tomasi corners on the
             background (targets masked out) -> pyramidal Lucas-Kanade optical
             flow -> RANSAC similarity transform (pan / zoom / rotation).
  4. MOVE    Each target's trajectory is warped into the current frame, its
             velocity is a least-squares fit over a sliding time window, and it
             is MOVING when the speed (in body-lengths/s) passes a threshold,
             with hysteresis. Apparent-size change (approach/recede) is a 2nd cue.
  5. OUTPUT  Annotated video/image, per-frame CSV log, per-target JSON summary.

Examples
  python detect_movement.py --source samples/bradley_aerial.webm
  python detect_movement.py --source samples/                 # folder of images/videos
  python detect_movement.py --source clip.mp4 --show          # live preview window
  python detect_movement.py --source clip.mp4 --imgsz 640     # faster, large targets only
  python detect_movement.py --source clip.mp4 --start 30 --duration 20
  python detect_movement.py --source clip.mp4 --model runs/detect/train/weights/best.pt
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv", ".webm"}


def display_path(p):
    """Path relative to the project folder when inside it, so result files stay portable."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except (ValueError, OSError, TypeError):   # outside the project, or a camera index
        return str(p)

DEFAULT_MODEL = "yoloe-26l-seg.pt"   # best accuracy/speed of the ready-made models we compared
# "label=prompt1|prompt2, label2=..."  Several prompts per label give the
# open-vocabulary model more ways to recognise the same kind of vehicle.
DEFAULT_TARGETS = (
    "tank=tank|battle tank,"
    "armored vehicle=armored personnel carrier|infantry fighting vehicle|armored car,"
    "military truck=military truck,"
    "artillery=self-propelled howitzer|artillery gun,"
    "military vehicle=military vehicle"
)
# Optional look-alike classes that are detected but never reported (e.g. "car,bus,tractor"
# for footage with civilian traffic). Off by default: in aerial footage distant military
# vehicles look like tractors/cars, so vehicle look-alikes cost recall.
DEFAULT_DISTRACTORS = ""

COLOR_MOVING = (40, 40, 255)      # BGR red
COLOR_STATIC = (0, 200, 255)      # amber
COLOR_PENDING = (200, 200, 200)   # grey: not enough history yet
DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]  # N = up in the image
CSV_HEADER = ["frame", "time_s", "track_id", "label", "conf", "x1", "y1", "x2", "y2", "cx", "cy",
              "state", "speed_px_s", "speed_bodylen_s", "heading_deg", "direction", "speed_kmh",
              "radial_rate", "cam_dx_px", "cam_dy_px"]


# --------------------------------------------------------------------------- vocabulary / model
@dataclass
class Vocab:
    prompts: list = field(default_factory=list)   # model class index -> prompt text
    labels: list = field(default_factory=list)    # model class index -> reported label
    target: list = field(default_factory=list)    # model class index -> military target?

    @property
    def label_target(self):
        return {lab: t for lab, t in zip(self.labels, self.target)}


def parse_spec(spec):
    pairs = []
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        label, _, prompts = item.partition("=")
        plist = [p.strip() for p in (prompts or label).split("|") if p.strip()]
        pairs.append((label.strip(), plist))
    return pairs


def build_vocab(targets, distractors):
    v = Vocab()
    for spec, is_target in ((targets, True), (distractors, False)):
        for label, plist in parse_spec(spec):
            for p in plist:
                if p not in v.prompts:
                    v.prompts.append(p)
                    v.labels.append(label)
                    v.target.append(is_target)
    return v


@contextlib.contextmanager
def working_dir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_detector(weights, vocab):
    """Open-vocabulary weights get the text prompts; closed-set weights keep their own classes."""
    from ultralytics import YOLO

    WEIGHTS_DIR.mkdir(exist_ok=True)
    w = Path(weights).expanduser()
    if w.exists():
        w = w.resolve()
    elif len(w.parts) == 1:          # official model name -> downloaded once into ./weights
        w = WEIGHTS_DIR / w.name
    name = w.name.lower()
    with working_dir(WEIGHTS_DIR):   # text-encoder files are cached in ./weights too
        if "yoloe" in name:
            from ultralytics import YOLOE
            model = YOLOE(str(w))
            try:
                model.set_classes(vocab.prompts, model.get_text_pe(vocab.prompts))
            except TypeError:
                model.set_classes(vocab.prompts)
            return model, vocab, True
        if "world" in name:
            from ultralytics import YOLOWorld
            model = YOLOWorld(str(w))
            model.set_classes(vocab.prompts)
            return model, vocab, True
        model = YOLO(str(w))
    names = [model.names[i] for i in sorted(model.names)]
    return model, Vocab(names, names, [True] * len(names)), False


def pick_device(arg):
    if arg != "auto":
        return arg
    import torch
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def warmup(model, device, imgsz):
    dummy = np.zeros((imgsz, imgsz, 3), np.uint8)
    try:
        model.predict(dummy, device=device, imgsz=imgsz, verbose=False)
        return device
    except Exception as e:  # e.g. an op not supported on Apple MPS
        if device == "cpu":
            raise
        print(f"[warn] device '{device}' failed ({type(e).__name__}: {e}); using CPU")
        model.predict(dummy, device="cpu", imgsz=imgsz, verbose=False)
        return "cpu"


def make_tracker_cfg(a, out_dir):
    """BoT-SORT/ByteTrack config whose thresholds follow --conf (open-vocab scores run lower)."""
    from ultralytics.utils.checks import check_yaml
    try:
        from ultralytics.utils import YAML          # Ultralytics >= 8.3.1xx
        load, save = YAML.load, YAML.save
    except ImportError:                              # older Ultralytics
        from ultralytics.utils import yaml_load as load, yaml_save as save

    cfg = load(check_yaml(f"{a.tracker}.yaml"))
    cfg.update(track_high_thresh=a.conf, track_low_thresh=a.det_conf, new_track_thresh=a.conf,
               track_buffer=60, match_thresh=0.8)
    path = out_dir / f"{a.tracker}_tuned.yaml"
    save(path, cfg)
    return str(path)


def reset_tracker(model):
    for t in getattr(getattr(model, "predictor", None), "trackers", []) or []:
        t.reset()


def parse_result(res, vocab):
    b = res.boxes
    if b is None or len(b) == 0:
        return []
    xyxy = b.xyxy.cpu().numpy()
    conf = b.conf.cpu().numpy()
    cls = b.cls.cpu().numpy().astype(int)
    ids = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(b), -1)
    polys = res.masks.xy if res.masks is not None else [None] * len(b)
    out = []
    for i in range(len(b)):
        c = int(cls[i])
        out.append(dict(tid=int(ids[i]), box=xyxy[i], conf=float(conf[i]),
                        label=vocab.labels[c] if c < len(vocab.labels) else str(res.names.get(c, c)),
                        target=vocab.target[c] if c < len(vocab.target) else True,
                        poly=polys[i] if i < len(polys) else None))
    return out


# --------------------------------------------------------------------------- camera motion
class CameraMotion:
    """Background (ground) motion between consecutive frames.

    global : similarity transform (pan / zoom / rotation) fitted with RANSAC to background
             corners tracked by Lucas-Kanade optical flow (targets masked out).
    local  : median optical flow of the ground in a ring around ONE target. In oblique drone
             views the near ground moves much faster than the horizon (parallax), so each
             target is compared with its own surroundings.
    """

    def __init__(self, work_width=960, ring_inner=0.40, ring_outer=1.50):
        self.work_width = work_width
        self.ring_inner = ring_inner   # margin (x box size) excluded around every vehicle (shadow, spray)
        self.ring_outer = ring_outer   # extent (x box size) of the local ground ring
        self.s = 1.0
        self.g_prev = self.g_cur = None
        self.b_prev = self.b_cur = np.zeros((0, 4))
        self.ok = True

    def update(self, frame, boxes):
        h, w = frame.shape[:2]
        self.s = s = min(1.0, self.work_width / float(w))
        small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
        self.g_prev, self.g_cur = self.g_cur, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.b_prev, self.b_cur = self.b_cur, np.asarray(boxes, dtype=float).reshape(-1, 4)
        H = np.eye(3)
        self.ok = True
        if self.g_prev is None or self.g_prev.shape != self.g_cur.shape:
            return H
        self.ok = False
        mask = self._mask_out(np.full(self.g_prev.shape, 255, np.uint8), self.b_prev * s, 0.15)
        p0 = cv2.goodFeaturesToTrack(self.g_prev, maxCorners=600, qualityLevel=0.01,
                                     minDistance=8, mask=mask, blockSize=7)
        if p0 is not None and len(p0) >= 15:
            p0, p1 = self._flow(p0)
            if len(p0) >= 15:
                A, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5,
                                                     maxIters=2000, confidence=0.995)
                if A is not None and inl is not None and int(inl.sum()) >= 12:
                    S = np.diag([s, s, 1.0])
                    H = np.linalg.inv(S) @ np.vstack([A, [0.0, 0.0, 1.0]]) @ S
                    self.ok = True
        return H

    def local_shift(self, box):
        """Median ground displacement (full-res px, prev -> current frame) around a previous-frame box."""
        if self.g_prev is None or self.g_prev.shape != self.g_cur.shape:
            return None
        s = self.s
        x1, y1, x2, y2 = np.asarray(box, dtype=float) * s
        Hh, Ww = self.g_prev.shape
        pad = self.ring_outer * max(x2 - x1, y2 - y1) + 8
        X1, Y1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        X2, Y2 = min(Ww, int(x2 + pad)), min(Hh, int(y2 + pad))
        if X2 - X1 < 16 or Y2 - Y1 < 16:
            return None
        roi_mask = self._mask_out(np.full((Y2 - Y1, X2 - X1), 255, np.uint8),
                                  self.b_prev * s - np.array([X1, Y1, X1, Y1]), self.ring_inner)
        p0 = cv2.goodFeaturesToTrack(self.g_prev[Y1:Y2, X1:X2], maxCorners=150, qualityLevel=0.01,
                                     minDistance=4, mask=roi_mask, blockSize=5)
        if p0 is None or len(p0) < 8:
            return None
        p0, p1 = self._flow((p0 + np.array([X1, Y1], np.float32)).astype(np.float32))
        if len(p0) < 8:
            return None
        return np.median(p1 - p0, axis=0) / s

    def _flow(self, p0):
        """Lucas-Kanade prev -> cur with a forward-backward consistency check."""
        lk = dict(winSize=(21, 21), maxLevel=3)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.g_prev, self.g_cur, p0, None, **lk)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(self.g_cur, self.g_prev, p1, None, **lk)
        fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.5)
        return p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]

    @staticmethod
    def _mask_out(mask, boxes, pad):
        for x1, y1, x2, y2 in boxes:
            pw, ph = pad * (x2 - x1), pad * (y2 - y1)
            mask[max(0, int(y1 - ph)):max(0, int(y2 + ph) + 1), max(0, int(x1 - pw)):max(0, int(x2 + pw) + 1)] = 0
        return mask


# --------------------------------------------------------------------------- tracks / movement
@dataclass
class Track:
    tid: int
    first_t: float = 0.0
    shown_id: int = 0            # 1, 2, 3 ... in order of appearance (tracker IDs have gaps)
    hist: deque = field(default_factory=lambda: deque(maxlen=2000))   # (t, cx, cy, size), current-frame coords
    ghist: deque = field(default_factory=lambda: deque(maxlen=2000))  # (t, gx, gy, size), ground-relative path
    gx: float = 0.0
    gy: float = 0.0
    last_box: tuple = (0.0, 0.0, 0.0, 0.0)
    last_c: tuple = (0.0, 0.0)
    votes: dict = field(default_factory=lambda: defaultdict(float))
    last_t: float = 0.0
    last_frame: int = 0
    frames: int = 0
    conf_sum: float = 0.0
    last_conf: float = 0.0
    length: float = 0.0          # smoothed body length (px)
    border: bool = False
    state: str = "PENDING"       # PENDING / MOVING / STATIONARY
    vx: float = 0.0
    vy: float = 0.0
    speed: float = 0.0           # px/s relative to the ground (camera motion removed)
    rel_speed: float = 0.0       # body-lengths/s
    radial: float = 0.0          # d log(size)/dt: + approaching, - receding
    heading: float = 0.0         # degrees, 0 = up in image, clockwise
    max_speed: float = 0.0
    path_px: float = 0.0
    moving_time: float = 0.0
    known_time: float = 0.0
    state_t: float = -1.0

    @property
    def label(self):
        return max(self.votes, key=self.votes.get) if self.votes else "?"

    @property
    def direction(self):
        return DIRECTIONS[int(((self.heading + 22.5) % 360) // 45)]

    def observe(self, t, box, label, conf, frame_i, border, keep_s, step, valid=True):
        """step  = ground-relative displacement since the previous observation (None for a new track).
        valid = False when the box is cut off by the image border: its centre is unreliable, so the
                ground path restarts and the last MOVING/STATIONARY decision is kept meanwhile."""
        x1, y1, x2, y2 = box
        cx, cy, size = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
        self.hist.append((t, cx, cy, size))
        if valid:
            if step is not None:
                self.gx += step[0]
                self.gy += step[1]
            self.ghist.append((t, self.gx, self.gy, size))
        else:
            self.ghist.clear()
        for h in (self.hist, self.ghist):
            while h and h[0][0] < t - keep_s:
                h.popleft()
        self.last_box, self.last_c = box, (cx, cy)
        self.length = size if self.frames == 0 else 0.8 * self.length + 0.2 * size
        self.votes[label] += conf
        self.conf_sum += conf
        self.last_conf = conf
        self.frames += 1
        self.last_t = t
        self.last_frame = frame_i
        self.border = border

    def _fit(self, t, window, min_span):
        """Least-squares velocity (px/s) of the ground-relative path over the last `window` s."""
        pts = [p for p in self.ghist if p[0] >= t - window]
        if len(pts) < 5 or pts[-1][0] - pts[0][0] < min_span:
            return None
        arr = np.asarray(pts, dtype=np.float64)
        tt = arr[:, 0] - arr[:, 0].mean()
        den = float((tt * tt).sum())
        if den <= 1e-9:
            return None
        return (float((tt * (arr[:, 1] - arr[:, 1].mean())).sum() / den),
                float((tt * (arr[:, 2] - arr[:, 2].mean())).sum() / den))

    def update_motion(self, t, a):
        v = self._fit(t, a.window, 0.5 * a.window)
        if v is not None:
            self.vx, self.vy = v
            # slope of log(size) = approach (+) / recede (-) rate; sizes are zoom-compensated in hist
            hs = np.asarray([p for p in self.hist if p[0] >= t - a.window], dtype=np.float64)
            ht = hs[:, 0] - hs[:, 0].mean()
            ls = np.log(np.maximum(hs[:, 3], 1.0))
            hd = float((ht * ht).sum())
            self.radial = float((ht * (ls - ls.mean())).sum() / hd) if hd > 1e-9 else 0.0
            self.speed = math.hypot(self.vx, self.vy)
            L = max(self.length, 1.0)
            k = 0.6 if self.state == "MOVING" else 1.0   # hysteresis: easier to stay MOVING than to start
            moving = self.speed > max(a.move_thresh * L, a.min_speed) * k
            if not self.border and abs(self.radial) > a.scale_thresh * k:
                moving = True
            if not moving and a.long_window > a.window:
                # slow but steady movers: integrate longer (noise of the fit drops ~ T^-1.5)
                vl = self._fit(t, a.long_window, 0.8 * a.long_window)
                if vl is not None and math.hypot(*vl) > max(a.slow_thresh * L, a.min_speed) * k:
                    moving = True
                    self.vx, self.vy = vl
                    self.speed = math.hypot(*vl)
            self.rel_speed = self.speed / L
            self.heading = (math.degrees(math.atan2(self.vx, -self.vy)) + 360.0) % 360.0
            self.max_speed = max(self.max_speed, self.speed)
            self.state = "MOVING" if moving else "STATIONARY"
        if self.state != "PENDING":
            if self.state_t >= 0:
                dt = t - self.state_t
                self.known_time += dt
                if self.state == "MOVING":
                    self.moving_time += dt
                    self.path_px += self.speed * dt
            self.state_t = t

    def summary(self, a):
        s = dict(id=self.shown_id or self.tid, label=self.label,
                 first_seen_s=round(self.first_t, 2), last_seen_s=round(self.last_t, 2),
                 duration_s=round(self.last_t - self.first_t, 2), frames=self.frames,
                 mean_conf=round(self.conf_sum / max(self.frames, 1), 3),
                 moving_pct=round(100.0 * self.moving_time / self.known_time, 1) if self.known_time > 0 else None,
                 max_speed_px_s=round(self.max_speed, 1), path_px=round(self.path_px, 1),
                 last_state=self.state, last_direction=self.direction if self.state == "MOVING" else None)
        mp = s["moving_pct"]
        s["verdict"] = "unknown" if mp is None else ("MOVING" if mp >= 50 else "STATIONARY")
        if a.mpp > 0:
            s["max_speed_kmh"] = round(self.max_speed * a.mpp * 3.6, 1)
            s["path_m"] = round(self.path_px * a.mpp, 1)
        return s


def update_tracks(tracks, dets, cmc, a, t_now, frame_i, prev_frame, frame_shape, keep_s):
    """Feed one frame of tracked boxes to the Track objects: ground-relative step + MOVING decision.
    Sets d["track"] on every tracked detection."""
    Hh, Ww = frame_shape[:2]
    bm = 0.01 * max(Ww, Hh)
    for d in dets:
        if d["tid"] < 0:
            continue
        tr = tracks.get(d["tid"])
        step = None
        x1, y1, x2, y2 = (float(v) for v in d["box"])
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        border = x1 < bm or y1 < bm or x2 > Ww - bm or y2 > Hh - bm
        valid = not border
        if tr is None:
            tr = tracks[d["tid"]] = Track(d["tid"], first_t=t_now)
        elif border or tr.border:
            valid = False                        # box cut off now or in the previous frame
        else:
            # displacement relative to the ground: local ring flow if the track was seen in the
            # previous frame, otherwise the previous centre warped by the global camera model
            shift = cmc.local_shift(tr.last_box) if (a.cmc and a.local_cmc and tr.last_frame == prev_frame) else None
            if shift is not None:
                step = (cx - tr.last_c[0] - shift[0], cy - tr.last_c[1] - shift[1])
            else:
                step = (cx - tr.hist[-1][1], cy - tr.hist[-1][2])
        tr.observe(t_now, (x1, y1, x2, y2), d["label"], d["conf"], frame_i, border, keep_s, step, valid)
        tr.update_motion(t_now, a)
        d["track"] = tr


def warp_tracks(tracks, H):
    """Move every stored trajectory point into the current frame's coordinates."""
    if np.allclose(H, np.eye(3), atol=1e-9):
        return
    zoom = math.sqrt(abs(np.linalg.det(H[:2, :2])))
    for tr in tracks.values():
        if not tr.hist:
            continue
        arr = np.asarray(tr.hist, dtype=np.float64)
        xy1 = np.c_[arr[:, 1:3], np.ones(len(arr))] @ H.T
        arr[:, 1:3] = xy1[:, :2] / xy1[:, 2:3]
        arr[:, 3] *= zoom
        tr.hist = deque(map(tuple, arr), maxlen=tr.hist.maxlen)


# --------------------------------------------------------------------------- drawing
def ui_scale(img):
    return max(img.shape[0], img.shape[1]) / 1280.0


def draw_tag(img, lines, x, y, color, ui):
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs, th = max(0.42, 0.55 * ui), max(1, int(round(1.4 * ui)))
    sizes = [cv2.getTextSize(t, font, fs, th)[0] for t in lines]
    lh = max(s[1] for s in sizes) + int(10 * fs) + 2
    w, h = max(s[0] for s in sizes) + 8, lh * len(lines) + 4
    x0 = int(min(max(0, x), max(0, img.shape[1] - w)))
    y0 = int(y - h) if y - h >= 0 else int(y)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), color, -1)
    txt = (255, 255, 255) if sum(color) < 400 else (0, 0, 0)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x0 + 4, y0 + (i + 1) * lh - int(4 * fs)), font, fs, txt, th, cv2.LINE_AA)


def draw_hud(img, lines, ui):
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs, th = max(0.5, 0.6 * ui), max(1, int(round(1.5 * ui)))
    sizes = [cv2.getTextSize(t, font, fs, th)[0] for t in lines]
    lh = int(max(s[1] for s in sizes) * 1.9)
    w = min(img.shape[1], max(s[0] for s in sizes) + 20)
    h = min(img.shape[0], lh * len(lines) + int(lh * 0.5))
    roi = img[0:h, 0:w]
    cv2.addWeighted(np.zeros_like(roi), 0.55, roi, 0.45, 0, dst=roi)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (10, (i + 1) * lh), font, fs, (255, 255, 255), th, cv2.LINE_AA)


def speed_text(tr, a):
    return f"{tr.speed * a.mpp * 3.6:.0f} km/h" if a.mpp > 0 else f"{tr.speed:.0f} px/s"


def draw_frame(frame, shown, a, hud):
    ui = ui_scale(frame)
    th = max(2, int(round(2.5 * ui)))
    vis = frame.copy()
    if a.masks and any(d["poly"] is not None and len(d["poly"]) >= 3 for d, _ in shown):
        overlay = vis.copy()
        for d, tr in shown:
            if d["poly"] is not None and len(d["poly"]) >= 3:
                cv2.fillPoly(overlay, [d["poly"].astype(np.int32)], state_color(tr))
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for d, tr in shown:
        color = state_color(tr)
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, th)
        if tr is None:
            draw_tag(vis, [f"{d['label']} {d['conf']:.2f}"], x1, y1, color, ui)
            continue
        pts = [(int(p[1]), int(p[2])) for p in tr.hist if p[0] >= tr.last_t - a.trail]
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts, np.int32)], False, color, max(1, th - 1), cv2.LINE_AA)
        if tr.state == "MOVING" and tr.speed > 0:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            L = min(max(tr.speed, 0.6 * tr.length), 2.0 * tr.length)
            ex, ey = cx + tr.vx / tr.speed * L, cy + tr.vy / tr.speed * L
            cv2.arrowedLine(vis, (int(cx), int(cy)), (int(ex), int(ey)), color, th + 1, cv2.LINE_AA, tipLength=0.25)
            second = f"MOVING {tr.direction} {speed_text(tr, a)}"
        elif tr.state == "STATIONARY":
            second = "STATIONARY"
        else:
            second = "analysing..."
        draw_tag(vis, [f"#{tr.shown_id} {tr.label} {d['conf']:.2f}", second], x1, y1, color, ui)
    if hud:
        draw_hud(vis, hud, ui)
    return vis


def state_color(tr):
    if tr is None:
        return COLOR_MOVING
    return {"MOVING": COLOR_MOVING, "STATIONARY": COLOR_STATIC}.get(tr.state, COLOR_PENDING)


def open_writer(path, fps, size):
    for fourcc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if w.isOpened():
            return w
        w.release()
    raise RuntimeError(f"cannot open a video writer for {path}")


# --------------------------------------------------------------------------- runners
def process_images(model, vocab, paths, a, device, out_dir):
    rows, n_targets = [], 0
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[skip] unreadable image {p}")
            continue
        res = model.predict(img, conf=a.conf, iou=a.iou, imgsz=a.imgsz, device=device,
                            agnostic_nms=True, verbose=False)[0]
        dets = [d for d in parse_result(res, vocab) if d["target"]]
        n_targets += len(dets)
        vis = draw_frame(img, [(d, None) for d in dets], a, hud=None)
        cv2.imwrite(str(out_dir / f"{p.stem}_detected.jpg"), vis)
        for d in dets:
            x1, y1, x2, y2 = (round(float(v), 1) for v in d["box"])
            rows.append([p.name, d["label"], round(d["conf"], 3), x1, y1, x2, y2])
        print(f"  {p.name}: " + (", ".join(f"{d['label']} {d['conf']:.2f}" for d in dets) or "no targets"))
    with open(out_dir / "image_detections.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "label", "conf", "x1", "y1", "x2", "y2"])
        w.writerows(rows)
    return n_targets


def process_video(model, vocab, src, a, device, out_dir, tracker_cfg, model_name):
    is_cam = isinstance(src, int)
    live = is_cam or str(src).startswith(("rtsp://", "http://", "https://"))
    cap = cv2.VideoCapture(src if is_cam else str(src))
    if not cap.isOpened():
        print(f"[error] cannot open video source {src}")
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not 1.0 <= fps <= 240.0:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stem = f"webcam{src}" if is_cam else Path(str(src)).stem
    out_video = out_dir / f"{stem}_annotated.mp4"
    out_csv = out_dir / f"{stem}_tracks.csv"
    out_json = out_dir / f"{stem}_summary.json"

    reset_tracker(model)
    cmc = CameraMotion(ring_inner=a.ring_inner, ring_outer=a.ring_outer)
    tracks, finished = {}, []
    is_target = vocab.label_target
    keep_s = max(a.window, a.long_window, a.trail) + 0.5
    writer = None
    n_shown = 0
    prev_frame = None
    frame_i, n_proc, t0 = -1, 0, time.time()
    if a.start > 0 and not live:
        frame_i = int(round(a.start * fps)) - 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_i + 1)
    t_end = a.start + a.duration if a.duration > 0 else float("inf")
    f_csv = open(out_csv, "w", newline="")
    log = csv.writer(f_csv)
    log.writerow(CSV_HEADER)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            if frame_i % a.vid_stride:
                continue
            if a.max_frames and n_proc >= a.max_frames:
                break
            t_now = (time.time() - t0) if live else frame_i / fps
            if t_now > t_end:
                break
            n_proc += 1
            Hh, Ww = frame.shape[:2]

            res = model.track(frame, persist=True, tracker=tracker_cfg, conf=a.det_conf, iou=a.iou,
                              imgsz=a.imgsz, device=device, agnostic_nms=True, verbose=False)[0]
            dets = parse_result(res, vocab)
            Hm = cmc.update(frame, [d["box"] for d in dets]) if a.cmc else np.eye(3)
            warp_tracks(tracks, Hm)
            c2 = Hm @ np.array([Ww / 2.0, Hh / 2.0, 1.0])
            cam_dx, cam_dy = c2[0] / c2[2] - Ww / 2.0, c2[1] / c2[2] - Hh / 2.0

            update_tracks(tracks, dets, cmc, a, t_now, frame_i, prev_frame, frame.shape, keep_s)
            shown = []
            for d in dets:
                tr = d.get("track")
                if tr is None or not is_target.get(tr.label, True):
                    continue                     # untracked, or majority vote says civilian look-alike
                if not tr.shown_id:
                    n_shown += 1
                    tr.shown_id = n_shown
                shown.append((d, tr))
                x1, y1, x2, y2 = (float(v) for v in d["box"])
                kmh = f"{tr.speed * a.mpp * 3.6:.1f}" if a.mpp > 0 and tr.state != "PENDING" else ""
                log.writerow([frame_i, f"{t_now:.3f}", tr.shown_id, tr.label, f"{d['conf']:.3f}",
                              f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                              f"{(x1 + x2) / 2:.1f}", f"{(y1 + y2) / 2:.1f}", tr.state,
                              f"{tr.speed:.2f}", f"{tr.rel_speed:.3f}", f"{tr.heading:.1f}",
                              tr.direction if tr.state == "MOVING" else "", kmh,
                              f"{tr.radial:.3f}", f"{cam_dx:.2f}", f"{cam_dy:.2f}"])

            for tid in [k for k, tr in tracks.items() if t_now - tr.last_t > 3.0]:
                finished.append(tracks.pop(tid))
            prev_frame = frame_i

            n_mov = sum(tr.state == "MOVING" for _, tr in shown)
            n_sta = sum(tr.state == "STATIONARY" for _, tr in shown)
            proc_fps = n_proc / max(time.time() - t0, 1e-6)
            hud = [f"Targets {len(shown)} | MOVING {n_mov} | STATIONARY {n_sta}",
                   ("Camera motion %.1f px/frame %s" % (math.hypot(cam_dx, cam_dy),
                    "(compensated)" if cmc.ok else "(LOST - unreliable)")) if a.cmc else "Camera compensation OFF",
                   f"t={t_now:5.1f}s  frame {frame_i}{'/' + str(total) if total else ''}  {proc_fps:.1f} FPS  [{model_name}]"]
            vis = draw_frame(frame, shown, a, hud)

            if writer is None:
                writer = open_writer(out_video, fps / a.vid_stride, (Ww, Hh))
            writer.write(vis)
            if a.show:
                cv2.imshow("Military Target Movement Detector (q to quit)", vis)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
            if n_proc % 50 == 0:
                print(f"  frame {frame_i}{'/' + str(total) if total else ''} | {proc_fps:.1f} FPS | "
                      f"targets {len(shown)} (moving {n_mov})")
    except KeyboardInterrupt:
        print("  interrupted - saving what was processed")
    finally:
        cap.release()
        f_csv.close()
        if writer is not None:
            writer.release()
        if a.show:
            cv2.destroyAllWindows()

    finished.extend(tracks.values())
    targets = [tr for tr in finished
               if is_target.get(tr.label, True) and tr.last_t - tr.first_t >= a.min_track]
    targets.sort(key=lambda tr: tr.first_t)
    summary = dict(source=display_path(src), fps=round(fps, 2), frames_processed=n_proc,
                   processing_fps=round(n_proc / max(time.time() - t0, 1e-6), 2),
                   model=model_name, target_prompts=vocab.prompts,
                   n_targets=len(targets),
                   n_moving=sum(tr.moving_time > 0 and tr.summary(a)["verdict"] == "MOVING" for tr in targets),
                   targets=[tr.summary(a) for tr in targets])
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n  {stem}: {len(targets)} target track(s), {summary['n_moving']} mostly moving")
    for s in summary["targets"]:
        mp = "-" if s["moving_pct"] is None else f"{s['moving_pct']:.0f}%"
        print(f"    #{s['id']:<4} {s['label']:<16} {s['duration_s']:6.1f}s  moving {mp:>4}  "
              f"max {s['max_speed_px_s']:.0f} px/s  -> {s['verdict']}")
    print(f"  saved {out_video.name}, {out_csv.name}, {out_json.name}")
    return summary


# --------------------------------------------------------------------------- main
def collect_sources(src):
    if src.isdigit():
        return [], [int(src)]
    if src.startswith(("rtsp://", "http://", "https://")):
        return [], [src]
    p = Path(src).expanduser()
    if p.is_dir():
        files = sorted(x for x in p.iterdir() if x.is_file() and not x.name.startswith("."))
        return ([x for x in files if x.suffix.lower() in IMAGE_EXTS],
                [x for x in files if x.suffix.lower() in VIDEO_EXTS])
    if p.is_file():
        return ([p], []) if p.suffix.lower() in IMAGE_EXTS else ([], [p])
    raise SystemExit(f"source not found: {src}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Detect military vehicles, track them and flag which ones are MOVING "
                    "(camera-motion compensated). No training needed.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--source", required=True, help="video, image, folder, webcam index (0) or stream URL")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="open-vocabulary YOLOE / YOLO-World weights (auto-downloaded to ./weights) "
                         "or your own trained YOLO .pt")
    ap.add_argument("--classes", default=DEFAULT_TARGETS,
                    help='targets, "label=prompt1|prompt2, label2" (open-vocabulary models only)')
    ap.add_argument("--distractors", default=DEFAULT_DISTRACTORS,
                    help="look-alike classes that are detected but never reported ('' to disable)")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence needed to report / start a track")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="inference size; 1280 finds small aerial targets, 640 is ~2x faster")
    ap.add_argument("--device", default="auto", help="auto | mps | cpu | 0 (CUDA)")
    ap.add_argument("--tracker", default="botsort", choices=["botsort", "bytetrack"])
    ap.add_argument("--window", type=float, default=1.0, help="seconds of trajectory used for the velocity fit")
    ap.add_argument("--move-thresh", type=float, default=0.10, help="MOVING above this many body-lengths per second")
    ap.add_argument("--long-window", type=float, default=3.0,
                    help="second, longer velocity window for slow movers (0 = off)")
    ap.add_argument("--slow-thresh", type=float, default=0.05,
                    help="MOVING if the long-window speed exceeds this many body-lengths/s")
    ap.add_argument("--ring-inner", type=float, default=0.40,
                    help="local ground ring: margin around each vehicle that is ignored, e.g. its shadow (x box size)")
    ap.add_argument("--ring-outer", type=float, default=1.50, help="local ground ring: extent (x box size)")
    ap.add_argument("--no-local-cmc", dest="local_cmc", action="store_false",
                    help="use only the global camera model (no per-target ground ring)")
    ap.add_argument("--min-speed", type=float, default=3.0, help="never MOVING below this speed (px/s)")
    ap.add_argument("--scale-thresh", type=float, default=0.15,
                    help="MOVING (approach/recede) when apparent size changes faster than this (log units/s)")
    ap.add_argument("--no-cmc", dest="cmc", action="store_false", help="turn off camera-motion compensation")
    ap.add_argument("--mpp", type=float, default=0.0, help="metres per pixel (known for aerial footage) -> km/h")
    ap.add_argument("--trail", type=float, default=3.0, help="seconds of trajectory to draw")
    ap.add_argument("--min-track", type=float, default=0.5, help="ignore tracks shorter than this (s) in the summary")
    ap.add_argument("--start", type=float, default=0.0, help="start this many seconds into the video")
    ap.add_argument("--duration", type=float, default=0.0, help="process only this many seconds (0 = to the end)")
    ap.add_argument("--vid-stride", type=int, default=1, help="process every N-th frame")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N processed frames (0 = all)")
    ap.add_argument("--no-masks", dest="masks", action="store_false", help="do not draw segmentation masks")
    ap.add_argument("--show", action="store_true", help="live preview window (press q to quit)")
    ap.add_argument("--out", default=str(ROOT / "outputs"), help="output folder")
    ap.add_argument("--name", default="", help="sub-folder for this run (default: source name)")
    a = ap.parse_args(argv)
    a.det_conf = max(0.01, 0.5 * a.conf)   # low-score boxes still help keep existing tracks alive
    a.vid_stride = max(1, a.vid_stride)
    return a


def main(argv=None):
    a = parse_args(argv)
    images, videos = collect_sources(a.source)
    if not images and not videos:
        raise SystemExit(f"no images or videos found in {a.source}")
    name = a.name or (f"webcam{a.source}" if a.source.isdigit() else Path(a.source.rstrip("/")).stem)
    out_dir = Path(a.out).expanduser().resolve() / name
    out_dir.mkdir(parents=True, exist_ok=True)

    model, vocab, open_vocab = load_detector(a.model, build_vocab(a.classes, a.distractors))
    device = warmup(model, pick_device(a.device), a.imgsz)
    model_name = Path(a.model).name
    print(f"Model   : {model_name} ({'open-vocabulary, text prompts' if open_vocab else 'closed-set'}) on {device}")
    print(f"Targets : {sorted({l for l, t in zip(vocab.labels, vocab.target) if t})}")
    if open_vocab and not all(vocab.target):
        print(f"Ignored : {sorted({l for l, t in zip(vocab.labels, vocab.target) if not t})}")
    print(f"Output  : {out_dir}\n")

    if images:
        print(f"{len(images)} image(s)")
        n = process_images(model, vocab, images, a, device, out_dir)
        print(f"  {n} target(s) found; annotated images + image_detections.csv saved\n")
    if videos:
        tracker_cfg = make_tracker_cfg(a, out_dir)
        for v in videos:
            print(f"video: {v}")
            process_video(model, vocab, v, a, device, out_dir, tracker_cfg, model_name)
    print(f"\nDone. Results in {out_dir}")


if __name__ == "__main__":
    main()
