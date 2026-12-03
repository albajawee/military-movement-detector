#!/usr/bin/env python3
"""
Synthetic movement test with known ground truth.

Builds a short video from ONE still aerial frame:
  * a virtual camera pans (~100 px/s) and zooms in 10 %  -> every vehicle that is
    already in the still is truly STATIONARY on the ground;
  * one extra vehicle is blended in (Poisson blending) and driven across the ground
    at a known speed and direction                      -> truly MOVING.
Then runs detect_movement.py twice (camera-motion compensation ON and OFF) and
scores every per-frame MOVING / STATIONARY decision against the ground truth.

usage:  python tools/synthetic_motion_test.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import detect_movement as dm  # noqa: E402


def read_frame(video, idx):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {idx} of {video}")
    return f


def build_video(a, out_dir):
    bg = read_frame(a.video, a.bg_frame)
    src = read_frame(a.video, a.sprite_frame)
    model, vocab, _ = dm.load_detector(dm.DEFAULT_MODEL, dm.build_vocab(dm.DEFAULT_TARGETS, ""))
    device = dm.pick_device("auto")

    def detect(img):
        r = model.predict(img, conf=0.25, imgsz=1280, device=device, agnostic_nms=True, verbose=False)[0]
        return [d["box"] for d in dm.parse_result(r, vocab)]

    static = detect(bg)
    cand = detect(src)
    if not cand:
        raise SystemExit("no vehicle found in the sprite frame")
    x1, y1, x2, y2 = max(cand, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])).astype(int)
    m = 10
    sprite = src[max(0, y1 - m):y2 + m, max(0, x1 - m):x2 + m]
    length = float(np.median([max(b[2] - b[0], b[3] - b[1]) for b in static])) if static else 110.0
    s = 1.1 * length / max(x2 - x1, y2 - y1)
    sprite = cv2.resize(sprite, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sh, sw = sprite.shape[:2]
    mask = np.zeros((sh, sw), np.uint8)
    mask[4:-4, 4:-4] = 255
    alpha = (cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32) / 255.0)[..., None]  # feathered edges

    H, W = bg.shape[:2]
    n = int(a.seconds * a.fps)
    out_w, out_h = 1280, 720
    p0, p1 = np.array([0.36 * W, 0.65 * H]), np.array([0.755 * W, 0.52 * H])  # moving vehicle path (ground)
    ground_speed = float(np.linalg.norm(p1 - p0) / a.seconds)
    heading = (math.degrees(math.atan2(p1[0] - p0[0], -(p1[1] - p0[1]))) + 360) % 360
    static_c = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in static]

    video = out_dir / "synthetic_pan_zoom.mp4"
    writer = dm.open_writer(video, a.fps, (out_w, out_h))
    gt = []
    for k in range(n):
        u = k / max(n - 1, 1)
        cw = (0.75 - 0.075 * u) * W                       # 10 % zoom-in over the clip
        ch = cw * out_h / out_w
        cx0 = 0.01 * W + u * 0.31 * W                       # pan right ...
        cy0 = 0.02 * H + u * 0.26 * H                       # ... and down
        world = bg.copy()
        pos = p0 + u * (p1 - p0)
        x0, y0 = int(round(pos[0] - sw / 2)), int(round(pos[1] - sh / 2))
        pos = np.array([x0 + sw / 2, y0 + sh / 2])          # exact pasted centre = ground truth
        roi = world[y0:y0 + sh, x0:x0 + sw].astype(np.float32)
        world[y0:y0 + sh, x0:x0 + sw] = (alpha * sprite + (1 - alpha) * roi).astype(np.uint8)
        crop = world[int(cy0):int(cy0 + ch), int(cx0):int(cx0 + cw)]
        frame = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        sc = out_w / (int(cx0 + cw) - int(cx0))
        to_frame = lambda X, Y: ((X - int(cx0)) * sc, (Y - int(cy0)) * sc)  # noqa: E731
        objs = [dict(kind="MOVING", xy=to_frame(*pos), len=length * 1.1 * sc)]
        objs += [dict(kind="STATIONARY", xy=to_frame(*c), len=length * sc) for c in static_c]
        gt.append(objs)
        writer.write(frame)
    writer.release()
    info = dict(frames=n, fps=a.fps, static_vehicles=len(static_c),
                moving_vehicle_ground_speed_px_s=round(ground_speed, 1),
                moving_vehicle_heading_deg=round(heading, 1),
                camera="pan right+down ~%.0f px/s, zoom-in 10 %%" % (math.hypot(0.31 * W, 0.26 * H) / a.seconds))
    return video, gt, info


def score(csv_path, gt):
    stats = {"MOVING": [0, 0], "STATIONARY": [0, 0]}   # [correct, decided]
    speeds = {"MOVING": [], "STATIONARY": []}           # measured body-lengths/s per ground-truth class
    pending = 0
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            k = int(row["frame"])
            if k >= len(gt):
                continue
            x, y = float(row["cx"]), float(row["cy"])
            best = min(gt[k], key=lambda o: math.hypot(o["xy"][0] - x, o["xy"][1] - y))
            if math.hypot(best["xy"][0] - x, best["xy"][1] - y) > 0.6 * best["len"]:
                continue                                    # not one of the ground-truth vehicles
            if row["state"] == "PENDING":
                pending += 1
                continue
            stats[best["kind"]][1] += 1
            stats[best["kind"]][0] += row["state"] == best["kind"]
            speeds[best["kind"]].append(float(row["speed_bodylen_s"]))
    out = {k: dict(correct=c, decided=d, accuracy_pct=round(100.0 * c / d, 1) if d else None,
                   speed_bodylen_s_p05_p50_p95=[round(float(np.percentile(speeds[k], q)), 3) for q in (5, 50, 95)]
                   if speeds[k] else None)
           for k, (c, d) in stats.items()}
    out["pending_rows"] = pending
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=str(ROOT / "samples" / "bradley_aerial.webm"))
    ap.add_argument("--bg-frame", type=int, default=240)
    ap.add_argument("--sprite-frame", type=int, default=120)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--fps", type=float, default=25.0)
    a = ap.parse_args()
    out_dir = ROOT / "outputs" / "synthetic_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    video, gt, info = build_video(a, out_dir)
    print(f"built {video.name}: {info}")
    report = dict(setup=info, results={})
    for name, extra in (("cmc_on", []), ("cmc_off", ["--no-cmc"])):
        dm.main(["--source", str(video), "--name", f"synthetic_{name}", "--out", str(out_dir)] + extra)
        res = score(out_dir / f"synthetic_{name}" / "synthetic_pan_zoom_tracks.csv", gt)
        report["results"][name] = res
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))

    print("\n================ SYNTHETIC MOVEMENT TEST ================")
    print(f"camera: {info['camera']}; moving vehicle {info['moving_vehicle_ground_speed_px_s']} px/s, "
          f"heading {info['moving_vehicle_heading_deg']} deg; {info['static_vehicles']} stationary vehicles")
    print("%-28s %18s %18s" % ("per-frame accuracy", "truly STATIONARY", "truly MOVING"))
    for name, res in report["results"].items():
        cell = lambda r: "-" if r["accuracy_pct"] is None else f"{r['accuracy_pct']:5.1f}% ({r['correct']}/{r['decided']})"  # noqa: E731
        label = "camera compensation ON" if name == "cmc_on" else "camera compensation OFF"
        print("%-28s %18s %18s" % (label, cell(res["STATIONARY"]), cell(res["MOVING"])))
    for name, res in report["results"].items():
        print(f"  measured speed (body-lengths/s, 5th/50th/95th pct) [{name}]: "
              f"stationary {res['STATIONARY']['speed_bodylen_s_p05_p50_p95']}  "
              f"moving {res['MOVING']['speed_bodylen_s_p05_p50_p95']}")
    print(f"report: {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
