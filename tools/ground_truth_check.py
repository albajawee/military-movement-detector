"""Independent check of the MOVING / STATIONARY verdicts on real footage.

For each tracked vehicle, two frames DT seconds apart are aligned with a homography fitted
to the background (ORB features + RANSAC, every detected vehicle masked out). The vehicle's
box centre in the first frame is mapped into the second frame; whatever distance is left is
the vehicle's own motion over the ground. This is a different method from the detector's
(long baseline, feature matching, whole-frame homography instead of short-baseline optical
flow), so it serves as a reference. Best suited to near-nadir aerial views, where the ground
is close to a plane.

    python tools/ground_truth_check.py --video samples/marines_aerial.mp4 \
        --tracks outputs/marines_aerial/marines_aerial_tracks.csv

Reference per measurement: MOVING above --moving (0.15 body-lengths/s), STATIONARY below
--still (0.05); anything in between is ambiguous and not scored.
"""
import argparse
import csv
import json
import statistics as st
from collections import defaultdict

import cv2
import numpy as np

STATES = ("MOVING", "STATIONARY")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True, help="<name>_tracks.csv written by detect_movement.py")
    ap.add_argument("--dt", type=float, default=1.5, help="time between the two frames (s)")
    ap.add_argument("--every", type=float, default=0.5, help="one measurement every N seconds per track")
    ap.add_argument("--moving", type=float, default=0.15, help="reference MOVING above this (body-lengths/s)")
    ap.add_argument("--still", type=float, default=0.05, help="reference STATIONARY below this (body-lengths/s)")
    ap.add_argument("--scale", type=float, default=0.5, help="image scale used for feature matching")
    ap.add_argument("--json", help="optional path for the results as JSON")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    rows = list(csv.DictReader(open(a.tracks)))
    by_frame, by_track = defaultdict(list), defaultdict(dict)
    for r in rows:
        f = int(r["frame"])
        box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        by_frame[f].append(box)
        by_track[r["track_id"]][f] = (box, r["state"], r["label"])

    mx, my = 0.01 * W, 0.01 * H

    def on_border(b):
        return b[0] <= mx or b[1] <= my or b[2] >= W - mx or b[3] >= H - my

    step, gap = max(1, round(a.every * fps)), round(a.dt * fps)
    pairs = []                                   # (track, frame_a, frame_b)
    for tid, obs in by_track.items():
        frames = sorted(obs)
        last = -10 ** 9
        for fa in frames:
            if fa - last < step:
                continue
            fb = min((f for f in frames if abs(f - (fa + gap)) <= 2), key=lambda f: abs(f - fa - gap), default=None)
            if fb is None or on_border(obs[fa][0]) or on_border(obs[fb][0]):
                continue
            pairs.append((tid, fa, fb))
            last = fa
    need = sorted({f for _, fa, fb in pairs for f in (fa, fb)})

    frames, i, k = {}, -1, 0                     # read once, keep only the frames we need
    while k < len(need):
        ok, img = cap.read()
        if not ok:
            break
        i += 1
        if i == need[k]:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            frames[i] = cv2.resize(g, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
            k += 1

    orb = cv2.ORB_create(3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    feats = {}

    def features(f):
        if f not in feats:
            g = frames[f]
            mask = np.full(g.shape, 255, np.uint8)
            for x1, y1, x2, y2 in by_frame[f]:      # mask every detected vehicle (+15 % margin)
                pw, ph = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
                cv2.rectangle(mask, (int((x1 - pw) * a.scale), int((y1 - ph) * a.scale)),
                              (int((x2 + pw) * a.scale), int((y2 + ph) * a.scale)), 0, -1)
            feats[f] = orb.detectAndCompute(g, mask)
        return feats[f]

    meas = defaultdict(list)                     # track -> [(t_b, speed_bl_s, state_b, inliers)]
    for tid, fa, fb in pairs:
        if fa not in frames or fb not in frames:
            continue
        (ka, da), (kb, db) = features(fa), features(fb)
        if da is None or db is None or len(ka) < 50 or len(kb) < 50:
            continue
        good = [m[0] for m in bf.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 40:
            continue
        pa = np.float32([ka[m.queryIdx].pt for m in good])
        pb = np.float32([kb[m.trainIdx].pt for m in good])
        Hm, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)
        if Hm is None or inl.sum() < 30:
            continue
        (ba, _, _), (bb, state_b, _) = by_track[tid][fa], by_track[tid][fb]
        ca = np.float32([[[(ba[0] + ba[2]) / 2 * a.scale, (ba[1] + ba[3]) / 2 * a.scale]]])
        pred = cv2.perspectiveTransform(ca, Hm)[0, 0] / a.scale
        cb = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2])
        size = st.median(max(b[2] - b[0], b[3] - b[1]) for b, _, _ in by_track[tid].values())
        speed = float(np.linalg.norm(cb - pred)) / ((fb - fa) / fps) / size
        meas[tid].append((fb / fps, speed, state_b, int(inl.sum())))

    out, agree, scored, ambiguous = [], 0, 0, 0
    print(f"{'ID':>4} {'label':18s} {'n':>3} {'ref speed (BL/s)':>17}  reference   detector says MOVING")
    for tid in sorted(meas, key=int):
        m = meas[tid]
        sp = [s for _, s, _, _ in m]
        ref = [("MOVING" if s > a.moving else "STATIONARY" if s < a.still else "ambiguous") for s in sp]
        ok = [r == s for r, (_, _, s, _) in zip(ref, m) if r != "ambiguous" and s in STATES]
        agree += sum(ok); scored += len(ok); ambiguous += sum(r == "ambiguous" for r in ref)
        label = next(iter(by_track[tid].values()))[2]
        det_mv = [s == "MOVING" for _, _, s, _ in m if s in STATES]
        majority = max(set(ref), key=ref.count)
        row = dict(track_id=int(tid), label=label, n=len(m), ref_speed_median=round(st.median(sp), 3),
                   ref_speed_min=round(min(sp), 3), ref_speed_max=round(max(sp), 3), reference=majority,
                   detector_moving_pct=round(100 * sum(det_mv) / len(det_mv), 1) if det_mv else None,
                   agreement=f"{sum(ok)}/{len(ok)}")
        out.append(row)
        print(f"{tid:>4} {label[:18]:18s} {len(m):3d} {row['ref_speed_median']:6.3f} [{row['ref_speed_min']:.2f}-{row['ref_speed_max']:.2f}]"
              f"  {majority:10s}  {row['detector_moving_pct']}%  agree {row['agreement']}")
    print(f"\nscored measurements: {scored}, agreement {agree}/{scored}"
          f" = {100 * agree / max(scored, 1):.1f} %; ambiguous (not scored): {ambiguous}")
    if a.json:
        json.dump(dict(tracks=out, scored=scored, agree=agree, ambiguous=ambiguous, dt=a.dt,
                       moving_above=a.moving, still_below=a.still), open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
