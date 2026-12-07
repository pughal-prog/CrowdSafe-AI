"""Create a synthetic demo video: a calm left entrance and a right gate where the crowd builds up,
surges and then disperses. Lets you demo the full system without real footage.

    python scripts/make_demo_video.py --seconds 90
"""
import argparse

import _common  # noqa: F401
import cv2
import numpy as np

from crowdsafe.config import resolve
from crowdsafe.data.synthetic import _background, render, repel


def target_counts(t, total):
    """People wanted in the left and right halves at time t (seconds)."""
    f = t / total
    left = 70 + 25 * np.sin(2 * np.pi * f * 2)
    if f < 0.15:
        right = 40
    elif f < 0.65:  # build-up towards the gate
        right = 40 + (f - 0.15) / 0.5 * 380
    elif f < 0.8:  # packed + surge
        right = 420 + 60 * np.sin((f - 0.65) / 0.15 * np.pi)
    else:  # gate opens, crowd disperses
        right = 420 - (f - 0.8) / 0.2 * 340
    return int(left), int(right)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=90)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--out", default="data/demo/demo_crowd.mp4")
    args = ap.parse_args()
    rng = np.random.default_rng(42)
    W, H = args.width, args.height
    bg = _background(H, W, rng)
    gate = np.array([0.88 * W, 0.55 * H])

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    truth = open(out.with_name(out.stem + "_truth.csv"), "w")  # true counts per frame, for evaluation
    truth.write("timestamp,left_count,right_count\n")
    left = np.c_[rng.uniform(5, W / 2 - 5, 70), rng.uniform(5, H - 5, 70)]
    right = np.c_[rng.uniform(W / 2 + 5, W - 5, 40), rng.uniform(5, H - 5, 40)]
    lv = rng.normal(0, 1.5, left.shape)
    n_frames = args.seconds * args.fps
    for i in range(n_frames):
        t = i / args.fps
        nl, nr = target_counts(t, args.seconds)
        # left: people wander inside the left half
        while len(left) < nl:
            left = np.vstack([left, [rng.uniform(5, W / 2 - 5), rng.choice([4, H - 5])]])
            lv = np.vstack([lv, rng.normal(0, 1.5, 2)])
        left, lv = left[:max(nl, 1)], lv[:max(nl, 1)]
        lv = 0.92 * lv + rng.normal(0, 0.35, lv.shape)
        left = left + lv
        for k, hi in ((0, W / 2 - 4), (1, H - 4)):  # bounce off the walls
            hit = (left[:, k] < 3) | (left[:, k] > hi)
            lv[hit, k] *= -1
            left[:, k] = np.clip(left[:, k], 3, hi)
        # right: people arrive from the middle and press towards the gate
        while len(right) < nr:
            right = np.vstack([right, [W / 2 + 5, rng.uniform(10, H - 10)]])
        if len(right) > nr:  # dispersal: people nearest the gate leave first
            keep = np.argsort(np.linalg.norm(right - gate, axis=1))[len(right) - nr:]
            right = right[keep]
        d = gate - right
        dist = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
        right = right + d / dist * np.clip((dist - 45) / 50, 0.0, 1.5) + rng.normal(0, 0.6, right.shape)
        left = repel(left)
        for _ in range(3):  # dense crowds need a few relaxation passes
            right = repel(right, strength=0.8)
        right[:, 0] = np.clip(right[:, 0], W / 2 + 3, W - 4)
        right[:, 1] = np.clip(right[:, 1], 3, H - 4)
        pts = np.vstack([left, right]).astype(np.float32)
        truth.write(f"{t:.2f},{len(left)},{len(right)}\n")
        frame = render(pts, H, W, rng, bg=bg)
        cv2.line(frame, (W // 2, 0), (W // 2, H), (90, 90, 90), 1)
        cv2.rectangle(frame, (int(gate[0]) + 25, int(gate[1]) - 40), (W - 1, int(gate[1]) + 40), (40, 40, 40), -1)
        cv2.putText(frame, "GATE", (int(gate[0]) + 30, int(gate[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        vw.write(cv2.GaussianBlur(frame, (3, 3), 0))
        if i % (args.fps * 10) == 0:
            print(f"t={t:5.1f}s  left={len(left)}  right={len(right)}")
    vw.release()
    truth.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
