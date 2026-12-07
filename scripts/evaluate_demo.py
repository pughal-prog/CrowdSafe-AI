"""Compare the density model's zone counts with the true counts of the synthetic demo video.

    python scripts/evaluate_demo.py --config configs/demo.yaml
"""
import argparse

import _common  # noqa: F401
import cv2
import numpy as np

from crowdsafe.config import load_config, resolve
from crowdsafe.pipeline.monitor import Monitor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--every", type=float, default=3.0, help="seconds between checked frames")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg["model"]["gradcam_every"] = 10 ** 9
    cfg["alerts"]["enabled"] = False
    m = Monitor(cfg)
    src = resolve(cfg["video"]["source"])
    truth = np.loadtxt(src.with_name(src.stem + "_truth.csv"), delimiter=",", skiprows=1)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    errs = {z.name: [] for z in m.zones}
    print(f"{'t':>6} " + "  ".join(f"{z.name:>22}" for z in m.zones))
    for t in np.arange(0, truth[-1, 0], args.every):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            break
        out = m.process(frame, t)
        row = truth[int(t * fps)]
        cells = []
        for z, true in zip(out["zones"], row[1:]):
            errs[z["name"]].append(z["count"] - true)
            cells.append(f"pred {z['count']:6.1f} true {true:4.0f}")
        print(f"{t:6.1f} " + "  ".join(f"{c:>22}" for c in cells))
    for name, e in errs.items():
        e = np.array(e)
        print(f"{name}: MAE {np.abs(e).mean():.1f}  mean error {e.mean():+.1f} people")
    m.close()


if __name__ == "__main__":
    main()
