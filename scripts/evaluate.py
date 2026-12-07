"""Evaluate trained models and print the numbers for your report.

    python scripts/evaluate.py density --data D:/datasets/ShanghaiTech --part A
    python scripts/evaluate.py classifier --data D:/datasets/ShanghaiTech --part A
    python scripts/evaluate.py forecaster --synthetic          (or --csv logs/counts.csv)
    python scripts/evaluate.py density --synthetic             (quick check)
"""
import argparse
import math

import _common  # noqa: F401
import numpy as np
import torch
from torch.utils.data import DataLoader

from crowdsafe.config import LEVEL_NAMES, pick_device, resolve
from crowdsafe.data.datasets import LevelClips, ShanghaiTechDensity, SyntheticDensity
from crowdsafe.data.synthetic import crowd_series
from crowdsafe.models.io import load_classifier, load_density, load_forecaster


def eval_density(args, device):
    model, meta = load_density(resolve(args.weights or "weights/csrnet.pth"), device)
    if args.synthetic:
        ds = SyntheticDensity(n=100, h=args.syn_size[0], w=args.syn_size[1],
                              max_people=int(400 * args.syn_size[0] * args.syn_size[1] / (256 * 320)), seed=99)
    else:
        ds = ShanghaiTechDensity(args.data, args.part, "test", train=False)
    errs = []
    with torch.no_grad():
        for x, _, c in DataLoader(ds, batch_size=1):
            errs.append(model(x.to(device)).sum().item() - float(c))
    e = np.array(errs)
    print(f"Density model ({meta.get('data')}) on {len(e)} test images")
    print(f"  MAE  = {np.abs(e).mean():.2f} people")
    print(f"  RMSE = {math.sqrt((e ** 2).mean()):.2f} people")


def _counts(ds):
    from crowdsafe.data.datasets import load_shanghaitech_points

    if isinstance(ds, ShanghaiTechDensity):
        return [len(load_shanghaitech_points(gt)) for _, gt in ds.items]
    return [ds[i][2] for i in range(len(ds))]


def eval_cls(args, device):
    model, meta = load_classifier(resolve(args.weights or "weights/level_classifier.pth"), device)
    if model is None:
        raise SystemExit("train the classifier first")
    bins = tuple(meta.get("bins", (150, 400, 900)))
    src = SyntheticDensity(n=100, seed=98) if args.synthetic else ShanghaiTechDensity(args.data, args.part, "test", train=False)
    ds = LevelClips(src, _counts(src), bins, meta.get("clip", 4), meta.get("size", 160), train=False)
    conf = np.zeros((4, 4), int)
    with torch.no_grad():
        for clip, y in DataLoader(ds, batch_size=8):
            p = model(clip.to(device))[0].argmax(1).cpu().numpy()
            for a, b in zip(y.numpy(), p):
                conf[a, b] += 1
    acc = np.trace(conf) / conf.sum()
    print(f"Crowd level classifier on {conf.sum()} clips, bins {bins}")
    print(f"  accuracy = {acc:.3f}")
    for i, n in enumerate(LEVEL_NAMES):
        tp = conf[i, i]
        prec = tp / max(1, conf[:, i].sum())
        rec = tp / max(1, conf[i].sum())
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        print(f"  {n:<9} precision {prec:.3f}  recall {rec:.3f}  F1 {f1:.3f}")
    print("  confusion (rows true, cols predicted):\n", conf)


def eval_forecaster(args, device):
    model, meta = load_forecaster(resolve(args.weights or "weights/forecaster.pth"), device)
    if model is None:
        raise SystemExit("train the forecaster first")
    h, H = model.history, model.horizon
    rng = np.random.default_rng(123)
    if args.csv:
        from train_forecaster import series_from_csv

        series = series_from_csv(args.csv, meta.get("step_seconds", 30))
    else:
        series = [crowd_series(int(rng.integers(80, 200)), rng) for _ in range(200)]
    m_err, n_err, l_err = [], [], []
    for s in series:
        for i in range(0, len(s) - h - H + 1, 3):
            x, y = s[i:i + h], s[i + h:i + h + H]
            m_err.append(np.abs(model.predict(x) - y).mean())
            n_err.append(np.abs(x[-1] - y).mean())
            slope = np.polyfit(np.arange(10), x[-10:], 1)[0]
            l_err.append(np.abs(np.clip(x[-1] + slope * np.arange(1, H + 1), 0, None) - y).mean())
    print(f"Forecaster: history {h} steps, horizon {H} steps, {len(m_err)} windows")
    print(f"  LSTM MAE         = {np.mean(m_err):.3f} persons/m2")
    print(f"  no-change MAE    = {np.mean(n_err):.3f}")
    print(f"  linear-trend MAE = {np.mean(l_err):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["density", "classifier", "forecaster"])
    ap.add_argument("--data")
    ap.add_argument("--part", default="A")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--syn-size", type=int, nargs=2, default=[256, 320])
    ap.add_argument("--csv")
    ap.add_argument("--weights")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.what != "forecaster" and not (args.data or args.synthetic):
        ap.error("give --data or --synthetic")
    device = pick_device(args.device)
    {"density": eval_density, "classifier": eval_cls, "forecaster": eval_forecaster}[args.what](args, device)


if __name__ == "__main__":
    main()
