"""Train the LSTM crowd build-up forecaster.

From the monitor's own logs (best: record a few events with run.py first):
    python scripts/train_forecaster.py --csv logs/counts.csv --step-seconds 30 --history 20 --horizon 20

From generated build-up curves (works with no data, good starting point):
    python scripts/train_forecaster.py --synthetic --history 20 --horizon 10
"""
import argparse
import csv
from collections import defaultdict

import _common  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from crowdsafe.config import pick_device, resolve
from crowdsafe.data.synthetic import crowd_series
from crowdsafe.models.forecaster import CrowdForecaster
from crowdsafe.models.io import save_checkpoint


def series_from_csv(path, step_seconds):
    """logs/counts.csv rows: timestamp, zone, count, density. Average density per zone per time bucket."""
    buckets = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            b = int(float(row["timestamp"]) // step_seconds)
            buckets[row["zone"]][b].append(float(row["density"]))
    out = []
    for zone, bs in buckets.items():
        keys = sorted(bs)
        out.append(np.array([np.mean(bs[k]) for k in keys], np.float32))
    return out


def windows(series_list, history, horizon):
    X, Y = [], []
    for s in series_list:
        for i in range(0, len(s) - history - horizon + 1):
            X.append(s[i:i + history])
            Y.append(s[i + history:i + history + horizon])
    return np.array(X, np.float32), np.array(Y, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--step-seconds", type=float, default=30)
    ap.add_argument("--history", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--scale", type=float, default=5.0)
    ap.add_argument("--n-series", type=int, default=1500, help="number of synthetic curves")
    ap.add_argument("--out", default="weights/forecaster.pth")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    rng = np.random.default_rng(0)

    if args.csv:
        series = series_from_csv(args.csv, args.step_seconds)
    elif args.synthetic:
        series = [crowd_series(int(rng.integers(80, 200)), rng) for _ in range(args.n_series)]
    else:
        ap.error("give --csv or --synthetic")
    rng.shuffle(series)
    cut = max(1, int(0.85 * len(series)))
    Xtr, Ytr = windows(series[:cut], args.history, args.horizon)
    Xva, Yva = windows(series[cut:], args.history, args.horizon)
    if len(Xtr) == 0 or len(Xva) == 0:
        raise SystemExit("Not enough data: record longer logs or lower --history/--horizon.")
    print(f"train windows {len(Xtr)}  val windows {len(Xva)}")

    s = args.scale
    Xtr_t, Ytr_t = torch.from_numpy(Xtr / s), torch.from_numpy(Ytr / s)
    Xva_t, Yva_t = torch.from_numpy(Xva / s).to(device), torch.from_numpy(Yva / s).to(device)
    model = CrowdForecaster(args.history, args.horizon, scale=s).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    best = float("inf")
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            loss = F.smooth_l1_loss(model(Xtr_t[idx].to(device)), Ytr_t[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xva_t)
            mae = (pred - Yva_t).abs().mean().item() * s
            naive = (Xva_t[:, -1:] - Yva_t).abs().mean().item() * s  # "no change" baseline
        flag = ""
        if mae < best:
            best = mae
            save_checkpoint(resolve(args.out), model, {"history": args.history, "horizon": args.horizon, "scale": s,
                                                       "step_seconds": args.step_seconds, "val_mae": mae,
                                                       "naive_mae": naive})
            flag = "  saved"
        print(f"epoch {ep:3d}  val MAE {mae:.3f} persons/m2  (no-change baseline {naive:.3f}){flag}")


if __name__ == "__main__":
    main()
