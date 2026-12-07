"""Train the CSRNet density model.

Real data (recommended, on a GPU):
    python scripts/train_density.py --data D:/datasets/ShanghaiTech --part A --epochs 200 --pretrained

Quick check without any download (synthetic images, CPU friendly):
    python scripts/train_density.py --synthetic --epochs 3
"""
import argparse
import math
import time

import _common  # noqa: F401  (sets up imports and logging)
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from crowdsafe.config import pick_device, resolve
from crowdsafe.data.datasets import ShanghaiTechDensity, SyntheticDensity
from crowdsafe.models.csrnet import CSRNet
from crowdsafe.models.io import save_checkpoint


def evaluate(model, loader, device):
    model.eval()
    abs_err, sq_err, n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, _, count in loader:
            pred = model(x.to(device)).sum(dim=(1, 2, 3)).cpu()
            err = pred - count.float()
            abs_err += err.abs().sum().item()
            sq_err += (err ** 2).sum().item()
            n += len(count)
    return abs_err / n, math.sqrt(sq_err / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="ShanghaiTech root folder")
    ap.add_argument("--part", default="A", choices=["A", "B"])
    ap.add_argument("--synthetic", action="store_true", help="train on generated images (for testing only)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--pretrained", action="store_true", help="start from ImageNet VGG16 weights (downloads once)")
    ap.add_argument("--resume", help="continue from a checkpoint")
    ap.add_argument("--out", default="weights/csrnet.pth")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--syn-size", type=int, nargs=2, default=[256, 320], help="synthetic image size H W")
    ap.add_argument("--syn-n", type=int, default=400, help="number of synthetic training images")
    ap.add_argument("--scene", action="store_true", help="synthetic crops of full video-like scenes (recommended)")
    args = ap.parse_args()

    device = pick_device(args.device)
    if args.synthetic:
        h, w = args.syn_size
        mp = int(400 * h * w / (256 * 320))  # same crowd density range at any size
        train_ds = SyntheticDensity(n=args.syn_n, h=h, w=w, max_people=mp, seed=1, scene=args.scene)
        val_ds = SyntheticDensity(n=60, h=h, w=w, max_people=mp, seed=2, scene=args.scene)
        lr = args.lr or 1e-4
    else:
        if not args.data:
            ap.error("give --data <ShanghaiTech folder> or use --synthetic")
        train_ds = ShanghaiTechDensity(args.data, args.part, "train", train=True)
        val_ds = ShanghaiTechDensity(args.data, args.part, "test", train=False)
        lr = args.lr or 1e-5
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=1 if not args.synthetic else 8, num_workers=args.workers)

    model = CSRNet(pretrained_frontend=args.pretrained).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=False)["state_dict"])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    print(f"device={device} train={len(train_ds)} val={len(val_ds)} lr={lr}")

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, d, _ in train_dl:
            x, d = x.to(device), d.to(device)
            pred = model(x)
            # pixel-wise MSE on density + a small count term keeps totals honest
            loss = F.mse_loss(pred, d, reduction="sum") / len(x) + 1e-3 * F.l1_loss(pred.sum((1, 2, 3)), d.sum((1, 2, 3)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        mae, rmse = evaluate(model, val_dl, device)
        flag = ""
        if mae < best:
            best = mae
            save_checkpoint(resolve(args.out), model, {"mae": mae, "rmse": rmse, "epoch": epoch,
                                                       "data": "synthetic" if args.synthetic else f"ShanghaiTech-{args.part}"})
            flag = "  saved"
        print(f"epoch {epoch:3d}  loss {total / max(1, len(train_dl)):.4f}  val MAE {mae:.2f}  RMSE {rmse:.2f}  "
              f"({time.time() - t0:.0f}s){flag}")
    print(f"best val MAE {best:.2f} -> {args.out}")


if __name__ == "__main__":
    main()
