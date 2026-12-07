"""Train the SE-DenseNet + attention BiGRU crowd level classifier (base paper model).

Labels come from head counts binned into low / moderate / high / critical (--bins).

    python scripts/train_classifier.py --data D:/datasets/ShanghaiTech --part A --bins 150 400 900 --epochs 60
    python scripts/train_classifier.py --synthetic --epochs 3
"""
import argparse

import _common  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from crowdsafe.config import LEVEL_NAMES, pick_device, resolve
from crowdsafe.data.datasets import LevelClips, ShanghaiTechDensity, SyntheticDensity, load_shanghaitech_points
from crowdsafe.models.io import save_checkpoint
from crowdsafe.models.level_classifier import CrowdLevelClassifier


def counts_for(ds):
    if isinstance(ds, ShanghaiTechDensity):
        return [len(load_shanghaitech_points(gt)) for _, gt in ds.items]
    return [ds[i][2] for i in range(len(ds))]


def run_epoch(model, dl, device, opt=None):
    train = opt is not None
    model.train(train)
    correct, n, total = 0, 0, 0.0
    conf = np.zeros((4, 4), int)
    with torch.set_grad_enabled(train):
        for clip, y in dl:
            clip, y = clip.to(device), y.to(device)
            logits, _ = model(clip)
            loss = F.cross_entropy(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            p = logits.argmax(1)
            correct += (p == y).sum().item()
            n += len(y)
            total += loss.item() * len(y)
            for a, b in zip(y.cpu().numpy(), p.cpu().numpy()):
                conf[a, b] += 1
    return total / n, correct / n, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--part", default="A")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--bins", type=float, nargs=3, default=None, help="count thresholds for moderate, high, critical")
    ap.add_argument("--clip", type=int, default=4, help="frames per clip (T)")
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="weights/level_classifier.pth")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    if args.synthetic:
        tr_src, va_src = SyntheticDensity(n=400, seed=11), SyntheticDensity(n=80, seed=12)
        bins = tuple(args.bins or (60, 160, 280))
    else:
        if not args.data:
            ap.error("give --data or --synthetic")
        tr_src = ShanghaiTechDensity(args.data, args.part, "train", train=False)
        va_src = ShanghaiTechDensity(args.data, args.part, "test", train=False)
        bins = tuple(args.bins or (150, 400, 900))
    tr = LevelClips(tr_src, counts_for(tr_src), bins, args.clip, args.size, train=True)
    va = LevelClips(va_src, counts_for(va_src), bins, args.clip, args.size, train=False)
    print("train label counts:", np.bincount([tr[i][1] for i in range(len(tr))], minlength=4))

    model = CrowdLevelClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    tr_dl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=2)
    va_dl = DataLoader(va, batch_size=args.batch, num_workers=2)
    best = -1
    for ep in range(1, args.epochs + 1):
        tl, ta, _ = run_epoch(model, tr_dl, device, opt)
        vl, vacc, conf = run_epoch(model, va_dl, device)
        sched.step()
        flag = ""
        if vacc > best:
            best = vacc
            save_checkpoint(resolve(args.out), model, {"bins": bins, "clip": args.clip, "size": args.size,
                                                       "val_acc": vacc, "levels": LEVEL_NAMES})
            flag = "  saved"
        print(f"epoch {ep:3d}  train acc {ta:.3f}  val loss {vl:.3f}  val acc {vacc:.3f}{flag}")
    print("confusion matrix (rows = true, cols = predicted):", LEVEL_NAMES)
    print(conf)


if __name__ == "__main__":
    main()
