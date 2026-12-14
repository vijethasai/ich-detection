"""Step 4: fine-tune a pretrained ResNet-50 with 6 sigmoid outputs.

    python src/train.py --splits /kaggle/working/splits.csv \
        --png_dir /kaggle/working/png --out_dir /kaggle/working --epochs 5
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torchvision
from torch.utils.data import DataLoader

from common import LABELS
from dataset import ICHDataset

# Kaggle competition weighting: "any" counts double in the weighted log loss
CLASS_WEIGHTS = torch.tensor([2, 1, 1, 1, 1, 1], dtype=torch.float32)


def build_model(pretrained=True):
    weights = "IMAGENET1K_V2" if pretrained else None
    model = torchvision.models.resnet50(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, len(LABELS))
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def weighted_log_loss(p, y, w=CLASS_WEIGHTS.numpy()):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))      # (N, 6)
    return float((ll * w).sum(1).mean() / w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--png_dir", default=None, help="cached PNGs (recommended)")
    ap.add_argument("--dcm_dir", default=None, help="raw DICOMs (slow fallback)")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no_pretrained", action="store_true")
    args = ap.parse_args()
    assert args.png_dir or args.dcm_dir, "give --png_dir or --dcm_dir"

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    df = pd.read_csv(args.splits)
    tr, va = df[df.fold == "train"], df[df.fold == "val"]
    kw = dict(png_dir=args.png_dir, dcm_dir=args.dcm_dir, size=args.size)
    train_dl = DataLoader(ICHDataset(tr, train=True, **kw), args.batch_size,
                          shuffle=True, num_workers=args.workers,
                          pin_memory=True, drop_last=True)
    val_dl = DataLoader(ICHDataset(va, **kw), args.batch_size * 2,
                        num_workers=args.workers, pin_memory=True)
    print(f"train {len(tr):,} images | val {len(va):,} images")

    model = build_model(not args.no_pretrained).to(device)
    # BCE on each of the 6 outputs independently: multi-label, NOT softmax
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    w = CLASS_WEIGHTS.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    os.makedirs(args.out_dir, exist_ok=True)
    best, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for step, (x, y) in enumerate(train_dl, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = (loss_fn(model(x).float(), y) * w).sum(1).mean() / w.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_dl)} "
                      f"loss {running / step:.4f}")

        p, y = predict(model, val_dl, device)
        val_loss = weighted_log_loss(p, y)
        history.append({"epoch": epoch, "train_loss": running / len(train_dl),
                        "val_weighted_logloss": val_loss})
        print(f"epoch {epoch}: train {running / len(train_dl):.4f} | "
              f"val weighted log loss {val_loss:.4f} | {time.time() - t0:.0f}s")
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best_model.pt"))
            print("  saved best_model.pt")

    pd.DataFrame(history).to_csv(os.path.join(args.out_dir, "history.csv"), index=False)
    print(f"Best val weighted log loss: {best:.4f}")


if __name__ == "__main__":
    main()
