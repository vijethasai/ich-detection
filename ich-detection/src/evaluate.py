"""Step 5: per-subtype log loss and AUC on the patient-level validation split.

    python src/evaluate.py --splits /kaggle/working/splits.csv \
        --png_dir /kaggle/working/png --weights /kaggle/working/best_model.pt \
        --out_dir results
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from common import LABELS
from dataset import ICHDataset
from train import build_model, predict, weighted_log_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--png_dir", default=None)
    ap.add_argument("--dcm_dir", default=None)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.splits)
    va = df[df.fold == "val"]
    dl = DataLoader(ICHDataset(va, png_dir=args.png_dir, dcm_dir=args.dcm_dir),
                    args.batch_size, num_workers=args.workers)

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    p, y = predict(model.to(device), dl, device)

    rows = []
    for k, name in enumerate(LABELS):
        n_pos = int(y[:, k].sum())
        auc = roc_auc_score(y[:, k], p[:, k]) if 0 < n_pos < len(y) else np.nan
        rows.append({"label": name, "positives": n_pos,
                     "prevalence": round(n_pos / len(y), 4),
                     "log_loss": round(log_loss(y[:, k], p[:, k], labels=[0, 1]), 4),
                     "auc": round(auc, 4)})
    res = pd.DataFrame(rows)
    # Why plain accuracy is misleading: predicting "no bleed" for everything
    res["accuracy_if_always_no"] = (1 - res["prevalence"]).round(4)

    os.makedirs(args.out_dir, exist_ok=True)
    res.to_csv(os.path.join(args.out_dir, "metrics.csv"), index=False)
    print(res.to_string(index=False))
    print(f"\nWeighted log loss (any x2): {weighted_log_loss(p, y):.4f}")
    print(f"Mean AUC: {res['auc'].mean():.4f}")

    # ROC curve for every output
    fig, ax = plt.subplots(figsize=(6, 6))
    for k, name in enumerate(LABELS):
        if 0 < y[:, k].sum() < len(y):
            fpr, tpr, _ = roc_curve(y[:, k], p[:, k])
            ax.plot(fpr, tpr, label=f"{name} (AUC {res.auc[k]:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves, patient-level validation split")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "roc_curves.png"), dpi=150)
    print(f"Saved metrics.csv and roc_curves.png to {args.out_dir}")


if __name__ == "__main__":
    main()
