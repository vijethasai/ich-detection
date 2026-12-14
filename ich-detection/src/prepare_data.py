"""Step 1-2: reshape the labels, pick a subset, read PatientIDs, split by patient.

Output: <out_dir>/splits.csv with columns image, patient, fold (train/val), + 6 labels.

Example (Kaggle):
    python src/prepare_data.py \
        --data_dir /kaggle/input/rsna-intracranial-hemorrhage-detection/rsna-intracranial-hemorrhage-detection \
        --n_images 40000 --out_dir /kaggle/working
"""
import argparse
import os

import pandas as pd
import pydicom
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from common import LABELS

# This image in the RSNA training set is known to be unreadable
BAD_IMAGES = {"ID_6431af929"}


def load_labels(csv_path):
    """One row per (image, subtype) -> one row per image with 6 columns."""
    df = pd.read_csv(csv_path)                                     # ID, Label
    df[["image", "subtype"]] = df["ID"].str.rsplit("_", n=1, expand=True)
    n_dup = df.duplicated(["image", "subtype"]).sum()
    print(f"Dropping {n_dup} duplicate label rows")
    labels = (df.drop_duplicates(["image", "subtype"])
                .pivot(index="image", columns="subtype", values="Label"))
    labels = labels[LABELS].astype("int8")       # fixed column order
    labels = labels.drop(index=list(BAD_IMAGES & set(labels.index)))
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True,
                    help="folder with stage_2_train.csv and stage_2_train/")
    ap.add_argument("--n_images", type=int, default=40000,
                    help="size of the subset (0 = use everything)")
    ap.add_argument("--val_size", type=float, default=0.15)
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    labels = load_labels(os.path.join(args.data_dir, "stage_2_train.csv"))
    print(f"{len(labels):,} labelled images in total")
    print("Positive slices per label (full set):")
    print(labels.sum().to_string())

    # Random subset of images. The patient split happens afterwards, so there
    # is still no leakage; it only means each patient keeps some of their slices.
    if args.n_images and args.n_images < len(labels):
        labels = labels.sample(n=args.n_images, random_state=args.seed)

    # PatientID lives in every DICOM header. stop_before_pixels makes this fast.
    img_dir = os.path.join(args.data_dir, "stage_2_train")
    patients, keep = [], []
    for img_id in tqdm(labels.index, desc="Reading headers"):
        try:
            d = pydicom.dcmread(os.path.join(img_dir, f"{img_id}.dcm"),
                                stop_before_pixels=True)
            patients.append(d.PatientID)
            keep.append(img_id)
        except Exception as e:                      # skip unreadable files
            print(f"skip {img_id}: {e}")
    labels = labels.loc[keep]

    df = labels.reset_index()
    df.insert(1, "patient", patients)

    gss = GroupShuffleSplit(n_splits=1, test_size=args.val_size,
                            random_state=args.seed)
    train_idx, val_idx = next(gss.split(df, groups=df["patient"]))
    df["fold"] = "train"
    df.loc[val_idx, "fold"] = "val"

    # Sanity check: no patient in both folds
    tr = set(df.loc[df.fold == "train", "patient"])
    va = set(df.loc[df.fold == "val", "patient"])
    assert not tr & va, "patient leakage between train and val!"

    print(f"\nSubset: {len(df):,} images from {df.patient.nunique():,} patients")
    print(df.groupby("fold")[LABELS].sum().T.to_string())

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "splits.csv")
    df.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
