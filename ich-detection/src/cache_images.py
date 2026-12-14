"""Step 3 (optional but strongly recommended): pre-compute the windowed images.

Decoding DICOMs every epoch is the slowest part of training. This converts
each slice once into a 3-channel 256x256 PNG (brain / blood / soft tissue).

    python src/cache_images.py --data_dir <...> --splits /kaggle/working/splits.csv \
        --out_dir /kaggle/working/png
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common import load_slice


def convert(job):
    src, dst, size = job
    if os.path.exists(dst):
        return True
    try:
        img = load_slice(src, size)
        cv2.imwrite(dst, (img * 255).round().astype(np.uint8))
        return True
    except Exception as e:
        print(f"failed {src}: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ids = pd.read_csv(args.splits)["image"]
    jobs = [(os.path.join(args.data_dir, "stage_2_train", f"{i}.dcm"),
             os.path.join(args.out_dir, f"{i}.png"), args.size) for i in ids]
    with ProcessPoolExecutor(args.workers) as ex:
        ok = list(tqdm(ex.map(convert, jobs, chunksize=64), total=len(jobs)))
    print(f"{sum(ok):,}/{len(ok):,} images cached in {args.out_dir}")


if __name__ == "__main__":
    main()
