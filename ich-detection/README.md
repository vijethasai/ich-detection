# Brain Bleed Detection on Head CT

A pretrained ResNet-50 looks at each slice of a head CT scan and predicts whether
there is bleeding inside the skull (intracranial hemorrhage), plus which of five
subtypes it is: epidural, intraparenchymal, intraventricular, subarachnoid, subdural.

**Task:** multi-label classification, 6 sigmoid outputs (`any` + 5 subtypes)
**Data:** [RSNA Intracranial Hemorrhage Detection](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection) (Kaggle)
**Metric:** log loss and AUC per subtype on a **patient-level** validation split

> The images are not included in this repository. The dataset is for
> non-commercial research and education only and may not be redistributed.
> Download it from Kaggle after accepting the competition rules.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `src/prepare_data.py` | Drops duplicate label rows, pivots to one row per image × 6 labels, samples a subset, reads `PatientID` from DICOM headers, makes a grouped train/val split (no patient in both) |
| 2 | `src/cache_images.py` | Converts each DICOM to Hounsfield units, applies 3 windows (brain 40/80, blood 80/200, soft tissue 40/380) as RGB channels, saves 256×256 PNGs |
| 3 | `src/train.py` | Fine-tunes ResNet-50 (ImageNet weights) with `BCEWithLogitsLoss`, mixed precision, OneCycle LR; keeps the best epoch by validation weighted log loss |
| 4 | `src/evaluate.py` | Per-subtype log loss and AUC, ROC curves → `results/` |

Shared code (windowing, HU conversion with the fix for mis-encoded 12-bit scans) is in `src/common.py`.

## How to run (Kaggle notebook, free GPU)

Open `notebooks/kaggle_run.ipynb` on Kaggle, add the competition data as input,
turn on GPU and Internet, then run all cells. Or step by step:

```bash
DATA=/kaggle/input/rsna-intracranial-hemorrhage-detection/rsna-intracranial-hemorrhage-detection
python src/prepare_data.py --data_dir $DATA --n_images 40000 --out_dir /kaggle/working
python src/cache_images.py --data_dir $DATA --splits /kaggle/working/splits.csv --out_dir /kaggle/working/png
python src/train.py   --splits /kaggle/working/splits.csv --png_dir /kaggle/working/png --out_dir /kaggle/working --epochs 5
python src/evaluate.py --splits /kaggle/working/splits.csv --png_dir /kaggle/working/png --weights /kaggle/working/best_model.pt --out_dir results
```

## Results (pilot run)

Pilot run on a small random subset: **5,000 slices from 4,300 patients**,
85/15 patient-level split, **1 epoch** on a Kaggle T4 GPU.

| Label | Positives (val) | Log loss | AUC |
|---|---|---|---|
| any | 121 | 0.271 | 0.919 |
| epidural | 2 | 0.019 | 0.843* |
| intraparenchymal | 49 | 0.165 | 0.923 |
| intraventricular | 27 | 0.113 | 0.918 |
| subarachnoid | 35 | 0.147 | 0.867 |
| subdural | 58 | 0.210 | 0.875 |

\*Only 2 epidural slices in validation, so this number is not reliable.

Accuracy is misleading here: always predicting "no epidural" would score 99.7%.

![ROC curves](results/roc_curves.png)

**Next step:** train on 40,000+ slices for 5 epochs, which the code supports
(`--n_images 40000 --epochs 5`).

## Lessons / pitfalls handled

- **Split by patient, not by slice.** Neighbouring slices are nearly identical; a slice-level split leaks and inflates scores.
- **Hounsfield units + 3 windows**, not raw pixels or a single window: some bleeds are almost invisible in one window.
- **Sigmoid + BCE, not softmax:** one slice can have several bleed types.
- **Duplicate rows** in `stage_2_train.csv` are dropped before pivoting (pandas refuses to pivot otherwise).
- **Class imbalance:** most slices have no bleed, so accuracy is misleading; `metrics.csv` shows the accuracy of a model that always says "no".

## Limitations

Slice-level 2D model trained on a subset; it ignores context from neighbouring
slices. Research/education project only — not a medical device.
