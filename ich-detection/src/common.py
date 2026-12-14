"""Shared helpers: label names, DICOM loading, Hounsfield units and windowing."""
import numpy as np
import pydicom
import cv2

# Fixed column order for the 6 outputs. "any" first, then the 5 subtypes.
LABELS = ["any", "epidural", "intraparenchymal",
          "intraventricular", "subarachnoid", "subdural"]

# (level, width) for the three windows stacked as R, G, B channels
WINDOWS = [(40, 80),    # brain
           (80, 200),   # blood / subdural
           (40, 380)]   # soft tissue


def window(hu, level, width):
    """Clip HU values to one window and scale to 0..1."""
    lo, hi = level - width / 2, level + width / 2
    return (np.clip(hu, lo, hi) - lo) / (hi - lo)


def to_hu(d):
    """Raw DICOM pixels -> Hounsfield units.

    Some RSNA scans store 12-bit unsigned pixels with a wrong intercept.
    The well-known fix: shift by 1000, wrap values above 4096, use intercept -1000.
    """
    px = d.pixel_array.astype(np.float32)
    slope = float(d.RescaleSlope)
    intercept = float(d.RescaleIntercept)
    if (int(d.BitsStored) == 12 and int(d.PixelRepresentation) == 0
            and intercept > -100):
        px = px + 1000
        px[px >= 4096] -= 4096
        intercept = -1000.0
    return px * slope + intercept


def load_slice(path, size=256):
    """Read one DICOM and return an HxWx3 float32 image in 0..1."""
    d = pydicom.dcmread(path)
    hu = to_hu(d)
    img = np.stack([window(hu, lv, wd) for lv, wd in WINDOWS], -1)
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32)
