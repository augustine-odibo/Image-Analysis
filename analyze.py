"""Automated fluorescence image analysis pipeline.

Layout: data/<condition>/<image>.tif
Each image: 2-channel stack (channel 0 = nuclear/segmentation, channel 1 = signal)
or single-channel (used for both).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import io, filters, measure, morphology, segmentation, feature

EXTS = {".tif", ".tiff", ".png", ".jpg"}


def load_channels(path, seg_ch=0, sig_ch=1):
    img = io.imread(path)
    if img.ndim == 2:
        return img.astype(float), img.astype(float)
    if img.shape[0] <= 5:
        img = np.moveaxis(img, 0, -1)
    seg = img[..., seg_ch].astype(float)
    sig = img[..., min(sig_ch, img.shape[-1] - 1)].astype(float)
    return seg, sig


def segment_cells(seg_img, min_area=50, sigma=1.5, min_distance=8):
    smooth = filters.gaussian(seg_img, sigma=sigma)
    mask = smooth > filters.threshold_otsu(smooth)
    mask = morphology.remove_small_objects(mask, min_area)
    mask = ndi.binary_fill_holes(mask)
    dist = ndi.distance_transform_edt(mask)
    peaks = feature.peak_local_max(dist, min_distance=min_distance,
                                   labels=measure.label(mask))
    markers = np.zeros_like(mask, dtype=int)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return segmentation.watershed(-dist, markers, mask=mask)


def measure_cells(labels, sig_img, condition, image_name, px_size=1.0):
    bg = np.median(sig_img[labels == 0]) if (labels == 0).any() else 0.0
    rows = []
    for r in measure.regionprops(labels, intensity_image=sig_img):
        area = r.area
        mean_int = r.mean_intensity
        rows.append({
            "condition": condition,
            "image": image_name,
            "cell_id": r.label,
            "area_px": area,
            "area_um2": area * px_size ** 2,
            "mean_intensity": mean_int,
            "integrated_density": mean_int * area,
            "background": bg,
            "CTCF": mean_int * area - area * bg,
        })
    return rows


def save_qc(seg_img, labels, out_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(seg_img, cmap="gray")
    ax.contour(labels > 0, colors="r", linewidths=0.5)
    ax.axis("off")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data")
    p.add_argument("--output", default="results")
    p.add_argument("--px-size", type=float, default=1.0, help="um per pixel")
    p.add_argument("--seg-channel", type=int, default=0)
    p.add_argument("--sig-channel", type=int, default=1)
    p.add_argument("--min-area", type=int, default=50)
    a = p.parse_args()

    out = Path(a.output)
    (out / "qc").mkdir(parents=True, exist_ok=True)
    rows = []

    for cond_dir in sorted(d for d in Path(a.input).iterdir() if d.is_dir()):
        for f in sorted(cond_dir.iterdir()):
            if f.suffix.lower() not in EXTS:
                continue
            seg, sig = load_channels(f, a.seg_channel, a.sig_channel)
            labels = segment_cells(seg, min_area=a.min_area)
            rows += measure_cells(labels, sig, cond_dir.name, f.name, a.px_size)
            save_qc(seg, labels, out / "qc" / f"{cond_dir.name}_{f.stem}.png")
            print(f"{cond_dir.name}/{f.name}: {labels.max()} cells")

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_cell_measurements.csv", index=False)

    summary = (df.groupby("condition")
                 .agg(n_cells=("cell_id", "count"),
                      n_images=("image", "nunique"),
                      mean_CTCF=("CTCF", "mean"),
                      sd_CTCF=("CTCF", "std"),
                      median_CTCF=("CTCF", "median"),
                      mean_area_um2=("area_um2", "mean"))
                 .reset_index())
    summary["sem_CTCF"] = summary["sd_CTCF"] / np.sqrt(summary["n_cells"])
    summary.to_csv(out / "condition_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    df.boxplot(column="CTCF", by="condition", ax=ax, grid=False)
    ax.set_ylabel("CTCF (a.u.)")
    plt.suptitle("")
    fig.savefig(out / "ctcf_by_condition.png", dpi=150, bbox_inches="tight")
    print(summary)


if __name__ == "__main__":
    main()
