# Automated Fluorescence Image Analysis

Python/pandas pipeline that batch-processes fluorescence microscopy images (1,500+ cells per condition), replacing manual per-cell measurement. Developed in the Villanova biomaterials lab.

## Steps
1. Load images by condition folder
2. Gaussian smoothing + Otsu threshold
3. Distance-transform watershed to split touching cells
4. Per-cell area, mean intensity, integrated density, CTCF
5. Export per-cell CSV, condition summary, QC overlays, boxplot

## Usage
```
pip install -r requirements.txt
python analyze.py --input data --output results --px-size 0.65
```
Place images in `data/<condition>/` (e.g. `data/control/`, `data/treated/`).

## Outputs
- results/per_cell_measurements.csv
- results/condition_summary.csv
- results/qc/ (segmentation overlays)
- results/ctcf_by_condition.png
