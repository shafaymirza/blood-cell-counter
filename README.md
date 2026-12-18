# 🩸 Blood Cell Counter

**Counts red blood cells (RBC), white blood cells (WBC) and platelets in microscope images of blood smears, then produces a lab-style report (HTML + PDF).**

A small healthcare computer-vision project: a YOLOv8 detector fine-tuned on the public BCCD dataset, a counting and estimation layer, a PDF report generator, a command-line tool and a Gradio web app.

![demo](demo/preview.gif)

[Watch the full demo video](demo/blood_cell_counter_demo.mp4) (39 s)

> ⚠️ For research and education only. This is **not** a medical device and must not be used for diagnosis.

---

## Results (held-out test set)

| Class | AP@50 | Count accuracy | Count MAE / image | Exact count |
|---|---|---|---|---|
| RBC | 0.879 | 71.9% | 3.25 | 13.9% |
| WBC | 0.986 | 90.3% | 0.10 | 90.3% |
| Platelets | 0.933 | 75.2% | 0.31 | 70.8% |

**Overall:** mAP@50 = 0.932, mAP@50-95 = 0.640, precision = 0.842, recall = 0.907

72 test images that were never used for training or threshold tuning.

*Count accuracy* is `1 - |predicted - true| / true`, averaged per image (an image with no cells of a class scores 100% only if none are predicted). Per-class confidence thresholds are tuned on the validation split to minimise counting error, then frozen before the test split is scored.

## Features

- **Detection + counting** of RBC, WBC and platelets, with per-class confidence thresholds
- **Multi-field analysis**: upload several fields of the same smear and the counts are averaged
- **Lab-style report** with reference ranges and High/Low flags (flags need at least 10 fields):
  - cells per field (RBC / WBC / platelets)
  - estimated WBC (×10³/µL) = mean WBC per field × 2,000
  - estimated platelets (×10³/µL) = mean platelets per field × 15,000
  - platelets per 100 RBC and the RBC : WBC ratio
- **Annotated images** (red = RBC, blue = WBC, green = platelets)
- **PDF export** (ReportLab), **web app** (Gradio) and **CLI**

## Project structure

```
BloodCellCounter/
├── app.py                    # Gradio web app
├── count_cells.py            # CLI: images -> counts + PDF report
├── src/bcc/
│   ├── prepare_data.py       # BCCD (Pascal VOC) -> YOLO format, label cleaning
│   ├── train.py              # YOLOv8 fine-tuning
│   ├── evaluate.py           # mAP + counting accuracy, threshold tuning
│   ├── counter.py            # inference, counting, lab indices
│   └── report.py             # PDF / HTML lab report
├── scripts/demo/             # records the app and renders the demo video
├── models/bcc_best.pt        # trained weights
├── examples/                 # sample smear images (BCCD test split)
├── reports/                  # metrics + sample report
└── demo/                     # demo video
```

## Quick start

```bash
git clone https://github.com/shafaymirza/blood-cell-counter.git
cd blood-cell-counter
python -m venv .venv
# Windows: .venv\Scripts\activate    |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Web app**

```bash
python app.py        # http://127.0.0.1:7860
```

**Command line**

```bash
python count_cells.py examples/*.jpg --sample-id LAB-042 --save-annotated
```

```
BloodImage_00007.jpg         RBC   6  WBC  1  Platelets  1
BloodImage_00011.jpg         RBC   7  WBC  1  Platelets  0
...
Parameter                 Result      Unit          Reference   Flag
RBC count                 8.8         cells/field   —
WBC count                 1.0         cells/field   —
Estimated WBC             2.0         ×10³/µL       4.0 – 11.0
...
PDF report: reports/LAB-042.pdf
```

## Reproduce training

```bash
git clone --depth 1 https://github.com/Shenggan/BCCD_Dataset.git data/raw/BCCD_Dataset
python -m src.bcc.prepare_data          # -> data/yolo + bccd.yaml
python -m src.bcc.train --epochs 80     # -> models/bcc_best.pt
python -m src.bcc.evaluate              # -> reports/metrics.json / metrics.md
```

Training details: YOLOv8n (COCO-pretrained), 640 px, batch 8, AdamW, mosaic + horizontal/vertical flips + rotation + HSV jitter, early stopping (patience 25). Trained on CPU (AMD Ryzen 5 7430U). Official BCCD splits: 205 train / 87 val / 72 test images.

Training curves, per-epoch metrics (`results.csv`), training settings and confusion matrices are in [`reports/training`](reports/training); test-set plots are in [`reports/test_eval`](reports/test_eval).

Data cleaning in `prepare_data.py`: swapped or out-of-range box coordinates are clamped, degenerate boxes are dropped and exact duplicate annotations are removed.

## Dataset

[BCCD Dataset](https://github.com/Shenggan/BCCD_Dataset) (MIT License): 364 annotated 640×480 Giemsa-stained blood smear images with ~4,900 boxes.

## Limitations

- BCCD is small and comes from a single source, so performance on other microscopes and stains may drop. Fine-tune on local data before relying on it.
- **RBC counting is the weak point** (about 3 cells off per image). Cells in dense, overlapping clumps are often missed.
- Some BCCD images have incomplete RBC labels (a few have visible red cells but none labelled). This affects both training and the measured count accuracy.
- BCCD images are cropped around white cells, so the per-µL estimates on the bundled examples illustrate the report format and are not real lab values.
- Per-µL estimates use the standard manual-smear factors for 100× oil-immersion fields. They are approximate and need 10 or more fields to be meaningful.

## License

MIT © 2026 Shafay Mirza for the code in this repository. It depends on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0; check its terms before commercial use.
