"""Evaluate detection (mAP) and counting accuracy on the held-out test split.

Usage:
    python -m src.bcc.evaluate --weights models/bcc_best.pt
Writes reports/metrics.json and reports/metrics.md
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

CLASSES = ["RBC", "WBC", "Platelets"]


def gt_counts(label_file: Path):
    c = [0, 0, 0]
    if label_file.exists():
        for ln in label_file.read_text().splitlines():
            if ln.strip():
                c[int(ln.split()[0])] += 1
    return c


def predict_all(model, img_dir: Path):
    preds = {}
    for p in sorted(img_dir.glob("*.jpg")):
        r = model.predict(str(p), imgsz=640, conf=0.05, iou=0.5, verbose=False, device="cpu")[0]
        preds[p.stem] = [(int(b.cls), float(b.conf)) for b in r.boxes]
    return preds


def count_metrics(preds, label_dir: Path, conf: dict):
    errs = {c: [] for c in CLASSES}
    accs = {c: [] for c in CLASSES}
    for stem, boxes in preds.items():
        gt = gt_counts(label_dir / f"{stem}.txt")
        for k, c in enumerate(CLASSES):
            pc = sum(1 for cl, cf in boxes if cl == k and cf >= conf[c])
            errs[c].append(abs(pc - gt[k]))
            if gt[k]:
                accs[c].append(max(0.0, 1 - abs(pc - gt[k]) / gt[k]))
            else:
                accs[c].append(1.0 if pc == 0 else 0.0)
    return {c: {"MAE": float(np.mean(errs[c])), "count_accuracy": float(np.mean(accs[c])),
                "exact_match": float(np.mean([e == 0 for e in errs[c]]))} for c in CLASSES}


def tune_thresholds(preds, label_dir):
    """Pick per-class confidence threshold minimising count MAE on the validation split."""
    best = {}
    grid = np.round(np.arange(0.15, 0.71, 0.05), 2)
    for c in CLASSES:
        scores = [(count_metrics(preds, label_dir, {**{k: 0.35 for k in CLASSES}, c: t})[c]["MAE"], t)
                  for t in grid]
        best[c] = float(min(scores)[1])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/bcc_best.pt")
    ap.add_argument("--data", default="data/yolo")
    args = ap.parse_args()
    data = Path(args.data)
    model = YOLO(args.weights)

    val_preds = predict_all(model, data / "images/val")
    thr = tune_thresholds(val_preds, data / "labels/val")
    print("Tuned per-class thresholds (val):", thr)

    m = model.val(data=str(data / "bccd.yaml"), split="test", imgsz=640, device="cpu",
                  plots=True, project="runs", name="test_eval", exist_ok=True, verbose=False)
    det = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
           "precision": float(m.box.mp), "recall": float(m.box.mr),
           "per_class_mAP50": {CLASSES[i]: float(m.box.ap50[j])
                               for j, i in enumerate(m.box.ap_class_index)}}

    test_preds = predict_all(model, data / "images/test")
    cnt = count_metrics(test_preds, data / "labels/test", thr)
    out = {"split": "test", "n_images": len(test_preds), "thresholds": thr,
           "detection": det, "counting": cnt}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(out, indent=2))

    md = ["| Class | AP@50 | Count accuracy | Count MAE / image | Exact count |",
          "|---|---|---|---|---|"]
    for c in CLASSES:
        md.append(f"| {c} | {det['per_class_mAP50'].get(c, 0):.3f} | "
                  f"{cnt[c]['count_accuracy']*100:.1f}% | {cnt[c]['MAE']:.2f} | "
                  f"{cnt[c]['exact_match']*100:.1f}% |")
    md.append(f"\n**Overall:** mAP@50 = {det['mAP50']:.3f}, mAP@50-95 = {det['mAP50-95']:.3f}, "
              f"precision = {det['precision']:.3f}, recall = {det['recall']:.3f}")
    Path("reports/metrics.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
