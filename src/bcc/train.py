"""Fine-tune a YOLOv8 detector on BCCD.

Usage:
    python -m src.bcc.train --epochs 80
The best weights are copied to models/bcc_best.pt
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo/bccd.yaml")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="bcc")
    ap.add_argument("--resume", default=None, help="path to last.pt of an interrupted run")
    args = ap.parse_args()

    model = YOLO(args.resume or args.model)
    train_args = {"resume": True} if args.resume else dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs",
        name=args.name,
        exist_ok=True,
        patience=25,
        seed=42,
        workers=0,
        # microscopy images have no canonical orientation -> flips are safe
        fliplr=0.5,
        flipud=0.5,
        degrees=10,
        hsv_h=0.02,
        mosaic=1.0,
        close_mosaic=10,
        plots=True,
    )
    model.train(**train_args)
    best = Path(model.trainer.best)
    Path("models").mkdir(exist_ok=True)
    shutil.copy2(best, "models/bcc_best.pt")
    print("Saved models/bcc_best.pt")


if __name__ == "__main__":
    main()
