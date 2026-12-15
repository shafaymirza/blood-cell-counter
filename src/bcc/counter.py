"""Cell detection + counting + lab-style indices."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from ultralytics import YOLO

CLASSES = ["RBC", "WBC", "Platelets"]
# BGR colours for drawing
COLORS = {"RBC": (60, 60, 220), "WBC": (220, 120, 40), "Platelets": (40, 170, 40)}
# Per-class confidence thresholds (tuned on the validation split; see evaluate.py)
DEFAULT_CONF = {"RBC": 0.55, "WBC": 0.25, "Platelets": 0.50}

# Manual-smear estimation factors (100x oil-immersion field):
#   WBC/µL       ≈ mean WBC per field × 2,000
#   Platelets/µL ≈ mean platelets per field × 15,000
WBC_FACTOR = 2_000
PLT_FACTOR = 15_000
# Below this many fields the estimates are too noisy to flag as High/Low
MIN_FIELDS_FOR_FLAGS = 10

REFERENCE = {
    "wbc_est": (4.0, 11.0),      # ×10^3 /µL
    "plt_est": (150.0, 450.0),   # ×10^3 /µL
    "plt_per_100rbc": (5.0, 10.0),  # ~1 platelet per 10–20 RBC
}


@dataclass
class FieldResult:
    name: str
    counts: dict
    boxes: list = field(default_factory=list)  # (cls, conf, x1, y1, x2, y2)
    annotated: np.ndarray | None = None


class BloodCellCounter:
    def __init__(self, weights: str | Path = "models/bcc_best.pt", conf: dict | None = None,
                 imgsz: int = 640, iou: float = 0.5):
        self.model = YOLO(str(weights))
        self.conf = {**DEFAULT_CONF, **(conf or {})}
        self.imgsz = imgsz
        self.iou = iou

    def count(self, image: np.ndarray | str | Path, name: str = "field") -> FieldResult:
        if not isinstance(image, np.ndarray):
            name = Path(image).name
            path = image
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Could not read image: {path}")
        min_conf = min(self.conf.values())
        res = self.model.predict(image, imgsz=self.imgsz, conf=min_conf, iou=self.iou,
                                 verbose=False, device="cpu")[0]
        counts = {c: 0 for c in CLASSES}
        boxes = []
        for b in res.boxes:
            cls = CLASSES[int(b.cls)]
            cf = float(b.conf)
            if cf < self.conf[cls]:
                continue
            x1, y1, x2, y2 = map(float, b.xyxy[0])
            counts[cls] += 1
            boxes.append((cls, cf, x1, y1, x2, y2))
        return FieldResult(name, counts, boxes, self.draw(image, boxes))

    @staticmethod
    def draw(image: np.ndarray, boxes) -> np.ndarray:
        out = image.copy()
        for cls, cf, x1, y1, x2, y2 in boxes:
            col = COLORS[cls]
            thick = 2 if cls != "RBC" else 1
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), col, thick)
            if cls != "RBC":
                cv2.putText(out, f"{cls} {cf:.2f}", (int(x1), max(12, int(y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        return out

    def count_many(self, images: Iterable) -> list[FieldResult]:
        return [self.count(im) for im in images]


def summarize(fields: list[FieldResult]) -> dict:
    """Aggregate per-field counts into lab-style indices."""
    n = max(len(fields), 1)
    tot = {c: sum(f.counts[c] for f in fields) for c in CLASSES}
    mean = {c: tot[c] / n for c in CLASSES}
    wbc_est = mean["WBC"] * WBC_FACTOR / 1000  # ×10^3/µL
    plt_est = mean["Platelets"] * PLT_FACTOR / 1000
    plt_per_100rbc = 100 * tot["Platelets"] / tot["RBC"] if tot["RBC"] else 0.0
    rbc_wbc = tot["RBC"] / tot["WBC"] if tot["WBC"] else None

    def flag(v, key):
        if len(fields) < MIN_FIELDS_FOR_FLAGS:
            return ""
        lo, hi = REFERENCE[key]
        return "L" if v < lo else "H" if v > hi else ""

    rows = [
        ("RBC count", f"{mean['RBC']:.1f}", "cells/field", "—", ""),
        ("WBC count", f"{mean['WBC']:.1f}", "cells/field", "—", ""),
        ("Platelet count", f"{mean['Platelets']:.1f}", "cells/field", "—", ""),
        ("Estimated WBC", f"{wbc_est:.1f}", "×10³/µL", "4.0 – 11.0", flag(wbc_est, "wbc_est")),
        ("Estimated platelets", f"{plt_est:.0f}", "×10³/µL", "150 – 450", flag(plt_est, "plt_est")),
        ("Platelets per 100 RBC", f"{plt_per_100rbc:.1f}", "ratio", "5 – 10",
         flag(plt_per_100rbc, "plt_per_100rbc")),
        ("RBC : WBC ratio", f"{rbc_wbc:.0f} : 1" if rbc_wbc else "n/a", "ratio", "—", ""),
    ]
    return {"n_fields": len(fields), "total": tot, "mean": mean, "rows": rows,
            "wbc_est": wbc_est, "plt_est": plt_est, "plt_per_100rbc": plt_per_100rbc}
