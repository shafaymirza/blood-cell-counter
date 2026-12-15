"""Command-line counter.

Examples:
    python count_cells.py examples/BloodImage_00038.jpg
    python count_cells.py examples/*.jpg --sample-id LAB-042 --out reports/LAB-042.pdf
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2

from src.bcc.counter import BloodCellCounter, summarize
from src.bcc.report import build_pdf


def main():
    ap = argparse.ArgumentParser(description="Count RBC / WBC / platelets and write a lab report")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--weights", default="models/bcc_best.pt")
    ap.add_argument("--sample-id", default="SAMPLE-001")
    ap.add_argument("--patient", default="Anonymous")
    ap.add_argument("--out", default=None, help="PDF path (default reports/<sample-id>.pdf)")
    ap.add_argument("--save-annotated", action="store_true")
    args = ap.parse_args()

    paths = [p for pat in args.images for p in sorted(glob.glob(pat))]
    if not paths:
        raise SystemExit("No images found.")
    counter = BloodCellCounter(args.weights)
    fields = [counter.count(p) for p in paths]
    s = summarize(fields)

    for f in fields:
        print(f"{f.name:28s} RBC {f.counts['RBC']:3d}  WBC {f.counts['WBC']:2d}  "
              f"Platelets {f.counts['Platelets']:2d}")
        if args.save_annotated:
            Path("outputs").mkdir(exist_ok=True)
            cv2.imwrite(f"outputs/annotated_{f.name}", f.annotated)
    print("\nParameter                 Result      Unit          Reference   Flag")
    for p, v, u, r, fl in s["rows"]:
        print(f"{p:25s} {v:11s} {u:13s} {r:11s} {fl}")

    out = Path(args.out or f"reports/{args.sample_id}.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    build_pdf(fields, s, out, args.sample_id, args.patient)
    print(f"\nPDF report: {out}")


if __name__ == "__main__":
    main()
