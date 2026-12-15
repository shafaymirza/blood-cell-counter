"""Convert the BCCD dataset (Pascal VOC XML) into YOLO format.

Usage:
    python -m src.bcc.prepare_data --src data/raw/BCCD_Dataset/BCCD --out data/yolo
"""
from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = ["RBC", "WBC", "Platelets"]


def parse_voc(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    w = int(root.find("size/width").text)
    h = int(root.find("size/height").text)
    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASSES:
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        # fix swapped / out-of-range coordinates present in a few BCCD files
        x1, x2 = sorted((max(0, min(x1, w)), max(0, min(x2, w))))
        y1, y2 = sorted((max(0, min(y1, h)), max(0, min(y2, h))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        boxes.append((CLASSES.index(name), x1, y1, x2, y2))
    return w, h, boxes


def to_yolo_lines(w, h, boxes):
    lines, seen = [], set()
    for c, x1, y1, x2, y2 in boxes:
        key = (c, round(x1), round(y1), round(x2), round(y2))
        if key in seen:  # drop exact duplicate annotations
            continue
        seen.add(key)
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/BCCD_Dataset/BCCD")
    ap.add_argument("--out", default="data/yolo")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)

    splits = {}
    for split in ("train", "val", "test"):
        ids = (src / "ImageSets/Main" / f"{split}.txt").read_text().split()
        splits[split] = [i for i in ids if (src / "JPEGImages" / f"{i}.jpg").exists()]

    stats = {}
    for split, ids in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        counts = [0, 0, 0]
        for i in ids:
            w, h, boxes = parse_voc(src / "Annotations" / f"{i}.xml")
            lines = to_yolo_lines(w, h, boxes)
            for ln in lines:
                counts[int(ln.split()[0])] += 1
            shutil.copy2(src / "JPEGImages" / f"{i}.jpg", out / "images" / split / f"{i}.jpg")
            (out / "labels" / split / f"{i}.txt").write_text("\n".join(lines))
        stats[split] = (len(ids), counts)

    yaml = (
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {k}: {v}\n" for k, v in enumerate(CLASSES))
    )
    (out / "bccd.yaml").write_text(yaml)
    for split, (n, c) in stats.items():
        print(f"{split:5s}: {n:3d} images | RBC {c[0]:4d}  WBC {c[1]:3d}  Platelets {c[2]:3d}")
    print(f"Wrote {out / 'bccd.yaml'}")


if __name__ == "__main__":
    main()
