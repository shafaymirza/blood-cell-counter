"""Render the demo video: model output + real app footage -> 1080x1350 MP4.

Run record_app.py first, then: python scripts/demo/render_video.py [--at 1.5 4 ...]
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import pymupdf
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.bcc.counter import BloodCellCounter, summarize  # noqa: E402
from src.bcc.report import build_pdf  # noqa: E402

TEST, LABELS = ROOT / "data/yolo/images/test", ROOT / "data/yolo/labels/test"
WORK = ROOT / "outputs/demo"
FPS = 30
MARKS = {"uploaded": 30, "click": 102, "results": 112, "report": 170}  # printed by record_app.py


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def missed_rbc(stem, boxes):
    """Labelled red cells that no predicted box covers, ignoring duplicate labels."""
    found = [b[2:] for b in boxes if b[0] == "RBC"]
    missed = []
    for ln in (LABELS / f"{stem}.txt").read_text().splitlines():
        c, x, y, w, h = map(float, ln.split())
        g = [(x - w / 2) * 640, (y - h / 2) * 480, (x + w / 2) * 640, (y + h / 2) * 480]
        if c == 0 and all(iou(g, o) < 0.3 for o in found + missed):
            missed.append(g)
    return missed


def prepare():
    counter = BloodCellCounter(ROOT / "models/bcc_best.pt")
    fields = []
    for stem in ("00366", "00226", "00205", "00341", HARD):
        p = TEST / f"BloodImage_{stem}.jpg"
        res = counter.count(p)
        im = cv2.resize(cv2.imread(str(p)), (1280, 960), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(str(WORK / f"{stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        fields.append({"src": f"{stem}.jpg", "boxes": [[b[0], *b[2:]] for b in res.boxes]})
        if stem == HARD:
            fields[-1]["missed"] = missed_rbc(p.stem, res.boxes)
            print(stem, res.counts, "missed", len(fields[-1]["missed"]))
        if stem == "00205":
            three = [counter.count(TEST / f"BloodImage_{s}.jpg") for s in ("00366", "00226", "00205")]
            build_pdf(three, summarize(three), WORK / "r.pdf", "LAB-042", "Anonymous")
            pymupdf.open(str(WORK / "r.pdf"))[0].get_pixmap(dpi=200).save(str(WORK / "report.png"))
    n = len(list((WORK / "app").glob("*.jpg")))
    (WORK / "data.js").write_text("const D=" + json.dumps({"fields": fields, "frames": n, "marks": MARKS}))
    shutil.copy(Path(__file__).with_name("video.html"), WORK / "video.html")


HARD = "00088"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "demo/blood_cell_counter_demo.mp4"))
    ap.add_argument("--at", nargs="*", type=float, help="only save stills at these times")
    a = ap.parse_args()
    prepare()
    with sync_playwright() as pw:
        pg = pw.chromium.launch(channel="chrome").new_page(viewport={"width": 1080, "height": 1350})
        pg.on("pageerror", lambda e: print("PAGE ERROR", e))
        pg.goto((WORK / "video.html").as_uri())
        pg.evaluate("ready")
        dur = pg.evaluate("DUR")
        print("duration", dur)
        if a.at:
            for i, t in enumerate(a.at):
                pg.evaluate("t=>render(t)", t)
                pg.screenshot(path=str(WORK / f"still_{i:02d}.jpg"), type="jpeg", quality=90)
            return
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS),
                               "-c:v", "mjpeg", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                               "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-colorspace", "bt709",
                               "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                               "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
        for i in range(int(dur * FPS)):
            pg.evaluate("t=>render(t)", i / FPS)
            ff.stdin.write(pg.screenshot(type="jpeg", quality=97))
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("ffmpeg failed")
    print("Wrote", a.out)


if __name__ == "__main__":
    main()
