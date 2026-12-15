"""Render a short demo video (H.264 MP4) of the Blood Cell Counter.

Usage:
    python scripts/make_demo_video.py --out demo/blood_cell_counter_demo.mp4 \
        [--app-shots demo/app_1.png demo/app_2.png]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.bcc.counter import COLORS, BloodCellCounter, summarize  # noqa: E402
from src.bcc.report import build_pdf  # noqa: E402

W, H, FPS = 1280, 720, 30
BG = (250, 247, 244)  # RGB
NAVY = (31, 58, 95)
FONT = "C:/Windows/Fonts/segoeui.ttf"
FONT_B = "C:/Windows/Fonts/segoeuib.ttf"
RGB = {k: (v[2], v[1], v[0]) for k, v in COLORS.items()}


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


def canvas():
    return Image.new("RGB", (W, H), BG)


def to_bgr(img: Image.Image):
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def centered(d, y, text, f, fill=NAVY):
    w = d.textlength(text, font=f)
    d.text(((W - w) / 2, y), text, font=f, fill=fill)


class Writer:
    def __init__(self, path):
        self.path = path
        self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        self.last = None

    def hold(self, frame_bgr, seconds):
        if self.last is not None:  # short crossfade
            for i in range(1, 9):
                a = i / 9
                self.vw.write(cv2.addWeighted(self.last, 1 - a, frame_bgr, a, 0))
        for _ in range(int(seconds * FPS)):
            self.vw.write(frame_bgr)
        self.last = frame_bgr

    def raw(self, frame_bgr):
        self.vw.write(frame_bgr)
        self.last = frame_bgr

    def close(self):
        self.vw.release()


def title_card(title, sub, foot=""):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 8], fill=(198, 40, 40))
    centered(d, 250, title, font(64, True))
    centered(d, 345, sub, font(30), fill=(80, 80, 80))
    if foot:
        centered(d, 620, foot, font(22), fill=(130, 130, 130))
    return to_bgr(im)


def field_frame(img_bgr, boxes_shown, counts, name, stage):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.text((40, 24), "Detecting & counting cells", font=font(34, True), fill=NAVY)
    d.text((40, 70), name, font=font(20), fill=(120, 120, 120))
    # image panel (scaled to 800 px wide)
    h0, w0 = img_bgr.shape[:2]
    scale = 800 / w0
    vis = img_bgr.copy()
    for cls, cf, x1, y1, x2, y2 in boxes_shown:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[cls], 2)
    vis = cv2.resize(vis, (800, int(h0 * scale)))
    im.paste(Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)), (40, 110))
    # count panel
    x = 880
    d.text((x, 130), "Cell counts", font=font(30, True), fill=NAVY)
    labels = [("RBC", "Red blood cells"), ("WBC", "White blood cells"), ("Platelets", "Platelets")]
    for i, (k, lab) in enumerate(labels):
        y = 200 + i * 130
        active = stage >= i
        col = RGB[k] if active else (190, 190, 190)
        d.rounded_rectangle([x, y, x + 350, y + 110], 14, outline=col, width=3,
                            fill=(255, 255, 255))
        d.text((x + 20, y + 12), lab, font=font(22), fill=(90, 90, 90))
        d.text((x + 20, y + 42), str(counts.get(k, 0)) if active else "–", font=font(48, True),
               fill=col)
    return to_bgr(im)


def animate_field(wr: Writer, counter, path):
    img = cv2.imread(str(path))
    res = counter.count(img, Path(path).name)
    order = ["RBC", "WBC", "Platelets"]
    wr.hold(field_frame(img, [], {}, res.name, -1), 1.2)
    shown, counts = [], {}
    for stage, cls in enumerate(order):
        cls_boxes = sorted([b for b in res.boxes if b[0] == cls], key=lambda b: (b[3], b[2]))
        n_frames = 30 if cls == "RBC" else 18
        for f in range(n_frames):
            k = int(round((f + 1) / n_frames * len(cls_boxes)))
            counts[cls] = k
            wr.raw(field_frame(img, shown + cls_boxes[:k], counts, res.name, stage))
        shown += cls_boxes
        for _ in range(8):
            wr.raw(field_frame(img, shown, counts, res.name, stage))
    wr.hold(field_frame(img, shown, counts, res.name, 2), 1.5)
    return res


def metrics_card(metrics_path: Path):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.text((60, 40), "Results on held-out test images", font=font(40, True), fill=NAVY)
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        det, cnt = m["detection"], m["counting"]
        d.text((60, 105), f"{m['n_images']} unseen microscope images  ·  mAP@50 = "
               f"{det['mAP50']:.3f}", font=font(26), fill=(90, 90, 90))
        cols = [("RBC", "Red blood cells"), ("WBC", "White blood cells"), ("Platelets", "Platelets")]
        for i, (k, lab) in enumerate(cols):
            x = 60 + i * 400
            d.rounded_rectangle([x, 180, x + 370, 560], 18, fill=(255, 255, 255),
                                outline=RGB[k], width=3)
            d.text((x + 24, 200), lab, font=font(28, True), fill=RGB[k])
            d.text((x + 24, 260), f"{det['per_class_mAP50'].get(k, 0):.3f}", font=font(64, True),
                   fill=NAVY)
            d.text((x + 24, 345), "detection AP@50", font=font(22), fill=(110, 110, 110))
            d.text((x + 24, 400), f"Count accuracy: {cnt[k]['count_accuracy']*100:.0f}%", font=font(24),
                   fill=(70, 70, 70))
            d.text((x + 24, 440), f"Mean error: {cnt[k]['MAE']:.2f} cells/img", font=font(24),
                   fill=(70, 70, 70))
    return to_bgr(im)


def report_frames(wr: Writer, pdf_path: Path):
    import pymupdf
    doc = pymupdf.open(str(pdf_path))
    pix = doc[0].get_pixmap(dpi=130)
    page = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    pw = 760
    page = page.resize((pw, int(page.height * pw / page.width)))
    def frame(offset):
        im = canvas()
        d = ImageDraw.Draw(im)
        im.paste(page.crop((0, offset, pw, offset + H - 40)), (40, 20))
        d.text((840, 120), "Lab-style report", font=font(38, True), fill=NAVY)
        for i, t in enumerate(["Counts per field", "Estimated WBC & platelets / µL",
                               "Reference ranges for context", "Annotated images",
                               "One-click PDF download"]):
            d.text((850, 200 + i * 52), "•  " + t, font=font(24), fill=(70, 70, 70))
        return to_bgr(im)
    max_off = max(0, page.height - (H - 40))
    wr.hold(frame(0), 1.8)
    steps = int(4.5 * FPS)
    for s in range(steps):
        wr.raw(frame(int(max_off * s / (steps - 1))))
    wr.hold(frame(max_off), 1.5)


def screenshot_card(path):
    im = canvas()
    shot = Image.open(path).convert("RGB")
    shot.thumbnail((W - 80, H - 110))
    d = ImageDraw.Draw(im)
    d.text((40, 20), "Web app (Gradio)", font=font(34, True), fill=NAVY)
    im.paste(shot, ((W - shot.width) // 2, 80 + (H - 90 - shot.height) // 2))
    return to_bgr(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo/blood_cell_counter_demo.mp4")
    ap.add_argument("--weights", default=str(ROOT / "models/bcc_best.pt"))
    ap.add_argument("--images", nargs="*", default=[
        str(ROOT / "examples/BloodImage_00007.jpg"), str(ROOT / "examples/BloodImage_00015.jpg"),
        str(ROOT / "examples/BloodImage_00019.jpg")])
    ap.add_argument("--app-shots", nargs="*", default=[])
    ap.add_argument("--repo", default="github.com/shafaymirza/blood-cell-counter")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    counter = BloodCellCounter(args.weights)
    wr = Writer(tmp)

    wr.hold(title_card("Blood Cell Counter",
                       "AI that counts red cells, white cells & platelets",
                       "YOLOv8 · OpenCV · Gradio · ReportLab"), 3)
    wr.hold(title_card("The problem", "Manual smear counts are slow, tiring and vary between people",
                       "Goal: fast, consistent counts + a ready-to-read lab report"), 3)
    fields = [animate_field(wr, counter, p) for p in args.images]
    wr.hold(metrics_card(ROOT / "reports/metrics.json"), 4.5)
    pdf = Path(tempfile.mkdtemp()) / "demo_report.pdf"
    build_pdf(fields, summarize(fields), pdf, "DEMO-001", "Anonymous")
    report_frames(wr, pdf)
    for s in args.app_shots:
        wr.hold(screenshot_card(s), 3.5)
    wr.hold(title_card("Open source", args.repo,
                       "For research & education only - not a diagnostic device"), 3.5)
    wr.close()

    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-preset", "slow", "-crf", "20",
                    "-movflags", "+faststart", str(out)], check=True)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
