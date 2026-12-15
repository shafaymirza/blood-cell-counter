"""Gradio web app: upload smear images -> counts + lab-style report (HTML + PDF).

Run:  python app.py   (opens http://127.0.0.1:7860)
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import cv2
import gradio as gr

from src.bcc.counter import CLASSES, BloodCellCounter, summarize
from src.bcc.report import build_html, build_pdf

ROOT = Path(__file__).parent
counter = BloodCellCounter(ROOT / "models" / "bcc_best.pt")
EXAMPLES = sorted(str(p) for p in (ROOT / "examples").glob("*.jpg"))


def analyse(files, sample_id, patient, conf_rbc, conf_wbc, conf_plt):
    if not files:
        raise gr.Error("Upload at least one microscope image.")
    counter.conf = {"RBC": conf_rbc, "WBC": conf_wbc, "Platelets": conf_plt}
    paths = [f if isinstance(f, str) else f.name for f in files]
    fields = [counter.count(p) for p in paths]
    summary = summarize(fields)
    gallery = [(cv2.cvtColor(f.annotated, cv2.COLOR_BGR2RGB),
                f"{f.name}: RBC {f.counts['RBC']} · WBC {f.counts['WBC']} · PLT {f.counts['Platelets']}")
               for f in fields]
    table = [[f.name] + [f.counts[c] for c in CLASSES] for f in fields]
    safe_id = re.sub(r"[^\w-]+", "_", sample_id or "report")
    pdf = Path(tempfile.mkdtemp()) / f"{safe_id}_blood_count.pdf"
    build_pdf(fields, summary, pdf, sample_id or "SAMPLE-001", patient or "Anonymous")
    return gallery, table, build_html(summary, sample_id or "SAMPLE-001", patient or "Anonymous"), str(pdf)


with gr.Blocks(title="Blood Cell Counter") as demo:
    gr.Markdown("# 🩸 Blood Cell Counter\nCounts **red cells, white cells and platelets** in "
                "microscope images of blood smears and produces a lab-style report. "
                "_Research / education use only._")
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(label="Smear image(s) — one image per field", file_count="multiple",
                            file_types=["image"])
            sample_id = gr.Textbox(label="Sample ID", value="SAMPLE-001")
            patient = gr.Textbox(label="Patient (optional)", value="Anonymous")
            with gr.Accordion("Confidence thresholds", open=False):
                c_r = gr.Slider(0.05, 0.9, counter.conf["RBC"], step=0.05, label="RBC")
                c_w = gr.Slider(0.05, 0.9, counter.conf["WBC"], step=0.05, label="WBC")
                c_p = gr.Slider(0.05, 0.9, counter.conf["Platelets"], step=0.05, label="Platelets")
            btn = gr.Button("Count cells", variant="primary")
            if EXAMPLES:
                gr.Examples([[EXAMPLES[:1]], [EXAMPLES[:3]]], inputs=[files], label="Examples")
        with gr.Column(scale=2):
            gallery = gr.Gallery(label="Detections", columns=2, height=420, object_fit="contain")
            report = gr.HTML()
            table = gr.Dataframe(headers=["Field"] + CLASSES, label="Per-field counts")
            pdf = gr.File(label="Download PDF report")
    btn.click(analyse, [files, sample_id, patient, c_r, c_w, c_p], [gallery, table, report, pdf])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
