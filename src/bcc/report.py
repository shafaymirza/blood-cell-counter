"""Lab-style report generation (PDF + HTML)."""
from __future__ import annotations

import datetime as dt
import html
import io
from pathlib import Path

import cv2
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from .counter import FieldResult

DISCLAIMER = ("For research and educational use only. Not a medical device and not for "
              "diagnosis. Estimates assume 100x oil-immersion fields; average 10 or more "
              "fields for reliable values (High/Low flags are withheld below 10 fields) and confirm abnormal results by manual review or "
              "an automated hematology analyzer.")

NAVY = colors.HexColor("#1f3a5f")


def _img_flowable(img_bgr, width_mm=80):
    ok, buf = cv2.imencode(".png", img_bgr)
    h, w = img_bgr.shape[:2]
    width = width_mm * mm
    return Image(io.BytesIO(buf.tobytes()), width=width, height=width * h / w)


def build_pdf(fields: list[FieldResult], summary: dict, out_path: str | Path,
              sample_id: str = "SAMPLE-001", patient: str = "Anonymous",
              requested_by: str = "—") -> Path:
    out_path = Path(out_path)
    ss = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=ss["Normal"], fontSize=8, leading=10,
                           textColor=colors.grey)
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=NAVY, fontSize=18, spaceAfter=2)
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=18 * mm,
                            rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=15 * mm)
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    story = [
        Paragraph("Blood Cell Count Report", h1),
        Paragraph("Automated peripheral blood smear analysis (AI-assisted)", ss["Normal"]),
        Spacer(1, 6),
    ]
    info = Table([
        ["Sample ID", sample_id, "Report date", now],
        ["Patient", patient, "Requested by", requested_by],
        ["Specimen", "Peripheral blood smear (digital)", "Fields analysed", str(summary["n_fields"])],
        ["Method", "YOLOv8 object detection", "Stain", "Not specified"],
    ], colWidths=[28 * mm, 55 * mm, 30 * mm, 55 * mm])
    info.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (0, -1), NAVY), ("TEXTCOLOR", (2, 0), (2, -1), NAVY),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f5f8fb")),
    ]))
    story += [info, Spacer(1, 10), Paragraph("<b>Results</b>", ss["Heading3"])]

    data = [["Parameter", "Result", "Unit", "Reference", "Flag"]]
    data += [list(r) for r in summary["rows"]]
    t = Table(data, colWidths=[55 * mm, 28 * mm, 30 * mm, 35 * mm, 15 * mm])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fb")]),
    ]
    for i, r in enumerate(summary["rows"], start=1):
        if r[4]:
            style += [("TEXTCOLOR", (1, i), (1, i), colors.red),
                      ("TEXTCOLOR", (4, i), (4, i), colors.red),
                      ("FONTNAME", (1, i), (1, i), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    story += [t, Spacer(1, 10)]

    if summary["n_fields"] > 1:
        per = [["Field", "RBC", "WBC", "Platelets"]] + [
            [f.name, f.counts["RBC"], f.counts["WBC"], f.counts["Platelets"]] for f in fields]
        pt = Table(per, colWidths=[70 * mm, 25 * mm, 25 * mm, 25 * mm])
        pt.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8),
                                ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e4ebf3"))]))
        story += [Paragraph("<b>Per-field counts</b>", ss["Heading3"]), pt, Spacer(1, 8)]

    story.append(Paragraph("<b>Annotated field(s)</b> — red: RBC, blue: WBC, green: platelets",
                           ss["Heading3"]))
    imgs = [_img_flowable(f.annotated) for f in fields[:4] if f.annotated is not None]
    if imgs:
        rows = [imgs[i:i + 2] for i in range(0, len(imgs), 2)]
        story.append(Table(rows))
    story += [Spacer(1, 10), Paragraph(DISCLAIMER, small)]
    doc.build(story)
    return out_path


def build_html(summary: dict, sample_id: str = "SAMPLE-001", patient: str = "Anonymous") -> str:
    sample_id, patient = html.escape(sample_id), html.escape(patient)
    rows = "".join(
        f"<tr><td>{p}</td><td style='font-weight:600;color:{'#c62828' if fl else 'inherit'}'>{v}</td>"
        f"<td>{u}</td><td>{ref}</td><td style='color:#c62828;font-weight:700'>{fl}</td></tr>"
        for p, v, u, ref, fl in summary["rows"])
    return f"""
<div style="font-family:Segoe UI,Arial;border:1px solid #d0d7e2;border-radius:8px;padding:14px">
  <div style="color:#1f3a5f;font-size:20px;font-weight:700">Blood Cell Count Report</div>
  <div style="color:#666;font-size:12px;margin-bottom:8px">Sample {sample_id} · Patient {patient} ·
    {summary['n_fields']} field(s) · {dt.datetime.now():%Y-%m-%d %H:%M}</div>
  <table style="width:100%;border-collapse:collapse;font-size:14px">
    <tr style="background:#1f3a5f;color:white"><th align=left style="color:white">Parameter</th><th align=left style="color:white">Result</th>
    <th align=left style="color:white">Unit</th><th align=left style="color:white">Reference</th><th align=left style="color:white">Flag</th></tr>{rows}
  </table>
  <div style="color:#888;font-size:11px;margin-top:8px">{DISCLAIMER}</div>
</div>"""
