from io import BytesIO
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


def build_pdf_report(filename, predicted_class, scores, interface_name, generated_at):
    """Build a non-diagnostic PDF record of one model inference."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], textColor=colors.HexColor("#17365D"), spaceAfter=8)
    story = [Paragraph("NeuroFed-XAI — MRI Model Output Report", title),
             Paragraph("Research and educational use only · Not a medical report or diagnosis", styles["Heading2"]),
             Spacer(1, 6*mm), Paragraph(f"<b>Source image:</b> {filename}", styles["BodyText"]),
             Paragraph(f"<b>Interface:</b> {interface_name}", styles["BodyText"]),
             Paragraph(f"<b>Generated:</b> {generated_at.strftime('%Y-%m-%d %H:%M:%S')}", styles["BodyText"]),
             Spacer(1, 5*mm), Paragraph("Model output", styles["Heading2"]),
             Paragraph(f"<b>Top dataset category:</b> {predicted_class.replace('_', ' ')}", styles["BodyText"]), Spacer(1, 3*mm)]
    names = ["Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented"]
    rows = [["Dataset class", "Softmax score"]] + [[n.replace("_", " "), f"{float(s):.2%}"] for n, s in zip(names, scores)]
    table = Table(rows, colWidths=[100*mm, 55*mm])
    table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17365D")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#B8C5D6")), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F1F5F9")]), ("PADDING", (0,0), (-1,-1), 8)]))
    story += [table, Spacer(1, 7*mm), Paragraph("Important limitations", styles["Heading2"]),
              Paragraph("This document records an experimental model output. A softmax score is not a calibrated probability of disease. The model may be incorrect. Grad-CAM indicates model sensitivity and is not clinical evidence. This system is not established for diagnosis, screening, triage, or treatment. Do not make healthcare decisions from this report. Consult a qualified healthcare professional for interpretation of medical images.", styles["BodyText"]),
              Spacer(1, 4*mm), Paragraph("EfficientNet-B0 + CBAM · 224 × 224 RGB · Four dataset classes", styles["Italic"])]
    doc.build(story)
    return buffer.getvalue()
