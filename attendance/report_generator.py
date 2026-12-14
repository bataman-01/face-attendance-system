"""CSV / Excel / PDF export with a clean, professional layout."""
import io
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from attendance.attendance_manager import ReportData

log = logging.getLogger(__name__)
NAVY, BLUE, LIGHT = "0B1F3A", "2563EB", "EEF3FB"


def _frame(data: ReportData) -> pd.DataFrame:
    keys = [k for k, _ in data.columns]
    df = pd.DataFrame([{k: r.get(k, "") for k in keys} for r in data.rows], columns=keys)
    return df.rename(columns={k: h for k, h in data.columns})


class ReportGenerator:
    def __init__(self, export_dir: Path, org_name: str = "Smart Attendance System"):
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.org = org_name

    def export(self, data: ReportData, fmt: str) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.export_dir / f"attendance_{data.report}_{stamp}.{fmt}"
        content = {"csv": self.to_csv, "xlsx": self.to_xlsx, "pdf": self.to_pdf}[fmt](data)
        path.write_bytes(content)
        log.info("Exported %s (%d rows)", path.name, len(data.rows))
        return path

    # ------------------------------------------------------------------ CSV
    def to_csv(self, data: ReportData) -> bytes:
        return _frame(data).to_csv(index=False).encode("utf-8-sig")        # BOM -> Excel-friendly

    # ------------------------------------------------------------------ XLSX
    def to_xlsx(self, data: ReportData) -> bytes:
        df = _frame(data)
        buf = io.BytesIO()
        top = 4 + len(data.meta)                                           # rows used by the header block
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            df.to_excel(xw, sheet_name="Report", index=False, startrow=top)
            ws = xw.sheets["Report"]
            ncols = max(len(df.columns), 2)
            ws["A1"] = self.org
            ws["A1"].font = Font(name="Calibri", size=11, color="FFFFFF", bold=True)
            ws["A2"] = data.title
            ws["A2"].font = Font(name="Calibri", size=16, bold=True, color=NAVY)
            for i in (1,):
                for c in range(1, ncols + 1):
                    ws.cell(row=i, column=c).fill = PatternFill("solid", fgColor=NAVY)
            r = 3
            for k, val in data.meta.items():
                ws.cell(row=r, column=1, value=k).font = Font(bold=True, color="475569")
                ws.cell(row=r, column=2, value=val)
                r += 1
            ws.cell(row=r, column=1, value="Generated").font = Font(bold=True, color="475569")
            ws.cell(row=r, column=2, value=datetime.now().strftime("%d %b %Y, %H:%M"))

            thin = Side(style="thin", color="D5DEEB")
            hdr_row = top + 1
            for c in range(1, len(df.columns) + 1):
                cell = ws.cell(row=hdr_row, column=c)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor=BLUE)
                cell.alignment = Alignment(horizontal="center", vertical="center")
            for row in range(hdr_row + 1, hdr_row + 1 + len(df)):
                for c in range(1, len(df.columns) + 1):
                    cell = ws.cell(row=row, column=c)
                    cell.border = Border(bottom=thin)
                    if (row - hdr_row) % 2 == 0:
                        cell.fill = PatternFill("solid", fgColor=LIGHT)
            for i, col in enumerate(df.columns, start=1):
                width = max([len(str(col))] + [len(str(x)) for x in df[col].tolist()]) + 4
                ws.column_dimensions[get_column_letter(i)].width = min(max(width, 12), 40)
            ws.freeze_panes = ws.cell(row=hdr_row + 1, column=1)
            if len(df):
                ws.auto_filter.ref = f"A{hdr_row}:{get_column_letter(len(df.columns))}{hdr_row + len(df)}"
        return buf.getvalue()

    # ------------------------------------------------------------------ PDF
    def to_pdf(self, data: ReportData) -> bytes:
        buf = io.BytesIO()
        wide = len(data.columns) > 6
        pagesize = landscape(A4) if wide else A4
        doc = SimpleDocTemplate(buf, pagesize=pagesize, leftMargin=14 * mm, rightMargin=14 * mm,
                                topMargin=16 * mm, bottomMargin=16 * mm, title=data.title)
        ss = getSampleStyleSheet()
        h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor("#" + NAVY),
                            fontSize=18, alignment=0, spaceAfter=4)
        small = ParagraphStyle("small", parent=ss["Normal"], fontSize=9, textColor=colors.HexColor("#475569"))
        cell = ParagraphStyle("cell", parent=ss["Normal"], fontSize=8.5, leading=10.5)
        head = ParagraphStyle("head", parent=cell, textColor=colors.white, fontName="Helvetica-Bold")

        story = [Paragraph(self.org.upper(), ParagraphStyle("org", parent=small, textColor=colors.HexColor("#" + BLUE),
                                                              fontName="Helvetica-Bold")),
                 Paragraph(data.title, h1)]
        meta = "   |   ".join(f"<b>{k}:</b> {v}" for k, v in data.meta.items())
        story += [Paragraph(meta + f"   |   <b>Generated:</b> {datetime.now():%d %b %Y, %H:%M}", small), Spacer(1, 8)]

        table_rows = [[Paragraph(h, head) for _, h in data.columns]]
        for r in data.rows:
            table_rows.append([Paragraph(str(r.get(k, "")), cell) for k, _ in data.columns])
        if not data.rows:
            table_rows.append([Paragraph("No records found for the selected filters.", cell)]
                              + [Paragraph("", cell)] * (len(data.columns) - 1))
        t = Table(table_rows, repeatRows=1, hAlign="LEFT")
        style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#" + NAVY)),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                 ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#D5DEEB")),
                 ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        for i in range(2, len(table_rows), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#" + LIGHT)))
        t.setStyle(TableStyle(style))
        story += [t, Spacer(1, 8), Paragraph(f"Total rows: {len(data.rows)}", small)]

        def footer(canvas, d):
            canvas.saveState()
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(colors.HexColor("#64748B"))
            canvas.drawString(14 * mm, 9 * mm, "Confidential - contains personal attendance data")
            canvas.drawRightString(pagesize[0] - 14 * mm, 9 * mm, f"Page {d.page}")
            canvas.restoreState()

        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        return buf.getvalue()
