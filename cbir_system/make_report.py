"""Sinh báo cáo Word cho Yêu cầu 3–4, dùng báo cáo YC1–2 làm mẫu định dạng."""
from __future__ import annotations

import copy
import json
import sqlite3
import sys
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402

ROOT = HERE.parent
OUT = HERE / "output"
FIG = OUT / "figures"
TEMPLATE = ROOT / "Bao_cao_CSDL_tim_kiem_anh_mon_an.docx"
DEST = ROOT / "Bao_cao_YC3_YC4_trich_rut_dac_trung_va_tim_kiem.docx"

REP = json.load(open(OUT / "eval_report.json", encoding="utf-8"))
DEMO = json.load(open(OUT / "demo_summary.json", encoding="utf-8"))
AB = REP["ablation"]


def vn(x, nd=3):
    """Định dạng số kiểu Việt Nam (dấu phẩy thập phân)."""
    if isinstance(x, (int,)) or (isinstance(x, float) and x.is_integer() and nd == 0):
        return f"{int(x):,}".replace(",", ".")
    if abs(x) < 0.5 * 10 ** (-nd):
        x = 0.0
    s = f"{x:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x, nd=1):
    return vn(100 * x, nd) + "%"


# ---------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.d = docx.Document(str(TEMPLATE))
        body = self.d.element.body
        for el in list(body):
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        self.fig_no = 0
        self.tab_no = 0
        names = [s.name for s in self.d.styles]
        if "Heading 3" not in names:
            from docx.enum.style import WD_STYLE_TYPE
            h3 = self.d.styles.add_style("Heading 3", WD_STYLE_TYPE.PARAGRAPH)
            h3.base_style = self.d.styles["Heading 2"]
            h3.font.size = Pt(10.5)
            h3.font.bold = True
            h3.font.italic = False
            h3.font.color.rgb = docx.shared.RGBColor(0x17, 0x36, 0x5D)
            h3.paragraph_format.space_before = Pt(10)
            h3.paragraph_format.space_after = Pt(4)
            h3.paragraph_format.keep_with_next = True
            pPr = h3.element.get_or_add_pPr()
            ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), "2"); pPr.append(ol)

    def p(self, text="", style="Normal", bold_prefix=None, align=None):
        par = self.d.add_paragraph(style=style)
        if bold_prefix:
            r = par.add_run(bold_prefix)
            r.bold = True
        if text:
            par.add_run(text)
        if align == "center":
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return par

    def rich(self, parts, style="Normal"):
        """parts: list of (text, fmt) với fmt ∈ {'', 'b', 'i', 'code'}."""
        par = self.d.add_paragraph(style=style)
        for t, f in parts:
            r = par.add_run(t)
            if "b" in f:
                r.bold = True
            if "i" in f:
                r.italic = True
            if "code" in f:
                r.font.name = "Consolas"
                r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
                r.font.size = Pt(9.5)
        return par

    def bullet(self, text, bold_prefix=None):
        par = self.d.add_paragraph(style="Normal")
        par.paragraph_format.left_indent = Pt(16)
        par.paragraph_format.first_line_indent = Pt(-10)
        par.paragraph_format.space_after = Pt(3)
        par.add_run("•  ")
        if bold_prefix:
            par.add_run(bold_prefix).bold = True
        par.add_run(text)
        return par

    def code(self, text):
        for line in text.strip("\n").split("\n"):
            par = self.d.add_paragraph(style="Normal")
            pf = par.paragraph_format
            pf.space_after = Pt(0); pf.space_before = Pt(0); pf.left_indent = Pt(12)
            r = par.add_run(line if line else " ")
            r.font.name = "Consolas"; r.font.size = Pt(8.5)
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
            pPr = par._p.get_or_add_pPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "F2F6FA")
            pPr.append(shd)
        self.d.add_paragraph(style="Normal").paragraph_format.space_after = Pt(2)

    def figure(self, path, caption, width_cm=17.0):
        par = self.d.add_paragraph(style="Normal")
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(str(path), width=Emu(int(width_cm * 360000)))
        self.fig_no += 1
        self.p(f"Hình {self.fig_no}. {caption}", "Caption")

    def table(self, header, rows, widths, caption=None, bold_first_col=False, font_size=None):
        if caption:
            self.tab_no += 1
            cp = self.p(f"Bảng {self.tab_no}. {caption}", "Caption")
            cp.paragraph_format.keep_with_next = True
        total = sum(widths)
        widths = [int(w * 9900 / total) for w in widths]
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        tbl = t._tbl
        tblPr = tbl.tblPr
        for tag, attrs in (("w:tblW", {"w:w": "9900", "w:type": "dxa"}),
                           ("w:tblLayout", {"w:type": "fixed"})):
            el = OxmlElement(tag)
            for k, v in attrs.items():
                el.set(qn(k), v)
            tblPr.append(el)
        mar = OxmlElement("w:tblCellMar")
        for side, v in (("top", 70), ("left", 90), ("bottom", 70), ("right", 90)):
            e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa")
            mar.append(e)
        tblPr.append(mar)
        bd = OxmlElement("w:tblBorders")
        for side, sz, col in (("top", 5, "B8C7D1"), ("left", 4, "D4DDE4"), ("bottom", 5, "B8C7D1"),
                              ("right", 4, "D4DDE4"), ("insideH", 4, "D4DDE4"),
                              ("insideV", 4, "D4DDE4")):
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), col)
            bd.append(e)
        tblPr.append(bd)
        grid = tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(w))
        for ri, row in enumerate([header] + rows):
            tr = t.rows[ri]
            trPr = tr._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            if ri == 0:
                h = OxmlElement("w:tblHeader"); h.set(qn("w:val"), "true"); trPr.append(h)
            fill = "17365D" if ri == 0 else ("FFFFFF" if ri % 2 else "F2F6FA")
            for ci, val in enumerate(row):
                cell = tr.cells[ci]
                tcPr = cell._tc.get_or_add_tcPr()
                tcW = OxmlElement("w:tcW"); tcW.set(qn("w:w"), str(widths[ci]))
                tcW.set(qn("w:type"), "dxa"); tcPr.append(tcW)
                shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill); tcPr.append(shd)
                par = cell.paragraphs[0]
                par.style = self.d.styles["Table Text"]
                par.paragraph_format.keep_together = True
                r = par.add_run(str(val))
                if font_size:
                    r.font.size = Pt(font_size)
                if ri == 0:
                    r.bold = True
                    r.font.color.rgb = docx.shared.RGBColor(0xFF, 0xFF, 0xFF)
                elif bold_first_col and ci == 0:
                    r.bold = True
        self.d.add_paragraph(style="Normal").paragraph_format.space_after = Pt(2)
        return t

    def save(self):
        from build_report_content import MEMBERS
        cp = self.d.core_properties
        cp.title = "Báo cáo Yêu cầu 3–4: trích rút đặc trưng, CSDL và tìm kiếm ảnh"
        # tác giả = thành viên nhóm (bỏ giá trị kế thừa từ tệp mẫu)
        cp.author = ", ".join(ten for ten, _ in MEMBERS)
        cp.last_modified_by = cp.author
        self.d.save(str(DEST))
        # cập nhật tiêu đề trang (header)
        return DEST


def db_facts():
    con = sqlite3.connect(HERE / "food_features.db")
    q = lambda s: con.execute(s).fetchall()  # noqa: E731
    return {
        "n_img": q("select count(*) from images")[0][0],
        "n_feat": q("select count(*) from features")[0][0],
        "n_dish": q("select count(*) from dishes")[0][0],
        "n_ft": q("select count(*) from feature_types")[0][0],
        "fallback": q("select sum(mask_fallback) from images")[0][0],
        "food_ratio": q("select avg(food_ratio) from images")[0][0],
        "n_orb": q("select avg(n_orb), min(n_orb) from images")[0],
        "size_mb": (HERE / "food_features.db").stat().st_size / 1e6,
        "configs": q("select name, weights from search_config"),
    }


def main():
    from build_report_content import build  # nội dung tách riêng
    R = Report()
    build(R, REP, DEMO, db_facts(), vn, pct)
    path = R.save()
    print("Đã lưu", path)


if __name__ == "__main__":
    main()
