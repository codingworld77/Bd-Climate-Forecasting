"""E15 - convert the markdown manuscript to a Word document.

Run: python experiments/e15_build_docx.py
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate")
SRC = ROOT / "MANUSCRIPT.md"
OUT = ROOT / "MANUSCRIPT.docx"
FIGDIR = ROOT / "results" / "figures"

BODY_FONT = "Times New Roman"
BODY_SIZE = 11
TABLE_SIZE = 8.5
IMAGE_WIDTH = Cm(16.0)

IMG_RE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]+)\)")
EQ_RE = re.compile(r"^\$\$\s*(\d+)\s*\|\s*(.*?)\s*\$\$$")
MATH_FONT = "Cambria Math"
MATH_KEYWORDS = {"exp", "log", "max", "min", "tanh", "ReLU", "rank", "diag", "E", "Cov", "Var"}
SUB_SUP_RE = re.compile(r"(_\{[^}]*\}|\^\{[^}]*\})")


def set_base_style(doc: Document) -> None:
    st = doc.styles["Normal"]
    st.font.name = BODY_FONT
    st.font.size = Pt(BODY_SIZE)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    pf = st.paragraph_format
    pf.space_after = Pt(6)
    pf.line_spacing = 1.15
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _math_run(par, txt: str, size: float):
    """One run of mathematics: Cambria Math, italic for variables only."""
    run = par.add_run(txt)
    run.font.name = MATH_FONT
    run.font.size = Pt(size)
    core = txt.strip()
    has_letters = bool(re.search(r"[A-Za-z]", core))
    run.italic = has_letters and core not in MATH_KEYWORDS
    return run


def add_math_runs(par, text: str, size: float = 10) -> None:
    """Render ``x_{t}`` / ``B^{2}`` markup as real sub- and superscripts."""
    for part in SUB_SUP_RE.split(text):
        if not part:
            continue
        if part.startswith("_{") and part.endswith("}"):
            run = _math_run(par, part[2:-1], size)
            run.font.subscript = True
        elif part.startswith("^{") and part.endswith("}"):
            run = _math_run(par, part[2:-1], size)
            run.font.superscript = True
        else:
            _math_run(par, part, size)


def add_equation(doc: Document, raw: str) -> None:
    """Centred numbered display equation.

    ``<<BR>>`` in the body starts a new centred line within the same numbered
    equation; long bodies are set at a slightly smaller size so they do not wrap.
    """
    m = EQ_RE.match(raw)
    if not m:
        return
    number, body = m.group(1), m.group(2)
    size = 10.0 if len(body) <= 95 else (9.2 if len(body) <= 125 else 8.6)
    lines = [ln.strip() for ln in body.split("<<BR>>")]

    par = doc.add_paragraph()
    pf = par.paragraph_format
    pf.space_before = Pt(4)
    pf.space_after = Pt(8)
    pf.line_spacing = 1.0
    pf.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)

    par.add_run("\t")
    add_math_runs(par, lines[0], size)
    par.add_run("\t")
    num = par.add_run(f"({number})")
    num.font.size = Pt(9.5)
    for extra in lines[1:]:
        par.add_run().add_break()
        par.add_run("\t")
        add_math_runs(par, extra, size)


def add_runs(par, text: str) -> None:
    """Render **bold**, *italic*, `code` and x_{t} / x^{2} inline markers."""
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|_\{[^}]*\}|\^\{[^}]*\})", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("_{") and tok.endswith("}") and len(tok) > 3:
            run = par.add_run(tok[2:-1])
            run.font.subscript = True
        elif tok.startswith("^{") and tok.endswith("}") and len(tok) > 3:
            run = par.add_run(tok[2:-1])
            run.font.superscript = True
        elif tok.startswith("**") and tok.endswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            par.add_run(tok[1:-1]).italic = True
        elif tok.startswith("`") and tok.endswith("`"):
            run = par.add_run(tok[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        else:
            par.add_run(tok)


def heading(doc: Document, text: str, level: int) -> None:
    par = doc.add_paragraph()
    par.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    par.paragraph_format.space_after = Pt(6)
    par.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = par.add_run(text)
    run.bold = True
    run.font.name = BODY_FONT
    run.font.size = Pt(14 if level == 1 else 12)
    if level == 1:
        run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x57)
    # keep with next paragraph
    par.paragraph_format.keep_with_next = True


def add_image(doc: Document, path: Path, caption: str) -> None:
    if not path.exists():
        print(f"  MISSING {path}")
        return
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(8)
    par.paragraph_format.space_after = Pt(2)
    par.add_run().add_picture(str(path), width=IMAGE_WIDTH)
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(10)
        run = cap.add_run(caption)
        run.italic = True
        run.font.size = Pt(9)


def shade(cell, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def add_table(doc: Document, rows: list[list[str]], caption: str | None) -> None:
    if caption:
        cap = doc.add_paragraph()
        cap.paragraph_format.space_before = Pt(10)
        cap.paragraph_format.space_after = Pt(2)
        add_runs(cap, caption)

    n_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    # A row whose only non-empty cell is bold text is a group header: merge it
    # across the full width and shade it.
    group_rows = set()
    for i, row in enumerate(rows):
        filled = [c for c in row if c.strip()]
        if len(filled) == 1 and filled[0].startswith("**"):
            group_rows.add(i)

    for i, row in enumerate(rows):
        if i in group_rows:
            label = re.sub(r"\*\*", "", row[0]).strip()
            merged = table.cell(i, 0).merge(table.cell(i, n_cols - 1))
            merged.text = ""
            par = merged.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            run = par.add_run(label)
            run.bold = True
            run.font.size = Pt(TABLE_SIZE)
            run.font.name = BODY_FONT
            shade(merged, "D6E3F0")
            continue
        for j in range(n_cols):
            cell = table.cell(i, j)
            cell.text = ""
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            text = row[j] if j < len(row) else ""
            run = par.add_run(re.sub(r"\*\*", "", text))
            run.font.size = Pt(TABLE_SIZE)
            run.font.name = BODY_FONT
            if i == 0:
                run.bold = True
                shade(cell, "E8EEF7")

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # ---- column widths proportional to content, and a repeating header --------
    clean_len = []
    for j in range(n_cols):
        longest = max((len(re.sub(r"\*\*", "", r[j])) if j < len(r) else 0) for r in rows)
        clean_len.append(max(longest, 4))
    weights = [min(max(l / 11.0, 0.8), 3.2) for l in clean_len]
    total = sum(weights)
    widths = [Cm(16.0 * w / total) for w in weights]
    table.autofit = False
    for j, w in enumerate(widths):
        for cell in table.columns[j].cells:
            try:
                cell.width = w
            except Exception:
                pass

    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)

    # Small tables should not break across pages, and rows must not split.
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.append(cant)
    if len(rows) <= 8:
        for row in table.rows[:-1]:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.keep_with_next = True


def is_separator_row(cells: list[str]) -> bool:
    return all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c)


def parse_table_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def main() -> int:
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    set_base_style(doc)

    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.left_margin = section.right_margin = Cm(2.5)
    section.top_margin = section.bottom_margin = Cm(2.5)

    # footer page numbers
    footer_par = section.footer.paragraphs[0]
    footer_par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer_par.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.addnext(fld)

    i = 0
    n_fig = n_tab = n_eq = 0
    pending_table_caption = None
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("# "):
            title = stripped[2:].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(60)
            p.paragraph_format.space_after = Pt(12)
            r = p.add_run(title)
            r.bold = True
            r.font.size = Pt(18)
            r.font.name = BODY_FONT
            i += 1
            continue

        if stripped.startswith("### "):
            heading(doc, stripped[4:].strip(), 2)
            i += 1
            continue

        if stripped.startswith("## "):
            heading(doc, stripped[3:].strip(), 1)
            i += 1
            continue

        if stripped == "---":
            i += 1
            continue

        if stripped.startswith("$$") and stripped.endswith("$$"):
            add_equation(doc, stripped)
            n_eq += 1
            i += 1
            continue

        m = IMG_RE.match(stripped)
        if m:
            path = ROOT / m.group("path")
            caption = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("*"):
                caption = lines[j].strip().strip("*").strip()
                i = j
            add_image(doc, path, caption)
            n_fig += 1
            i += 1
            continue

        if stripped.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = parse_table_row(lines[i])
                if not is_separator_row(cells):
                    rows.append(cells)
                i += 1
            add_table(doc, rows, pending_table_caption)
            pending_table_caption = None
            n_tab += 1
            continue

        # bold caption line like **Table 3. ...**
        if re.fullmatch(r"\*\*Table .*\*\*", stripped):
            pending_table_caption = stripped
            i += 1
            continue

        # numbered or bulleted list item (kept as literal numbering so the
        # document reproduces the source exactly)
        m_num = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        m_bul = re.match(r"^[-*]\s+(.*)$", stripped)
        if m_num or m_bul:
            prefix = f"{m_num.group(1)}. " if m_num else "• "
            buf = [m_num.group(2) if m_num else m_bul.group(1)]
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if (not nxt or nxt.startswith("#") or nxt.startswith("|") or nxt == "---"
                        or IMG_RE.match(nxt) or re.match(r"^(\d+\.|[-*])\s+", nxt)
                        or re.fullmatch(r"\*\*Table .*\*\*", nxt)):
                    break
                buf.append(nxt)
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.75)
            p.paragraph_format.space_after = Pt(3)
            p.add_run(prefix)
            add_runs(p, " ".join(buf))
            continue

        # normal paragraph: gather until blank / structural line
        buf = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith("#") or nxt.startswith("|")
                    or nxt == "---" or IMG_RE.match(nxt)
                    or re.match(r"^(\d+\.|[-*])\s+", nxt)
                    or re.fullmatch(r"\*\*Table .*\*\*", nxt)):
                break
            buf.append(nxt)
            i += 1
        text = " ".join(buf)
        if text.startswith("*") and text.endswith("*") and text.count("*") == 2:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(text.strip("*"))
            r.italic = True
            r.font.size = Pt(9)
        else:
            p = doc.add_paragraph()
            add_runs(p, text)

    doc.save(OUT)
    size_mb = OUT.stat().st_size / 1e6
    print(f"wrote {OUT.name}: {n_fig} figures, {n_tab} tables, {n_eq} equations, {size_mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
