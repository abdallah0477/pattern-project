"""Build the Word report from report/overleaf/main.tex in the ELCN201 report format.

Format source (cover page, TOC, table of figures, styles): the ELCN201 Project 1 report docx (path in argv[1]).
Content: report/overleaf/main.tex (single source of truth). Sections follow the project document.
usage: python report/build_docx.py <format.docx> <out.docx>
"""
import copy
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
TEX = (ROOT / "overleaf/main.tex").read_text()
FIG = ROOT / "overleaf"
FMT, OUT = sys.argv[1], sys.argv[2]
DEMO = "https://t13pattern1220257.streamlit.app/"
TEXTW = 6.5  # inches (US Letter, 1in margins, as the format file)

# ---------------------------------------------------------------- math / inline
SYM = {r"\times": "×", r"\rightarrow": "→", r"\ge": "≥", r"\le": "≤", r"\approx": "≈", r"\pm": "±",
       r"\dagger": "†", r"\gamma": "γ", r"\alpha": "α", r"\sigma": "σ", r"\cdot": "·", r"\dots": "…",
       r"\ldots": "…", r"\mathbf{1}": "𝟏", r"\operatorname{med}": "med", r"\,": "\u2009", r"\;": " ",
       r"\text{median}": "median", r"\text{MAD}": "MAD", r"\$": "$", r"\%": "%", r"\_": "_", r"\&": "&"}


def math_runs(m, fmt):
    for k in sorted(SYM, key=len, reverse=True):
        m = m.replace(k, SYM[k])
    m = re.sub(r"\\text\{([^}]*)\}", r"\1", m).replace("'", "′")
    out, i = [], 0
    while i < len(m):
        c = m[i]
        if c in "^_" and i + 1 < len(m):
            if m[i + 1] == "{":
                j = m.index("}", i)
                arg, i = m[i + 2:j], j + 1
            else:
                arg, i = m[i + 1], i + 2
            out.append((arg, dict(fmt, sup=c == "^", sub=c == "_")))
        else:
            out.append((c, fmt)); i += 1
    return out


def group(s, i):
    """s[i] == '{': return (content, index after matching brace)."""
    d = 0
    for j in range(i, len(s)):
        d += {"{": 1, "}": -1}.get(s[j], 0) if s[j - 1:j] != "\\" else 0
        if d == 0:
            return s[i + 1:j], j + 1
    raise ValueError(s[i:i + 60])


LABELS, CITES = {}, {}


def runs(s, fmt=None):
    fmt = fmt or {}
    s = (s.replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”").replace("~", "\u00a0")
         .replace(r"\ra", "$\\rightarrow$").replace("\\\\", " ").replace("\\ ", " ").replace(r"\@", ""))
    out, i, buf = [], 0, ""

    def flush():
        nonlocal buf
        if buf:
            out.append((buf, fmt)); buf = ""
    while i < len(s):
        c = s[i]
        if c == "$":
            j = s.index("$", i + 1)
            while s[j - 1] == "\\":
                j = s.index("$", j + 1)
            flush(); out += math_runs(s[i + 1:j], fmt); i = j + 1
        elif c == "\\":
            m = re.match(r"\\([A-Za-z]+)", s[i:])
            if not m:
                buf += s[i + 1]; i += 2; continue
            cmd = m.group(1); j = i + len(m.group(0))
            if cmd in ("textbf", "emph", "texttt", "TODO", "url", "cite", "ref", "label", "textcolor", "text"):
                arg, k = group(s, j)
                flush()
                if cmd == "textbf": out += runs(arg, dict(fmt, b=True))
                elif cmd == "emph": out += runs(arg, dict(fmt, i=True))
                elif cmd == "texttt": out += runs(arg, dict(fmt, tt=True))
                elif cmd == "text": out += runs(arg, fmt)
                elif cmd == "TODO": out.append((f"[TODO: {arg}]", dict(fmt, red=True)))
                elif cmd == "url": out.append((arg, dict(fmt, url=arg)))
                elif cmd == "cite": out.append(("[" + ", ".join(str(CITES[x.strip()]) for x in arg.split(",")) + "]", fmt))
                elif cmd == "ref": out.append((LABELS[arg], fmt))
                i = k
            else:
                buf += SYM.get("\\" + cmd, ""); i = j
        elif c in "{}":
            i += 1
        else:
            buf += c; i += 1
    flush()
    return out


# ---------------------------------------------------------------- docx helpers
def add_runs(p, rs, size=None):
    for t, f in rs:
        if f.get("url"):
            hyperlink(p, t, f["url"], size); continue
        r = p.add_run(t)
        r.bold = f.get("b") or None
        r.italic = f.get("i") or None
        if f.get("tt"): r.font.name = "Consolas"; r.font.size = Pt((size or 12) - 1.5)
        elif size: r.font.size = Pt(size)
        if f.get("sup"): r.font.superscript = True
        if f.get("sub"): r.font.subscript = True
        if f.get("red"): r.font.color.rgb = RGBColor(0xC0, 0, 0)
    return p


def hyperlink(p, text, url, size=None):
    rid = p.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), rid)
    r = OxmlElement("w:r"); rp = OxmlElement("w:rPr")
    for tag, val in (("w:color", "0563C1"), ("w:u", "single")):
        e = OxmlElement(tag); e.set(qn("w:val"), val); rp.append(e)
    if size:
        e = OxmlElement("w:sz"); e.set(qn("w:val"), str(int(size * 2))); rp.append(e)
    r.append(rp); t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve"); r.append(t); h.append(r)
    p._p.append(h)


def field_par(doc, instr, style=None):
    p = doc.add_paragraph(style=style)
    fs = OxmlElement("w:fldSimple"); fs.set(qn("w:instr"), instr)
    r = OxmlElement("w:r"); t = OxmlElement("w:t"); t.text = "Right-click and choose Update Field."; r.append(t); fs.append(r)
    p._p.append(fs)
    return p


def caption(doc, kind, n, text, style):
    p = doc.add_paragraph(style=style)
    p.add_run(f"{kind} ")
    fs = OxmlElement("w:fldSimple"); fs.set(qn("w:instr"), f" SEQ {kind} \\* ARABIC ")
    r = OxmlElement("w:r"); t = OxmlElement("w:t"); t.text = str(n); r.append(t); fs.append(r); p._p.append(fs)
    p.add_run(": ")
    add_runs(p, runs(text))
    if kind == "Table":
        p.paragraph_format.keep_with_next = True
    return p


def border(cell, edges, sz):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for e in edges:
        x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), str(sz)); x.set(qn("w:color"), "000000"); b.append(x)


def table(doc, rows, widths, size):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = doc.styles["Table"]
    t.autofit = False
    tot = sum(widths)
    for ri, row in enumerate(rows):
        for ci, txt in enumerate(row):
            c = t.cell(ri, ci); c.width = Inches(TEXTW * widths[ci] / tot)
            p = c.paragraphs[0]; p.style = doc.styles["Compact"]
            p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
            rs = runs(txt.strip())
            if ri == 0: rs = [(x, dict(f, b=True)) for x, f in rs]
            add_runs(p, rs, size)
            if ri == 0: border(c, ["top", "bottom"], 8)
            if ri == len(rows) - 1: border(c, ["bottom"], 8)
    hdr = t.rows[0]._tr.get_or_add_trPr(); h = OxmlElement("w:tblHeader"); hdr.append(h)
    if len(widths) >= 10:  # wide table: thin cell padding so short headers do not wrap
        mar = OxmlElement("w:tblCellMar")
        for e in ("left", "right"):
            x = OxmlElement(f"w:{e}"); x.set(qn("w:w"), "30"); x.set(qn("w:type"), "dxa"); mar.append(x)
        t._tbl.tblPr.append(mar)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


# ---------------------------------------------------------------- pass 1: numbering of labels, cites
body = TEX[TEX.index(r"\begin{abstract}"):TEX.index(r"\end{document}")]
for n, k in enumerate(re.findall(r"\\bibitem\{([^}]+)\}", body), 1):
    CITES[k] = n
sec = [0, 0, 0]; nfig = ntab = 0; appendix = False
for m in re.finditer(r"\\(section|subsection|subsubsection|appendix|label|caption|paragraph)\b(\{[^}]*\})?", body):
    kind = m.group(1)
    if kind == "appendix": appendix = True; sec = [0, 0, 0]
    elif kind == "section": sec = [sec[0] + 1, 0, 0]
    elif kind == "subsection": sec[1] += 1; sec[2] = 0
    elif kind == "subsubsection": sec[2] += 1
    elif kind == "caption":
        env = body.rfind(r"\begin{figure}", 0, m.start()) > body.rfind(r"\begin{table}", 0, m.start())
        if env: nfig += 1; cur = f"Figure {nfig}"
        else: ntab += 1; cur = f"Table {ntab}"
    elif kind == "label":
        lab = m.group(2)[1:-1]
        if lab.startswith(("fig:", "tab:")): LABELS[lab] = cur.split()[1]
        elif lab == "app:inv": LABELS[lab] = "A"
        else:
            num = ".".join(str(x) for x in sec if x)
            LABELS[lab] = num
            if lab == "sec:c3inv": LABELS[lab] = "4.3"

# ---------------------------------------------------------------- document from the format file
doc = Document(FMT)
B = doc.element.body
kids = list(B)
sectPr = kids[-1]
# keep cover (0-14), "Table of Contents" heading + TOC sdt (15-17), "Table of Figures" heading (18); drop the rest
for e in kids[19:-1]:
    B.remove(e)
cover = [p for p in doc.paragraphs][:15]
COVER = {1: ("Pattern Recognition and Neural Networks", None), 2: ("Computer Engineering Department", None),
         4: ("Final Project:", None), 5: ("Robust Human Activity Recognition Across Unseen Devices", None),
         6: ("Team 13", None), 7: ("Prepared for:", None), 8: ("[TODO: course instructor]", "red"),
         9: ("[TODO: teaching assistant]", "red"), 10: ("Cairo University Faculty of Engineering", None),
         11: ("Prepared by:", None)}
for i, (txt, col) in COVER.items():
    p = cover[i]; r0 = p.runs[0]
    for r in p.runs[1:]: r._r.getparent().remove(r._r)
    r0.text = txt
    if col: r0.font.color.rgb = RGBColor(0xC0, 0, 0)
# members: paragraph 12 is the template line, 13 is the term
tmpl = cover[12]
members = ["Elhussien Mohamed Awad – 1220226", "[TODO: Name 2 – ID]", "[TODO: Name 3 – ID]", "[TODO: Name 4 – ID]"]
prev = tmpl
for k, name in enumerate(members):
    p = tmpl if k == 0 else None
    if p is None:
        e = copy.deepcopy(tmpl._p); prev._p.addnext(e)
        from docx.text.paragraph import Paragraph
        p = Paragraph(e, tmpl._parent)
    p.runs[0].text = name
    p.runs[0].font.color.rgb = RGBColor(0xC0, 0, 0) if name.startswith("[TODO") else None
    for r in p.runs[1:]: r._r.getparent().remove(r._r)
    prev = p
term = [p for p in doc.paragraphs if p.text.strip() == "Fall 2026"][0]
term.runs[0].text = "Fall 2026"
tof_head = [p for p in doc.paragraphs if p.text.strip() == "Table of Figures"][0]

# table of figures + list of tables
field_par(doc, ' TOC \\h \\z \\c "Figure" ', "table of figures")
h = doc.add_paragraph(); r = h.add_run("List of Tables"); r.bold = True; r.font.size = Pt(16); r.font.name = "Times New Roman"
h.paragraph_format.space_before = Pt(18)
field_par(doc, ' TOC \\h \\z \\c "Table" ', "table of figures")
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

# ---------------------------------------------------------------- pass 2: body
def strip_labels(s):
    return re.sub(r"\\label\{[^}]*\}", "", s)


def para(text, style="Body Text"):
    text = " ".join(text.split())
    if not text: return
    add_runs(doc.add_paragraph(style=style), runs(text))


def parse_table(src):
    w = re.search(r"\\begin\{(tabularx|tabular)\}(\{\\linewidth\})?", src)
    spec, end = group(src, w.end())
    spec = spec.replace("@{}", "")
    cols = re.findall(r"[lcrYX]", spec)
    inner = src[end:src.index(r"\end{" + w.group(1) + "}")]
    inner = re.sub(r"\\(toprule|midrule|bottomrule)", "", inner)
    rows = [r for r in (x.strip() for x in inner.split("\\\\")) if r]
    rows = [[c for c in re.split(r"(?<!\\)&", r)] for r in rows]
    return cols, rows


fig_n = tab_n = 0
sec = [0, 0, 0]; appendix = False
tokens = re.split(r"(\\begin\{(?:figure|table|itemize|enumerate|abstract|proposition|proof|thebibliography)\}.*?\\end\{(?:figure|table|itemize|enumerate|abstract|proposition|proof|thebibliography)\}"
                  r"|\\(?:section|subsection|subsubsection|paragraph)\{[^}]*\}(?:\\label\{[^}]*\})?|\\appendix)", body, flags=re.S)
for tok in tokens:
    if not tok or not tok.strip():
        continue
    t = tok.strip()
    m = re.match(r"\\(section|subsection|subsubsection|paragraph)\{([^}]*)\}", t)
    if t == r"\appendix":
        appendix = True; continue
    if m:
        kind, title = m.groups()
        if kind == "paragraph":
            PARA_LEAD = title; continue
        if kind == "section":
            sec = [sec[0] + 1, 0, 0]
            p = doc.add_paragraph(style="Heading 1")
            if appendix:
                p.add_run().add_break(WD_BREAK.PAGE) if False else None
                add_runs(p, runs(f"Appendix A: {title}"))
            else:
                add_runs(p, runs(f"{sec[0]}. {title}"))
        elif kind == "subsection":
            sec[1] += 1; sec[2] = 0
            add_runs(doc.add_paragraph(style="Heading 2"), runs(f"{sec[0]}.{sec[1]} {title}"))
        else:
            sec[2] += 1
            add_runs(doc.add_paragraph(style="Heading 3"), runs(f"{sec[0]}.{sec[1]}.{sec[2]} {title}"))
        continue
    if t.startswith(r"\begin{abstract}"):
        add_runs(doc.add_paragraph(style="Heading 1"), runs("Abstract"))
        for pp in t[len(r"\begin{abstract}"):-len(r"\end{abstract}")].split("\n\n"):
            para(pp)
        continue
    if t.startswith(r"\begin{figure}"):
        fig_n += 1
        g = re.search(r"\\includegraphics\[width=([\d.]+)\\linewidth\]\{([^}]+)\}", t)
        p = doc.add_paragraph(style="Captioned Figure"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(FIG / g.group(2)), width=Inches(TEXTW * float(g.group(1))))
        p.paragraph_format.keep_with_next = True
        cap, _ = group(t, t.index(r"\caption") + len(r"\caption"))
        c = caption(doc, "Figure", fig_n, strip_labels(cap), "Image Caption"); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        continue
    if t.startswith(r"\begin{table}"):
        tab_n += 1
        cap, _ = group(t, t.index(r"\caption") + len(r"\caption"))
        caption(doc, "Table", tab_n, strip_labels(cap), "Table Caption")
        cols, rows = parse_table(t)
        bad = [r for r in rows if len(r) != len(cols)]
        assert not bad, (cols, bad[:2])
        wide = {"Y": 3.0, "X": 3.0, "l": 1.6, "c": 1.0, "r": 1.0}
        widths = [wide[c] for c in cols]
        if len(cols) >= 10: widths = [2.3] + [0.9] * (len(cols) - 1)
        if tab_n == 1 and len(cols) == 3: widths = [1.6, 3.0, 2.4]
        table(doc, rows, widths, 8 if len(cols) >= 10 else 9.5)
        continue
    if t.startswith((r"\begin{itemize}", r"\begin{enumerate}")):
        num = t.startswith(r"\begin{enumerate}")
        items = re.split(r"\\item\s", t[t.index("}") + 1:t.rindex(r"\end")])[1:]
        for k, it in enumerate(items, 1):
            it = " ".join(it.split())
            if num:
                p = doc.add_paragraph(style="Compact")
                p.paragraph_format.left_indent = Inches(0.35); p.paragraph_format.first_line_indent = Inches(-0.25)
                p.add_run(f"{k}.\t")
            else:
                p = doc.add_paragraph(style="Compact")
                pPr = p._p.get_or_add_pPr(); np_ = OxmlElement("w:numPr")
                for tag, v in (("w:ilvl", "0"), ("w:numId", "1")):
                    e = OxmlElement(tag); e.set(qn("w:val"), v); np_.append(e)
                pPr.append(np_)
            add_runs(p, runs(it))
        continue
    if t.startswith(r"\begin{proposition}"):
        p = doc.add_paragraph(style="Body Text"); r = p.add_run("Proposition 1. "); r.bold = True
        add_runs(p, runs(" ".join(t[len(r"\begin{proposition}"):-len(r"\end{proposition}")].split()), {"i": True}))
        continue
    if t.startswith(r"\begin{proof}"):
        p = doc.add_paragraph(style="Body Text"); r = p.add_run("Proof. "); r.italic = True
        add_runs(p, runs(" ".join(t[len(r"\begin{proof}"):-len(r"\end{proof}")].split()) + " ∎"))
        continue
    if t.startswith(r"\begin{thebibliography}"):
        add_runs(doc.add_paragraph(style="Heading 1"), runs("References"))
        for k, it in enumerate(re.split(r"\\bibitem\{[^}]+\}", t)[1:], 1):
            it = it.replace(r"\end{thebibliography}", "")
            p = doc.add_paragraph(style="Bibliography")
            p.paragraph_format.left_indent = Inches(0.4); p.paragraph_format.first_line_indent = Inches(-0.4)
            p.add_run(f"[{k}]\t"); add_runs(p, runs(" ".join(it.split())))
        continue
    # plain text block(s); drop comments
    t = "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("%"))
    t = strip_labels(t)
    for pp in re.split(r"\n\s*\n", t):
        pp = " ".join(pp.split())
        if not pp: continue
        p = doc.add_paragraph(style="Body Text")
        if "PARA_LEAD" in globals() and PARA_LEAD:
            add_runs(p, runs(PARA_LEAD, {"b": True})); p.add_run(" "); PARA_LEAD = None
        add_runs(p, runs(pp))

# code/demo line under Deployment is in the TeX; add submission line at the end of Deployment is not needed
B.remove(sectPr); B.append(sectPr)

# drop relationships to images no longer used
xml = doc.element.xml
for rid, rel in list(doc.part.rels.items()):
    if "image" in rel.reltype and f'"{rid}"' not in xml:
        del doc.part.rels[rid]
doc.save(OUT)
print("figures", fig_n, "tables", tab_n, "labels", LABELS)
