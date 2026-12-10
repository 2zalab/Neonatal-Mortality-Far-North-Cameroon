"""Minimal tracked-changes (redline) engine for WordprocessingML.

Edits are written as genuine Word revisions (<w:ins>/<w:del>), so the marked
manuscript opens in Word with Track Changes, and `accept_all` produces the
clean manuscript from exactly the same edits.
"""
from __future__ import annotations

import copy
import difflib
import re

from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
PIC = "http://schemas.openxmlformats.org/drawingml/2006/picture"
NS = {"w": W, "r": R, "a": A, "wp": WP, "pic": PIC}


def q(tag):
    p, t = tag.split(":")
    return "{%s}%s" % (NS[p], t)


TAG = re.compile(r"<(/?)(b|i|sup|sub)>")


def parse_markup(s):
    """'a <b>bold</b> <sup>2</sup>' -> (plain, [fmt per char])"""
    plain, fmts, state = [], [], set()
    pos = 0
    for m in TAG.finditer(s):
        for ch in s[pos:m.start()]:
            plain.append(ch); fmts.append(frozenset(state))
        if m.group(1):
            state.discard(m.group(2))
        else:
            state.add(m.group(2))
        pos = m.end()
    for ch in s[pos:]:
        plain.append(ch); fmts.append(frozenset(state))
    return "".join(plain), fmts


class Doc:
    def __init__(self, path, author="Isaac Touza", date="2026-11-05T09:00:00Z"):
        self.path = path
        self.tree = etree.parse(path)
        self.root = self.tree.getroot()
        self.body = self.root.find(q("w:body"))
        self.author, self.date = author, date
        self._id = 9000

    # ------------------------------------------------------------ utilities
    def nid(self):
        self._id += 1
        return str(self._id)

    def mark(self, tag):
        el = etree.Element(q(tag))
        el.set(q("w:id"), self.nid()); el.set(q("w:author"), self.author); el.set(q("w:date"), self.date)
        return el

    @staticmethod
    def text(p):
        out = []
        for el in p.iter(q("w:t"), q("w:tab"), q("w:delText")):
            if el.tag == q("w:t"):
                out.append(el.text or "")
            elif el.tag == q("w:tab"):
                out.append("\t")
        return "".join(out)

    def paragraphs(self):
        return list(self.body.iter(q("w:p")))

    def find(self, needle, start=False, nth=None):
        hits = [p for p in self.paragraphs()
                if (self.text(p).strip().startswith(needle) if start else needle in self.text(p))]
        if nth is not None:
            return hits[nth]
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} paragraphs match {needle!r}")
        return hits[0]

    # --------------------------------------------------- run construction
    @staticmethod
    def _rpr_with(base, fmt):
        rpr = copy.deepcopy(base) if base is not None else etree.Element(q("w:rPr"))
        for t in ("w:b", "w:bCs", "w:i", "w:iCs", "w:vertAlign"):
            for e in rpr.findall(q(t)):
                rpr.remove(e)
        if fmt is None:
            return rpr
        order = ["w:rStyle", "w:rFonts", "w:b", "w:bCs", "w:i", "w:iCs"]
        def insert(tag, val=None):
            el = etree.Element(q(tag))
            if val:
                el.set(q("w:val"), val)
            # schema order: rStyle, rFonts, b, bCs, i, iCs, ... vertAlign late
            if tag == "w:vertAlign":
                after = [c for c in rpr if c.tag in (q("w:lang"), q("w:eastAsianLayout"), q("w:specVanish"), q("w:oMath"))]
                if after:
                    after[0].addprevious(el)
                else:
                    rpr.append(el)
                return
            idx = 0
            for i, c in enumerate(rpr):
                if c.tag in [q(o) for o in order[:order.index(tag)]]:
                    idx = i + 1
            rpr.insert(idx, el)
        if "b" in fmt:
            insert("w:b"); insert("w:bCs")
        if "i" in fmt:
            insert("w:i"); insert("w:iCs")
        if "sup" in fmt:
            insert("w:vertAlign", "superscript")
        if "sub" in fmt:
            insert("w:vertAlign", "subscript")
        return rpr

    @staticmethod
    def _run(rpr, text, deleted=False):
        r = etree.Element(q("w:r"))
        if rpr is not None and len(rpr):
            r.append(copy.deepcopy(rpr))
        parts = text.split("\t")
        for i, part in enumerate(parts):
            if i:
                etree.SubElement(r, q("w:tab"))
            if part:
                t = etree.SubElement(r, q("w:delText" if deleted else "w:t"))
                t.text = part
                t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        return r

    def _group_runs(self, chars, deleted=False):
        """chars: list of (ch, rpr_element) -> list of runs grouped by rPr."""
        runs, buf, cur = [], [], None
        def key(r):
            return etree.tostring(r) if r is not None else b""
        for ch, rpr in chars:
            if buf and key(rpr) != key(cur):
                runs.append(self._run(cur, "".join(buf), deleted)); buf = []
            cur = rpr; buf.append(ch)
        if buf:
            runs.append(self._run(cur, "".join(buf), deleted))
        return runs

    # ----------------------------------------------------- paragraph edit
    EDITABLE_SKIP = {"w:pPr", "w:proofErr", "w:bookmarkStart", "w:bookmarkEnd"}

    def _chars(self, p):
        chars, runs = [], []
        for child in p:
            tag = etree.QName(child).localname
            if "w:" + tag in self.EDITABLE_SKIP:
                continue
            if child.tag == q("w:hyperlink"):
                raise ValueError("hyperlink in paragraph; edit manually")
            if child.tag != q("w:r"):
                raise ValueError(f"non-run element {tag} in paragraph: {self.text(p)[:60]}")
            if child.find(q("w:drawing")) is not None:
                raise ValueError("drawing in paragraph")
            rpr = child.find(q("w:rPr"))
            for el in child:
                if el.tag == q("w:t"):
                    chars += [(c, rpr) for c in (el.text or "")]
                elif el.tag == q("w:tab"):
                    chars.append(("\t", rpr))
                elif el.tag in (q("w:br"), q("w:lastRenderedPageBreak"), q("w:rPr")):
                    pass
                else:
                    raise ValueError("unsupported run child " + el.tag)
            runs.append(child)
        return chars, runs

    @staticmethod
    def _tok(s):
        return re.findall(r"[^\W\d_]+|\d+|_+|\s+|[^\w\s]", s)

    def edit(self, p, new, default_rpr=None):
        """Word-level tracked diff between the paragraph's text and `new`
        (which may contain <b>, <i>, <sup>, <sub> tags for inserted text)."""
        chars, runs = self._chars(p)
        old = "".join(c for c, _ in chars)
        newplain, nfmt = parse_markup(new)
        if old == newplain:
            return p
        a, b = self._tok(old), self._tok(newplain)
        aoff = [0]
        for t in a:
            aoff.append(aoff[-1] + len(t))
        boff = [0]
        for t in b:
            boff.append(boff[-1] + len(t))
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        out = []
        base_rpr = default_rpr if default_rpr is not None else (chars[0][1] if chars else None)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            oc = chars[aoff[i1]:aoff[i2]]
            if op == "equal":
                out += self._group_runs(oc)
                continue
            if op in ("delete", "replace"):
                d = self.mark("w:del")
                for r in self._group_runs(oc, deleted=True):
                    d.append(r)
                out.append(d)
            if op in ("insert", "replace"):
                ref = chars[aoff[i1] - 1][1] if aoff[i1] > 0 else (chars[0][1] if chars else base_rpr)
                if oc:
                    ref = oc[0][1]
                ins = self.mark("w:ins")
                seg = [(newplain[k], self._rpr_with(ref, nfmt[k]) if nfmt[k] else self._rpr_with(ref, frozenset(self._fmt_of(ref)))) for k in range(boff[j1], boff[j2])]
                for r in self._group_runs(seg):
                    ins.append(r)
                out.append(ins)
        anchor = runs[0] if runs else None
        for r in runs[1:]:
            p.remove(r)
        if anchor is not None:
            for el in out:
                anchor.addprevious(el)
            p.remove(anchor)
        else:
            for el in out:
                p.append(el)
        return p

    @staticmethod
    def _fmt_of(rpr):
        f = set()
        if rpr is None:
            return f
        if rpr.find(q("w:b")) is not None and rpr.find(q("w:b")).get(q("w:val")) not in ("0", "false"):
            f.add("b")
        if rpr.find(q("w:i")) is not None and rpr.find(q("w:i")).get(q("w:val")) not in ("0", "false"):
            f.add("i")
        va = rpr.find(q("w:vertAlign"))
        if va is not None:
            f.add({"superscript": "sup", "subscript": "sub"}.get(va.get(q("w:val")), ""))
        return f

    # --------------------------------------------- paragraph-level changes
    def _mark_para(self, p, kind):
        ppr = p.find(q("w:pPr"))
        if ppr is None:
            ppr = etree.SubElement(p, q("w:pPr")); p.insert(0, ppr)
        rpr = ppr.find(q("w:rPr"))
        if rpr is None:
            rpr = etree.Element(q("w:rPr"))
            sect = ppr.find(q("w:sectPr")); chg = ppr.find(q("w:pPrChange"))
            (sect if sect is not None else chg).addprevious(rpr) if (sect is not None or chg is not None) else ppr.append(rpr)
        rpr.insert(0, self.mark(kind))

    def delete_para(self, p):
        for child in list(p):
            if child.tag == q("w:r"):
                for t in child.iter(q("w:t")):
                    t.tag = q("w:delText")
                d = self.mark("w:del"); child.addprevious(d); d.append(child)
            elif child.tag == q("w:hyperlink"):
                for r in child.findall(q("w:r")):
                    for t in r.iter(q("w:t")):
                        t.tag = q("w:delText")
                    d = self.mark("w:del"); r.addprevious(d); d.append(r)
            elif child.tag == "{http://schemas.openxmlformats.org/officeDocument/2006/math}oMathPara" or \
                    child.tag == "{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath":
                raise ValueError("cannot delete math paragraph")
        self._mark_para(p, "w:del")

    def new_para(self, template, text, keep_ppr=True, rpr_from=None, strip_numbering=False, style_override=None):
        """Create an inserted paragraph modelled on `template`."""
        p = etree.Element(q("w:p"))
        tppr = template.find(q("w:pPr"))
        if keep_ppr and tppr is not None:
            ppr = copy.deepcopy(tppr)
            for e in ppr.findall(q("w:sectPr")) + ppr.findall(q("w:pPrChange")):
                ppr.remove(e)
            for rp in ppr.findall(q("w:rPr")):
                for e in rp.findall(q("w:ins")) + rp.findall(q("w:del")):
                    rp.remove(e)
            if strip_numbering:
                for e in ppr.findall(q("w:numPr")):
                    ppr.remove(e)
            if style_override:
                style_override(ppr)
            p.append(ppr)
        base = rpr_from
        if base is None:
            r0 = template.find(".//" + q("w:r"))
            base = r0.find(q("w:rPr")) if r0 is not None else None
        plain, fmts = parse_markup(text)
        ins = self.mark("w:ins")
        seg = [(plain[k], self._rpr_with(base, fmts[k])) for k in range(len(plain))]
        for r in self._group_runs(seg):
            ins.append(r)
        p.append(ins)
        self._mark_para(p, "w:ins")
        return p

    def insert_after(self, ref, el_or_list):
        els = el_or_list if isinstance(el_or_list, list) else [el_or_list]
        for el in els:
            ref.addnext(el); ref = el
        return ref

    # ------------------------------------------------------------- tables
    def delete_table(self, tbl):
        for tr in tbl.findall(q("w:tr")):
            trpr = tr.find(q("w:trPr"))
            if trpr is None:
                trpr = etree.Element(q("w:trPr"))
                tblpex = tr.find(q("w:tblPrEx"))
                (tblpex.addnext(trpr) if tblpex is not None else tr.insert(0, trpr))
            trpr.append(self.mark("w:del"))
            for p in tr.iter(q("w:p")):
                self.delete_para(p)

    def new_table(self, template_tbl, rows, widths, header_rows=1, font_rpr=None, bold_first_col=False, align=None):
        """rows: list of list of str (markup allowed). widths in dxa."""
        tbl = etree.Element(q("w:tbl"))
        tblpr = copy.deepcopy(template_tbl.find(q("w:tblPr")))
        for e in tblpr.findall(q("w:tblW")):
            e.set(q("w:w"), str(sum(widths))); e.set(q("w:type"), "dxa")
        lay = tblpr.find(q("w:tblLayout"))
        tbl.append(tblpr)
        grid = etree.SubElement(tbl, q("w:tblGrid"))
        for wd in widths:
            g = etree.SubElement(grid, q("w:gridCol")); g.set(q("w:w"), str(wd))
        tmpl_p = template_tbl.find(".//" + q("w:p"))
        tmpl_r = template_tbl.find(".//" + q("w:r"))
        base_rpr = font_rpr if font_rpr is not None else (tmpl_r.find(q("w:rPr")) if tmpl_r is not None else None)
        for ri, row in enumerate(rows):
            tr = etree.SubElement(tbl, q("w:tr"))
            trpr = etree.SubElement(tr, q("w:trPr"))
            if ri < header_rows:
                etree.SubElement(trpr, q("w:tblHeader"))
            trpr.append(self.mark("w:ins"))
            for ci, cell in enumerate(row):
                tc = etree.SubElement(tr, q("w:tc"))
                tcpr = etree.SubElement(tc, q("w:tcPr"))
                tw = etree.SubElement(tcpr, q("w:tcW")); tw.set(q("w:w"), str(widths[ci])); tw.set(q("w:type"), "dxa")
                sides = (["top", "bottom"] if ri == 0 and header_rows else []) + \
                        (["bottom"] if (ri == header_rows - 1 and ri != 0) or ri == len(rows) - 1 else [])
                if sides:
                    bd = etree.SubElement(tcpr, q("w:tcBorders"))
                    for sd in ("top", "bottom"):
                        if sd in sides:
                            e = etree.SubElement(bd, q("w:" + sd)); e.set(q("w:val"), "single"); e.set(q("w:sz"), "4"); e.set(q("w:space"), "0"); e.set(q("w:color"), "auto")
                va = etree.SubElement(tcpr, q("w:vAlign")); va.set(q("w:val"), "center")
                txt = cell if (ri >= header_rows and not (bold_first_col and ci == 0)) else f"<b>{cell}</b>"
                for line in txt.split("\n"):
                    p = self.new_para(tmpl_p, line, rpr_from=base_rpr)
                    ppr = p.find(q("w:pPr"))
                    jc = ppr.find(q("w:jc"))
                    if jc is not None:
                        ppr.remove(jc)
                    if align and align[ci] != "left":
                        jc = etree.Element(q("w:jc")); jc.set(q("w:val"), align[ci])
                        r = ppr.find(q("w:rPr")); r.addprevious(jc)
                    tc.append(p)
        return tbl

    # ------------------------------------------------------------- images
    def replace_image(self, p, new_rid, cx_emu, cy_emu, new_docpr_id):
        r_old = [r for r in p.findall(q("w:r")) if r.find(".//" + q("w:drawing")) is not None][0]
        r_new = copy.deepcopy(r_old)
        for blip in r_new.iter(q("a:blip")):
            blip.set(q("r:embed"), new_rid)
        for ext in r_new.iter(q("wp:extent")):
            ext.set("cx", str(cx_emu)); ext.set("cy", str(cy_emu))
        for ext in r_new.iter(q("a:ext")):
            if ext.get("cx"):
                ext.set("cx", str(cx_emu)); ext.set("cy", str(cy_emu))
        for dp in r_new.iter(q("wp:docPr")):
            dp.set("id", str(new_docpr_id)); dp.set("name", f"Picture {new_docpr_id}")
        for c in r_new.iter("{%s}cNvPr" % PIC):
            c.set("id", "0"); c.set("name", f"fig{new_docpr_id}.png")
        d = self.mark("w:del"); r_old.addprevious(d); d.append(r_old)
        i = self.mark("w:ins"); d.addnext(i); i.append(r_new)
        return p

    def new_image_para(self, template_p, rid, cx, cy, docpr_id):
        p = copy.deepcopy(template_p)
        r = [r for r in p.findall(q("w:r")) if r.find(".//" + q("w:drawing")) is not None][0]
        for c in list(p):
            if c.tag != q("w:pPr") and c is not r:
                p.remove(c)
        for blip in r.iter(q("a:blip")):
            blip.set(q("r:embed"), rid)
        for ext in r.iter(q("wp:extent")):
            ext.set("cx", str(cx)); ext.set("cy", str(cy))
        for ext in r.iter(q("a:ext")):
            if ext.get("cx"):
                ext.set("cx", str(cx)); ext.set("cy", str(cy))
        for dp in r.iter(q("wp:docPr")):
            dp.set("id", str(docpr_id)); dp.set("name", f"Picture {docpr_id}")
        ins = self.mark("w:ins"); r.addprevious(ins); ins.append(r)
        ppr = p.find(q("w:pPr"))
        if ppr is not None:
            for e in ppr.findall(q("w:rPr")):
                ppr.remove(e)
        self._mark_para(p, "w:ins")
        return p

    def replace(self, p, new):
        """Delete all text of p and insert `new` (for rewritten paragraphs)."""
        chars, runs = self._chars(p)
        base = chars[0][1] if chars else None
        d = self.mark("w:del")
        for rr in self._group_runs(chars, deleted=True):
            d.append(rr)
        plain, fmts = parse_markup(new)
        ins = self.mark("w:ins")
        for rr in self._group_runs([(plain[k], self._rpr_with(base, fmts[k])) for k in range(len(plain))]):
            ins.append(rr)
        anchor = runs[0] if runs else None
        if anchor is not None:
            anchor.addprevious(d); anchor.addprevious(ins)
            for rr in runs:
                p.remove(rr)
        else:
            p.append(d); p.append(ins)
        return p

    def save(self, path=None):
        self.tree.write(path or self.path, xml_declaration=True, encoding="UTF-8", standalone=True)


# ---------------------------------------------------------------- accept all
def accept_all(xml_in, xml_out):
    tree = etree.parse(xml_in)
    root = tree.getroot()
    # rows
    for tr in list(root.iter(q("w:tr"))):
        trpr = tr.find(q("w:trPr"))
        if trpr is not None and trpr.find(q("w:del")) is not None:
            tr.getparent().remove(tr)
        elif trpr is not None:
            for e in trpr.findall(q("w:ins")):
                trpr.remove(e)
    for tbl in list(root.iter(q("w:tbl"))):
        if tbl.find(q("w:tr")) is None:
            tbl.getparent().remove(tbl)
    # deleted content
    for d in list(root.iter(q("w:del"))):
        par = d.getparent()
        if par is not None and par.tag == q("w:rPr"):
            continue
        par.remove(d)
    for i in list(root.iter(q("w:ins"))):
        par = i.getparent()
        if par.tag in (q("w:rPr"), q("w:trPr")):
            par.remove(i); continue
        idx = par.index(i)
        for c in list(i):
            par.insert(idx, c); idx += 1
        par.remove(i)
    # paragraph marks
    for p in list(root.iter(q("w:p"))):
        ppr = p.find(q("w:pPr"))
        rpr = ppr.find(q("w:rPr")) if ppr is not None else None
        if rpr is None:
            continue
        for e in rpr.findall(q("w:ins")):
            rpr.remove(e)
        dm = rpr.find(q("w:del"))
        if dm is not None:
            rpr.remove(dm)
            content = [c for c in p if c.tag != q("w:pPr")]
            nxt = p.getnext()
            if content and nxt is not None and nxt.tag == q("w:p"):
                nppr = nxt.find(q("w:pPr"))
                pos = 1 if nppr is not None else 0
                for c in content:
                    nxt.insert(pos, c); pos += 1
            p.getparent().remove(p)
    tree.write(xml_out, xml_declaration=True, encoding="UTF-8", standalone=True)
