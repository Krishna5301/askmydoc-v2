"""
Parse legislation.gov.uk CLML XML into section-level units.

Decision (Stage 1, 14 Oct 2026): native XML walk, one unit per provision
(section in the body, paragraph in a schedule). Subsection numbering is kept
in the text; amendment notes are stored as metadata, not in the text;
repealed provisions are kept but marked searchable=False; prospective
provisions are kept and flagged in_force=False.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator
from xml.etree import ElementTree as ET

NS = "{http://www.legislation.gov.uk/namespaces/legislation}"
DC = "{http://purl.org/dc/elements/1.1/}"
DCT = "{http://purl.org/dc/terms/}"
XHTML = "{http://www.w3.org/1999/xhtml}"

LICENCE = "Open Government Licence v3.0"

# Numbered levels below a section, rendered like the printed Act
LEVEL_FORMAT = {"P2": "({})", "P3": "({})", "P4": "({})", "P5": "({})", "P6": "({})"}
CONTAINERS = {"Part", "Chapter", "Pblock", "PsubBlock", "Schedule"}
INACTIVE = {"Repealed", "Dead"}


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _text_of(el: ET.Element) -> str:
    return _clean("".join(el.itertext()))


def _render(el: ET.Element, depth: int = 0) -> list[str]:
    """Render a provision subtree as indented lines, keeping (1)/(a)/(i) numbering."""
    lines: list[str] = []
    tag = el.tag.replace(NS, "")

    if tag in LEVEL_FORMAT:
        num = el.find(NS + "Pnumber")
        label = LEVEL_FORMAT[tag].format(_text_of(num)) if num is not None else ""
        body: list[str] = []
        for child in el:
            if child.tag != NS + "Pnumber":
                body.extend(_render(child, depth + 1))
        if body:
            body[0] = ("  " * depth) + label + " " + body[0].lstrip()
        return body

    if tag == "Text":
        t = _text_of(el)
        return [("  " * depth) + t] if t else []

    if tag == "BlockAmendment":
        # Quoted text inserted into ANOTHER Act - keep it, marked as a quotation
        inner = [ln for c in el for ln in _render(c, depth + 1)]
        return [("  " * depth) + "“" + _clean(" ".join(inner)) + "”"] if inner else []

    if el.tag == XHTML + "table":
        rows = []
        for tr in el.iter(XHTML + "tr"):
            cells = [_text_of(td) for td in tr if td.tag in (XHTML + "td", XHTML + "th")]
            if any(cells):
                rows.append("| " + " | ".join(cells) + " |")
        return [("  " * depth) + r for r in rows]

    if tag in ("Pnumber", "Title", "CommentaryRef"):
        return []

    for child in el:
        lines.extend(_render(child, depth))
    return lines


def _parse_doc_meta(root: ET.Element) -> dict:
    title = root.findtext(f".//{DC}title") or ""
    valid = root.findtext(f".//{DCT}valid")
    uri = root.get("DocumentURI", "")
    return {"act_title": _clean(title), "valid_date": valid, "act_uri": uri}


def _commentaries(root: ET.Element) -> dict[str, dict]:
    out = {}
    box = root.find(NS + "Commentaries")
    if box is None:
        return out
    for c in box:
        out[c.get("id")] = {"type": c.get("Type"), "text": _text_of(c)[:500]}
    return out


def _short_ref(p1_id: str) -> str:
    """section-75 -> s.75 ; schedule-1-paragraph-3 -> Sch.1 para.3"""
    m = re.fullmatch(r"section-(\w+)", p1_id)
    if m:
        return f"s.{m.group(1)}"
    m = re.fullmatch(r"schedule-(\w+)-paragraph-(\w+)", p1_id)
    if m:
        return f"Sch.{m.group(1)} para.{m.group(2)}"
    m = re.fullmatch(r"schedule-(\w+)-part-(\w+)-paragraph-(\w+)", p1_id)
    if m:
        return f"Sch.{m.group(1)} Pt.{m.group(2)} para.{m.group(3)}"
    return p1_id


def parse_act(path: Path, doc_id: str, version: str) -> Iterator[dict]:
    root = ET.parse(path).getroot()
    meta = _parse_doc_meta(root)
    notes = _commentaries(root)
    parent_of = {c: p for p in root.iter() for c in p}

    def inside_block_amendment(el: ET.Element) -> bool:
        p = parent_of.get(el)
        while p is not None:
            if p.tag == NS + "BlockAmendment":
                return True
            p = parent_of.get(p)
        return False

    for p1 in root.iter(NS + "P1"):
        p1_id = p1.get("id")
        if not p1_id or inside_block_amendment(p1):
            continue  # provisions quoted inside amendments to other Acts

        group = parent_of.get(p1)
        group = group if group is not None and group.tag == NS + "P1group" else None

        # Heading path and inherited status/dates from ancestors
        heading_path: list[str] = []
        status = p1.get("Status") or (group.get("Status") if group is not None else None)
        start = p1.get("RestrictStartDate") or (group.get("RestrictStartDate") if group is not None else None)
        end = p1.get("RestrictEndDate") or (group.get("RestrictEndDate") if group is not None else None)
        a = parent_of.get(p1)
        while a is not None and a is not root:
            tag = a.tag.replace(NS, "")
            if tag in CONTAINERS:
                num_el = a.find(NS + "Number")
                ttl = a.find(NS + "Title")
                if ttl is None:
                    ttl = a.find(f"{NS}TitleBlock/{NS}Title")
                num = _text_of(num_el) if num_el is not None else ""
                label = " ".join(x for x in [num, _text_of(ttl) if ttl is not None else ""] if x)
                if label:
                    heading_path.append(label)
                status = status or a.get("Status")
                start = start or a.get("RestrictStartDate")
            a = parent_of.get(a)
        heading_path.reverse()
        status = status or "in force"

        title_el = group.find(NS + "Title") if group is not None else None
        title = _text_of(title_el) if title_el is not None else ""
        num = p1.find(NS + "Pnumber")
        number = _text_of(num) if num is not None else ""

        body_lines = []
        for child in p1:
            if child.tag != NS + "Pnumber":
                body_lines.extend(_render(child))
        text = "\n".join(l for l in body_lines if l.strip())

        refs = {r.get("Ref") for r in p1.iter(NS + "CommentaryRef")}
        if group is not None:
            refs |= {r.get("Ref") for r in group.iter(NS + "CommentaryRef") if parent_of.get(r) is not None}
        amendments = [notes[r] for r in sorted(refs) if r in notes]

        cites = sorted({c.get("URI", "") for c in p1.iter(NS + "Citation") if c.get("URI")}
                       | {c.get("URI", "") for c in p1.iter(NS + "CitationSubRef") if c.get("URI")})

        ref = _short_ref(p1_id)
        text_omitted = re.sub(r"[.\s…]", "", text) == ""
        is_repealed = status in INACTIVE or text_omitted
        if text_omitted and status not in INACTIVE:
            status = "Repealed (text omitted)" if status != "Prospective" else "Prospective (no text)"
        # Provision whose in-force period has ended before the version date
        expired = bool(end and meta["valid_date"] and version == "current" and end <= meta["valid_date"])
        if expired and not is_repealed:
            status = f"Expired {end}"
        header = f"{meta['act_title']} {ref}" + (f" - {title}" if title else "")

        yield {
            "unit_id": f"{doc_id}:{version}:{p1_id}",
            "doc_id": doc_id,
            "doc_type": "statute",
            "source": "legislation.gov.uk",
            "title": meta["act_title"],
            "ref": ref,
            "section_number": number,
            "section_title": title,
            "heading_path": [meta["act_title"]] + heading_path + [f"{ref} {title}".strip()],
            "version": version,
            "valid_date": meta["valid_date"] if version == "current" else None,
            "in_force_from": start,
            "in_force_to": end,
            "status": status,
            "in_force": not status.startswith("Prospective") and not is_repealed and not expired,
            "searchable": not is_repealed and not expired,
            "amendment_notes": amendments,
            "cites": cites[:50],
            "url": p1.get("DocumentURI", meta["act_uri"]),
            "licence": LICENCE,
            "text": f"{header}\n{text}" if text else header,
        }
