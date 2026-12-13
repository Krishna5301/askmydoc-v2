"""
Parse saved GOV.UK HMRC manual pages into units.

Decision (Stage 1, 14 Oct 2026): HTML -> Markdown (keeps headings and tables),
boilerplate stripped, machine IDs (page code, URL, parent/children, links)
stored as metadata. Contents pages are navigation metadata, not searchable.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from bs4 import BeautifulSoup
from markdownify import markdownify

LICENCE = "Open Government Licence v3.0"
MANUAL_TITLES = {
    "debt-management-and-banking": "Debt Management and Banking Manual",
    "savings-and-investment-manual": "Savings and Investment Manual",
}
CODE_RE = re.compile(r"\b([A-Z]{2,6}\d{3,7}[A-Z]?)\b")
MIN_SEARCHABLE_WORDS = 20


def _page_code_and_title(h1: str) -> tuple[str, str]:
    h1 = re.sub(r"\s+", " ", h1).strip()
    m = re.match(r"([A-Z]{2,6}\d{3,7}[A-Z]?)\s*-\s*(.*)", h1)
    return (m.group(1), m.group(2)) if m else ("", h1)


def parse_manual(folder: Path) -> Iterator[dict]:
    manual = folder.name
    manual_title = MANUAL_TITLES.get(manual, manual)
    pages = []
    children_of: dict[str, list[dict]] = {}

    for f in sorted(folder.glob("*.html")):
        soup = BeautifulSoup(f.read_text(encoding="utf-8"), "html.parser")
        h1 = soup.find("h1")
        code, title = _page_code_and_title(h1.get_text(" ", strip=True) if h1 else "")
        if f.stem == "_index":
            code, title = manual_title, manual_title

        body = soup.find("div", class_="gem-c-govspeak")
        if body is not None:
            for junk in body.select("p.call-to-action"):  # archiving banner
                junk.decompose()
            links = sorted({m.group(1) for a in body.find_all("a")
                            for m in [CODE_RE.search(a.get_text())] if m})
            md = markdownify(str(body), heading_style="ATX", bullets="-")
            md = re.sub(r"[ \t]+\n", "\n", md)                      # trailing-space line breaks
            md = re.sub(r"^(#+)\s*\*\*(.+?)\*\*\s*$", r"\1 \2", md, flags=re.M)  # bold inside headings
            md = re.sub(r"\n{3,}", "\n\n", md).strip()
        else:
            links, md = [], ""

        kids = []
        for li in soup.select("ol.section-list li"):
            cid = li.select_one(".subsection-id")
            ctt = li.select_one(".subsection-title-text")
            if cid:
                kids.append({"ref": cid.get_text(strip=True),
                             "title": ctt.get_text(" ", strip=True) if ctt else ""})
        if kids:
            children_of[code] = kids

        pages.append({"file": f, "code": code, "title": title, "md": md,
                      "links": links, "children": kids})

    parent_of = {k["ref"]: p for p, ks in children_of.items() for k in ks}
    title_of = {p["code"]: p["title"] for p in pages}
    title_of.update({k["ref"]: k["title"] for ks in children_of.values() for k in ks
                     if k["ref"] not in title_of})

    for p in pages:
        words = len(re.sub(r"[#|*\-\[\]()]", " ", p["md"]).split())
        is_contents = bool(p["children"]) and words < MIN_SEARCHABLE_WORDS
        slug = p["file"].stem
        url = (f"https://www.gov.uk/hmrc-internal-manuals/{manual}"
               + ("" if slug == "_index" else f"/{slug}"))
        parent = parent_of.get(p["code"])
        path = [manual_title]
        node = parent
        chain = []
        while node and node not in chain and node != manual_title:
            chain.append(node)
            node = parent_of.get(node)
        path += [f"{c} {title_of.get(c, '')}".strip() for c in reversed(chain)]
        if slug != "_index":
            path.append(f"{p['code']} {p['title']}".strip())

        header = manual_title if slug == "_index" else f"{manual_title} - {p['code']}: {p['title']}"
        yield {
            "unit_id": f"hmrc:{manual}:{slug}",
            "doc_id": f"hmrc:{manual}",
            "doc_type": "guidance",
            "source": "GOV.UK HMRC internal manual",
            "title": manual_title,
            "ref": p["code"],
            "section_title": p["title"],
            "heading_path": path,
            "version": "current",
            "page_kind": "contents" if is_contents else "content",
            "searchable": (not is_contents) and words >= MIN_SEARCHABLE_WORDS,
            "parent_ref": parent,
            "children_refs": [k["ref"] for k in p["children"]],
            "links_to": [l for l in p["links"] if l != p["code"]],
            "word_count": words,
            "url": url,
            "licence": LICENCE,
            "text": f"{header}\n\n{p['md']}" if p["md"] else header,
        }
