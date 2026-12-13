"""
Load CUAD v1 contracts as-is, plus expert clause labels as gold data.

Decision (Stage 1, 14 Oct 2026): use full_contract_txt unchanged - it is
byte-identical to the SQuAD JSON 'context', so label character offsets stay
valid for retrieval evaluation (Recall@k / MRR). No PDF parsing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

LICENCE = "CC BY 4.0"
CATEGORY_RE = re.compile(r'related to "([^"]+)"')


def _agreement_type(name: str) -> str:
    """Last '... Agreement' phrase in the file name, e.g. 'Distributor Agreement'."""
    pattern = r"([A-Za-z][A-Za-z ,&'\-]*?(?:AGREEMENT|CONTRACT))"
    tail = re.split(r"[_]|-EX-[\d.]+-|EX-[\d.]+", name)[-1]
    m = None
    for text in (tail, name):
        for m in re.finditer(pattern, text, re.I):
            pass
        if m is not None:
            break
    if m is None:
        return "Other"
    t = re.sub(r"\s+", " ", m.group(1)).strip(" -,").title()
    return t.replace("'S", "'s")


def parse_cuad(root: Path) -> tuple[Iterator[dict], list[dict]]:
    base = root / "CUAD_v1"
    data = json.loads((base / "CUAD_v1.json").read_text(encoding="utf-8"))

    labels: list[dict] = []
    contexts: dict[str, str] = {}
    for doc in data["data"]:
        name = doc["title"]
        for para in doc["paragraphs"]:
            contexts[name] = para["context"]
            for qa in para["qas"]:
                m = CATEGORY_RE.search(qa["question"])
                category = m.group(1) if m else qa["id"].split("__")[-1]
                answers = qa.get("answers") or []
                labels.append({
                    "doc_id": f"cuad:{name}",
                    "qa_id": qa["id"],
                    "category": category,
                    "question": qa["question"],
                    "answerable": bool(answers) and not qa.get("is_impossible", False),
                    "spans": [{"text": a["text"], "char_start": a["answer_start"],
                               "char_end": a["answer_start"] + len(a["text"])}
                              for a in answers],
                })

    def units() -> Iterator[dict]:
        for txt in sorted((base / "full_contract_txt").glob("*.txt")):
            name = txt.stem
            text = txt.read_text(encoding="utf-8", errors="strict")
            if name in contexts and contexts[name] != text:
                raise ValueError(f"TXT differs from JSON context: {name}")
            yield {
                "unit_id": f"cuad:{name}",
                "doc_id": f"cuad:{name}",
                "doc_type": "contract",
                "source": "CUAD v1 (The Atticus Project)",
                "title": name,
                "ref": name,
                "agreement_type": _agreement_type(name),
                "heading_path": ["CUAD contracts", _agreement_type(name), name],
                "version": "as filed",
                "searchable": True,
                "char_start": 0,
                "char_end": len(text),
                "word_count": len(text.split()),
                "url": "https://doi.org/10.5281/zenodo.4595826",
                "licence": LICENCE,
                "text": text,
            }

    return units(), labels
