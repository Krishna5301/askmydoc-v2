"""
parse_corpus.py - Stage 1: raw corpus -> data/processed/

Outputs:
  data/processed/units.jsonl        one record per document unit (text + metadata)
  data/processed/cuad_labels.jsonl  CUAD expert clause labels (gold for evaluation)
  data/processed/parse_report.json  counts and quality checks

Run from v2/:  python scripts/parse_corpus.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parsing.cuad import parse_cuad  # noqa: E402
from parsing.hmrc import parse_manual  # noqa: E402
from parsing.legislation import parse_act  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    units_path = OUT / "units.jsonl"
    report: dict = {"by_doc_type": {}, "by_doc": {}, "checks": {}}
    counts = Counter()
    searchable = Counter()
    words = Counter()
    seen_ids: set[str] = set()
    dupes = 0

    with open(units_path, "w", encoding="utf-8") as out:
        def emit(u: dict) -> None:
            nonlocal dupes
            if u["unit_id"] in seen_ids:
                dupes += 1
                u["unit_id"] += f"#{dupes}"
            seen_ids.add(u["unit_id"])
            out.write(json.dumps(u, ensure_ascii=False) + "\n")
            key = f"{u['doc_id']}:{u.get('version')}"
            counts[key] += 1
            searchable[key] += int(u["searchable"])
            words[key] += len(u["text"].split())

        for act_dir in sorted((RAW / "legislation").iterdir()):
            for version in ("current", "enacted"):
                f = act_dir / f"{version}.xml"
                if f.exists():
                    for u in parse_act(f, f"leg:{act_dir.name}", version):
                        emit(u)

        for manual_dir in sorted((RAW / "hmrc_manuals").iterdir()):
            if manual_dir.is_dir():
                for u in parse_manual(manual_dir):
                    emit(u)

        cuad_units, labels = parse_cuad(RAW / "cuad")
        for u in cuad_units:
            emit(u)

    with open(OUT / "cuad_labels.jsonl", "w", encoding="utf-8") as f:
        for l in labels:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")

    for k in sorted(counts):
        report["by_doc"][k] = {"units": counts[k], "searchable": searchable[k], "words": words[k]}
    report["checks"] = {
        "total_units": sum(counts.values()),
        "total_searchable": sum(searchable.values()),
        "duplicate_unit_ids_renamed": dupes,
        "cuad_labels": len(labels),
        "cuad_labels_answerable": sum(l["answerable"] for l in labels),
    }
    (OUT / "parse_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["checks"], indent=2))
    for k, v in report["by_doc"].items():
        print(f"{k:60s} units={v['units']:5d} searchable={v['searchable']:5d} words={v['words']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
