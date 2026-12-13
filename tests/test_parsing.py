"""Stage 1 parsing checks. Run from v2/: pytest -q  (needs data/processed from parse_corpus.py)"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UNITS = ROOT / "data" / "processed" / "units.jsonl"
LABELS = ROOT / "data" / "processed" / "cuad_labels.jsonl"
pytestmark = pytest.mark.skipif(not UNITS.exists(), reason="run scripts/parse_corpus.py first")


@pytest.fixture(scope="module")
def units():
    return {u["unit_id"]: u for u in map(json.loads, UNITS.open(encoding="utf-8"))}


def test_unit_ids_unique(units):
    assert len(units) == sum(1 for _ in UNITS.open(encoding="utf-8"))


def test_s75_structure_and_metadata(units):
    u = units["leg:consumer_credit_act_1974:current:section-75"]
    assert u["ref"] == "s.75" and u["searchable"] and u["in_force"]
    assert "(1) If the debtor" in u["text"] and "jointly and severally liable" in u["text"]
    assert u["url"].endswith("/ukpga/1974/39/section/75")
    assert any("Part VI" in h for h in u["heading_path"])


def test_enacted_version_exists(units):
    assert units["leg:consumer_credit_act_1974:enacted:section-75"]["version"] == "enacted"


def test_repealed_not_searchable(units):
    u = units["leg:consumer_credit_act_1974:current:section-1"]
    assert not u["searchable"] and u["status"].startswith("Repealed")


def test_hmrc_banner_removed_and_ids(units):
    u = units["hmrc:savings-and-investment-manual:saim9010"]
    assert u["parent_ref"] == "SAIM9000" and u["searchable"]
    assert "SAIM9020" in u["links_to"]
    hmrc = [x for x in units.values() if x["doc_type"] == "guidance"]
    assert not any("being considered for archiving" in x["text"] for x in hmrc)


def test_contents_pages_not_searchable(units):
    u = units["hmrc:debt-management-and-banking:dmbm101000"]
    assert u["page_kind"] == "contents" and not u["searchable"] and u["children_refs"]


def test_cuad_label_offsets_align(units):
    checked = 0
    for line in LABELS.open(encoding="utf-8"):
        lab = json.loads(line)
        if not lab["answerable"]:
            continue
        text = units[lab["doc_id"]]["text"]
        for s in lab["spans"]:
            assert text[s["char_start"]:s["char_end"]] == s["text"]
            checked += 1
        if checked > 2000:
            break
    assert checked > 0
