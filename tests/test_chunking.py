import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.chunking.strategies import STRATEGIES, STATUTE_MAX, HMRC_MAX

ROOT = pathlib.Path(__file__).resolve().parents[1]
UNITS = {}
for l in open(ROOT / "data/processed/units.jsonl"):
    x = json.loads(l)
    if x.get("searchable"):
        UNITS[x["unit_id"]] = x


def _sample(dt, n=60):
    return [u for u in UNITS.values() if u["doc_type"] == dt][:n]


def test_offsets_match_text_and_cover_everything():
    for name, fn in STRATEGIES.items():
        for dt in ("statute", "guidance", "contract"):
            for u in _sample(dt, 20):
                ch = fn(u)
                assert ch, (name, u["unit_id"])
                for c in ch:
                    assert u["text"][c["char_start"]:c["char_end"]] == c["text"]
                covered = set()
                for c in ch:
                    covered.update(range(c["char_start"], c["char_end"]))
                # every non-whitespace character of the unit appears in some chunk
                assert all(i in covered or u["text"][i].isspace() for i in range(len(u["text"]))), (name, u["unit_id"])


def test_structure_aware_respects_size_limits():
    fn = STRATEGIES["C_structure_aware"]
    for u in _sample("statute", 200):
        for c in fn(u):
            assert len(c["text"]) <= STATUTE_MAX * 1.05 or "(" not in c["text"][:3]
    for u in _sample("guidance", 100):
        for c in fn(u):
            assert len(c["text"]) <= HMRC_MAX * 1.05


def test_short_statute_sections_stay_whole():
    u = UNITS["leg:consumer_insurance_act_2012:current:section-6"]   # short section, fits in one chunk
    ch = STRATEGIES["C_structure_aware"](u)
    assert len(ch) == 1 and ch[0]["header"].endswith("s.6 Warranties and representations")
    # s.75 CCA is ~445 tokens (over the 400-token limit) so it is split at a subsection boundary
    s75 = STRATEGIES["C_structure_aware"](UNITS["leg:consumer_credit_act_1974:current:section-75"])
    assert len(s75) == 2 and s75[1]["text"].startswith("(")


def test_v1_baseline_uses_500_char_chunks():
    u = UNITS["leg:consumer_credit_act_1974:current:section-75"]
    ch = STRATEGIES["v1_baseline"](u)
    assert len(ch) > 1 and max(len(c["text"]) for c in ch) <= 500 + 75
