"""Mechanical validation of golden-set answer keys (Future task F1, items 1-2).
For every ANSWER row:
  * attach verbatim `evidence` quotes from the gold source text (auto-proposed, hand-curated overrides below);
  * verify each quote really is a substring of its cited unit (whitespace-normalised);
  * verify every number / money amount / year / date quoted in `expected_answer` appears in the gold source text.
Writes eval/golden_set.jsonl in place (adds `evidence`), prints a report. Does NOT prove legal completeness.
"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
norm = lambda t: re.sub(r"\s+", " ", t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')).strip().lower()

units = {}
for l in open(ROOT / "data/processed/units.jsonl"):
    x = json.loads(l); units[x["unit_id"]] = x
labels = [json.loads(l) for l in open(ROOT / "data/processed/cuad_labels.jsonl")]
G = [json.loads(l) for l in open(ROOT / "eval/golden_set.jsonl")]
byid = {g["id"]: g for g in G}
props = {q: p for q, p, c in json.load(open(sys.argv[1]))} if len(sys.argv) > 1 else {}

PAIR = {"Q45": "Q44", "Q57": "Q56", "Q73": "Q05", "Q74": "Q07", "Q75": "Q09", "Q76": "Q10", "Q77": "Q11", "Q78": "Q12",
        "Q79": "Q14", "Q80": "Q49", "Q82": "Q52", "Q83": "Q55", "Q85": "Q22", "Q87": "Q59", "Q88": "Q30", "Q89": "Q31",
        "Q90": "Q62", "Q91": "Q64", "Q92": "Q65", "Q94": "Q94"}
CONTRACT_EVID = {  # question -> list of (doc substring, CUAD category)
    "Q24": [("ELECTRAMECCANICA", "Governing Law")], "Q26": [("Zounds", "Governing Law")],
    "Q29": [("CENTRACK", "Governing Law"), ("ELECTRAMECCANICA", "Governing Law"), ("Zounds", "Governing Law")],
    "Q30": [("CENTRACK", "Termination For Convenience")], "Q31": [("ELECTRAMECCANICA", "Anti-Assignment")],
    "Q32": [("ELECTRAMECCANICA", "Exclusivity")], "Q62": [("CENTRACK", "Cap On Liability")],
    "Q63": [("ELECTRAMECCANICA", "Audit Rights")], "Q64": [("Zounds", "Anti-Assignment")],
    "Q65": [("CENTRACK", "Effective Date")]}
MANUAL = {  # hand-picked verbatim quotes where auto-proposal was missing or weak
    "Q03": [("leg:consumer_credit_act_1974:enacted:section-75", "or more than £10,000")],
    "Q04": [("leg:consumer_credit_act_1974:enacted:section-75", "or more than £10,000"),
            ("leg:consumer_credit_act_1974:current:section-75", "not exceeding £100 or more than £30,000")],
    "Q53": [("leg:consumer_credit_act_1974:enacted:section-8", "credit not exceeding £5,000")],
    "Q54": [("leg:consumer_credit_act_1974:enacted:section-8", "credit not exceeding £5,000"),
            ("leg:consumer_credit_act_1974:current:section-8", "provides the debtor with credit of any amount")],
    "Q35": [("leg:insurance_act_2015:current:section-13A", "It is an implied term of every contract of insurance that if the insured makes a claim")],
}
ZID = [k for k in units if k.startswith("cuad:Zounds")][0]
_c = "A Change of Control shall occur with respect to the Manufacturer, unless Subcontractor shall have expressly consented to such Change of Control in writing."
EXTRA = {"Q64": [{"unit_id": ZID, "quote": _c, "source": "hand-picked (clause 15.7, consent condition)"}],
         "Q91": [{"unit_id": ZID, "quote": _c, "source": "hand-picked (clause 15.7, consent condition)"}]}
report = {"no_evidence": [], "bad_quote": [], "number_not_in_source": []}
for g in G:
    if g["expected_behaviour"] != "ANSWER":
        continue
    q = g["id"]
    ev = []
    ckey = q if q in CONTRACT_EVID else (PAIR.get(q) if PAIR.get(q) in CONTRACT_EVID else None)
    if ckey:
        for sub, cat in CONTRACT_EVID[ckey]:
            for l in labels:
                if sub.lower() in l["doc_id"].lower() and l["category"] == cat and l["answerable"] and l["doc_id"] in g["gold_unit_ids"]:
                    s = l["spans"][0]; ev.append({"unit_id": l["doc_id"], "quote": s["text"], "source": f"CUAD expert label '{cat}' chars {s['char_start']}-{s['char_end']}"})
    elif q in MANUAL:
        ev = [{"unit_id": a, "quote": b, "source": "hand-picked"} for a, b in MANUAL[q]]
    else:
        src = PAIR.get(q, q)
        for uid, s in props.get(src, [])[:4]:
            if uid in g["gold_unit_ids"] or uid in byid[src]["gold_unit_ids"]:
                ev.append({"unit_id": uid, "quote": s, "source": "auto-proposed"})
    if q == "Q71":
        d = [i for i in g["gold_unit_ids"] if "Imine" in i][0]
        a = [i for i in g["gold_unit_ids"] if "ArcaUs" in i][0]
        ev = [{"unit_id": d, "quote": "made and entered into as of this 19th day of July 2018, by and between iMine Corporation", "source": "hand-picked"},
              {"unit_id": d, "quote": "a nonexclusive distributor of JRVS for certain cryptocurrency mining rig products", "source": "hand-picked"},
              {"unit_id": d, "quote": '"Territory" shall mean the geographic area of Taiwan', "source": "hand-picked"},
              {"unit_id": a, "quote": "FORM OF BLOCKCHAIN ADMINISTRATION AND DEVELOPMENT AGREEMENT", "source": "hand-picked (related answer)"}]
    if q in EXTRA:
        ev += EXTRA[q]
    # verify quotes
    for e in ev:
        if norm(e["quote"]) not in norm(units[e["unit_id"]]["text"]):
            report["bad_quote"].append((q, e["unit_id"], e["quote"][:60]))
    if not ev:
        report["no_evidence"].append(q)
    g["evidence"] = ev
    # numbers / amounts / years / dates in the key must appear in the gold source text
    gold_text = " ".join(norm(units[i]["text"] + " " + str(units[i].get("in_force_from") or "") + " " + " ".join(units[i].get("heading_path") or []))
                         for i in g["gold_unit_ids"] if i in units)
    key = g["expected_answer"]
    items = set(re.findall(r"£[\d,]+(?:\.\d+)?|\b\d{4}\b|\b\d+ (?:months?|days?|years?)\b", key))
    for it in items:
        if norm(it) not in gold_text and it.lstrip("£") not in gold_text.replace(",", ""):
            report["number_not_in_source"].append((q, it))
with open(ROOT / "eval/golden_set.jsonl", "w") as f:
    for g in G:
        f.write(json.dumps(g, ensure_ascii=False) + "\n")
n = sum(1 for g in G if g["expected_behaviour"] == "ANSWER")
print(f"ANSWER rows: {n}; with evidence: {n - len(report['no_evidence'])}")
for k, v in report.items():
    print(k, v)
