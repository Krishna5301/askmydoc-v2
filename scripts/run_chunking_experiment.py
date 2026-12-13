"""Stage 3 chunking experiment (offline, no API needed).

Retriever = BM25 (keyword) so the comparison isolates CHUNKING, not embeddings.
Dense/hybrid comparison is repeated in Stage 4/6 on the winning chunkers.
Role filter is applied BEFORE ranking (permission-aware).
Statute hits are version-agnostic (current or enacted chunk of the gold section counts).
"""
import json, re, sys, statistics, collections
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.chunking.strategies import STRATEGIES, chunk_c  # noqa

ALLOWED = {"external": {"statute"}, "adviser": {"statute", "guidance"}, "compliance": {"statute", "guidance", "contract"}}
STOP = set("a an the of to in is are was were be been and or for on at by with as it its this that what which who how do does can i my me if when any under from into not no there their they should must may".split())
CONTRACT_Q = {  # question id -> (doc_id substring, CUAD label category)
    "Q24": ("ELECTRAMECCANICA", "Governing Law"), "Q26": ("Zounds", "Governing Law"),
    "Q30": ("CENTRACK", "Termination For Convenience"), "Q31": ("ELECTRAMECCANICA", "Anti-Assignment"),
    "Q32": ("ELECTRAMECCANICA", "Exclusivity"), "Q62": ("CENTRACK", "Cap On Liability"),
    "Q63": ("ELECTRAMECCANICA", "Audit Rights"), "Q64": ("Zounds", "Anti-Assignment"),
    "Q65": ("CENTRACK", "Effective Date"),
}


def toks(s):
    return [w for w in re.findall(r"[a-z0-9£]+", s.lower()) if w not in STOP]


def vkey(uid):
    return uid.replace(":current:", ":*:").replace(":enacted:", ":*:")


def main():
    units = [json.loads(l) for l in open(ROOT / "data/processed/units.jsonl")]
    units = [u for u in units if u.get("searchable")]
    labels = [json.loads(l) for l in open(ROOT / "data/processed/cuad_labels.jsonl")]
    golden = [json.loads(l) for l in open(ROOT / "eval/golden_set.jsonl")]
    spans = collections.defaultdict(list)
    for l in labels:
        if l["answerable"]:
            for s in l["spans"]:
                spans[(l["doc_id"], l["category"])].append((s["char_start"], s["char_end"]))

    # evaluable questions
    evalq = []
    for g in golden:
        if g["expected_behaviour"] != "ANSWER":
            continue
        if g["id"] in CONTRACT_Q:
            sub, cat = CONTRACT_Q[g["id"]]
            doc = [d for d in g["gold_unit_ids"] if sub.lower() in d.lower()]
            if doc:
                evalq.append((g, "contract", doc[0], spans[(doc[0], cat)]))
        elif g["gold_unit_ids"] and all(not x.startswith("cuad:") for x in g["gold_unit_ids"]):
            evalq.append((g, "text", {vkey(x) for x in g["gold_unit_ids"]}, None))
    print(f"evaluable questions: {len(evalq)} (text {sum(1 for e in evalq if e[1]=='text')}, contract {sum(1 for e in evalq if e[1]=='contract')})")

    results = {}
    variants = [("v1_baseline", False), ("B_recursive_400tok", False), ("C_structure_aware", False), ("C_structure_aware+header", True)]
    cache = {}
    for name, with_header in variants:
        base = name.split("+")[0]
        if base not in cache:
            ch = []
            for u in units:
                ch.extend(STRATEGIES[base](u))
            cache[base] = ch
        chunks = cache[base]
        sizes = [len(c["text"]) / 4 for c in chunks]
        corpus = [toks((c["header"] + " " if with_header else "") + c["text"]) for c in chunks]
        bm = BM25Okapi(corpus)
        dtypes = np.array([c["doc_type"] for c in chunks])
        per = collections.defaultdict(lambda: {"r1": [], "r3": [], "r5": [], "r10": [], "mrr": []})
        leaks = 0
        parent_cover = []
        for g, kind, gold, sp in evalq:
            allowed = np.isin(dtypes, list(ALLOWED[g["role"]]))
            sc = bm.get_scores(toks(g["question"]))
            sc = np.where(allowed, sc, -1e9)
            top = np.argsort(-sc)[:20]
            leaks += sum(1 for i in top[:10] if chunks[i]["doc_type"] not in ALLOWED[g["role"]])
            rank = None
            for r, i in enumerate(top, 1):
                c = chunks[i]
                if kind == "text":
                    ok = vkey(c["unit_id"]) in gold
                else:
                    ok = c["unit_id"] == gold and any(c["char_start"] < e and c["char_end"] > s for s, e in sp)
                    if ok:
                        parent_cover.append(any(c["parent_start"] <= s and c["parent_end"] >= e for s, e in sp))
                if ok:
                    rank = r
                    break
            for key, k in (("r1", 1), ("r3", 3), ("r5", 5), ("r10", 10)):
                per[kind][key].append(1 if rank and rank <= k else 0)
                per["all"][key].append(1 if rank and rank <= k else 0)
            per[kind]["mrr"].append(1 / rank if rank else 0)
            per["all"]["mrr"].append(1 / rank if rank else 0)
        results[name] = {
            "n_chunks": len(chunks), "mean_tokens": round(statistics.mean(sizes), 1),
            "p90_tokens": round(float(np.percentile(sizes, 90)), 1), "max_tokens": round(max(sizes), 1),
            "restricted_chunks_in_top10": leaks,
            "parent_covers_gold_span": (round(sum(parent_cover) / len(parent_cover), 3) if parent_cover else None),
            "scores": {k: {m: round(float(np.mean(v)), 3) for m, v in d.items()} | {"n": len(d["r1"])} for k, d in per.items()},
        }
        print(name, json.dumps(results[name]["scores"]["all"]), "chunks", len(chunks), "leaks", leaks)
    out = ROOT / "eval/results"
    out.mkdir(exist_ok=True)
    json.dump(results, open(out / "chunking_experiment_bm25.json", "w"), indent=2)


if __name__ == "__main__":
    main()
