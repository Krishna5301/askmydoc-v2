"""Stage 6 evaluation on the PostgreSQL index: dense vs keyword vs hybrid (RRF), with the Schedule penalty options.

Query embeddings (OpenAI text-embedding-3-large) are computed once and cached in data/embeddings/queries_openai-large.json.
Retrieval runs as the limited role with Row-Level Security; every run also checks that no restricted document type is returned.

  python scripts/eval_retrieval_pg.py
"""
import collections, importlib.util, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.retrieval import search as S  # noqa: E402

spec = importlib.util.spec_from_file_location("exp", ROOT / "scripts/run_embedding_experiment.py")
exp = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp)

QCACHE = ROOT / "data/embeddings/queries_openai-large.json"


def query_vectors(golden):
    cache = json.load(open(QCACHE)) if QCACHE.exists() else {}
    todo = [g for g in golden if g["id"] not in cache]
    if todo:
        print(f"embedding {len(todo)} questions with text-embedding-3-large ...")
        V = exp.normalise(exp.embed("openai-large", [g["question"] for g in todo], query=True))
        for g, v in zip(todo, V):
            cache[g["id"]] = [float(x) for x in v]
        json.dump(cache, open(QCACHE, "w"))
    return cache


def main():
    golden = [json.loads(l) for l in open(ROOT / "eval/golden_set.jsonl")]
    labels = [json.loads(l) for l in open(ROOT / "data/processed/cuad_labels.jsonl")]
    spans = collections.defaultdict(list)
    for l in labels:
        if l["answerable"]:
            for s in l["spans"]:
                spans[(l["doc_id"], l["category"])].append((s["char_start"], s["char_end"]))
    qs = exp.load_questions(spans)
    vecs = query_vectors(golden)
    modes = [("dense", 1.0), ("keyword", 1.0), ("hybrid", 1.0), ("hybrid", 0.85), ("hybrid", 0.7)]
    print(f"{len(qs)} scoreable questions; version rule = current law unless the question asks about history\n")
    rows = []
    for mode, pen in modes:
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        leaks, missed = 0, []
        for g, kind, gold, sp in qs:
            role, q, qv = g["role"], g["question"], vecs[g["id"]]
            allv = S.wants_history(q)
            with S.session(role) as c:
                if mode == "dense":
                    res = S.dense(c, role, qv, 20, allv)
                elif mode == "keyword":
                    res = S.sparse(c, role, q, 20, allv)
                else:
                    res = S.hybrid(c, role, q, qv, 20, schedule_penalty=pen, all_versions=allv)
            leaks += sum(1 for r in res if r["doc_type"] not in S.ALLOWED_TYPES[role])
            rank = None
            for i, r in enumerate(res, 1):
                if kind == "text":
                    ok = exp.vkey(r["unit_id"]) in gold
                else:
                    ok = r["unit_id"] == gold and any(r["char_start"] < e and r["char_end"] > s for s, e in sp)
                if ok:
                    rank = i
                    break
            wording = "casual" if "casual_wording" in g.get("flags", []) else "formal"
            for grp in ("all", kind, wording):
                for key, k in (("r1", 1), ("r3", 3), ("r5", 5), ("r10", 10)):
                    per[grp][key].append(1 if rank and rank <= k else 0)
                per[grp]["mrr"].append(1 / rank if rank else 0)
            if not rank:
                missed.append(g["id"])
        name = mode if mode != "hybrid" else f"hybrid (schedule x{pen})"
        m = {grp: {k: round(float(np.mean(v)), 3) for k, v in d.items()} for grp, d in per.items()}
        rows.append((name, m, leaks, missed))
        a = m["all"]
        print(f"{name:26} R@1 {a['r1']:.3f}  R@3 {a['r3']:.3f}  R@5 {a['r5']:.3f}  R@10 {a['r10']:.3f}  MRR {a['mrr']:.3f}  "
              f"| formal R@5 {m['formal']['r5']:.3f}  casual R@5 {m['casual']['r5']:.3f}  contract R@5 {m['contract']['r5']:.3f}  "
              f"| restricted chunks returned: {leaks}  | missed in top 20: {missed}")
    out = ROOT / "eval/results/pg_retrieval_eval.json"
    json.dump({n: {"scores": m, "restricted_returned": l, "missed": ms} for n, m, l, ms in rows}, open(out, "w"), indent=2)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
