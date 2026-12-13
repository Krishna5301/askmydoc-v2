"""Option B experiment: can better keyword search help? (read-only; uses the owner connection for the BM25 index only)

Compares, on the same 68 questions and current-law rule:
  dense                      (baseline, pgvector via the limited role + RLS)
  bm25                       (proper BM25 via rank_bm25 over header+body; IDF from the whole corpus - experiment only)
  rrf(dense w, bm25)         weighted Reciprocal Rank Fusion, dense weight w = 1, 2, 3, 5
  rrf(dense w, ts_rank)      same with Postgres ts_rank, for comparison
  Schedule penalty 1.0 / 0.85 on the weighted fusions

  python scripts/eval_bm25_fusion.py
"""
import collections, importlib.util, json, re, sys
from pathlib import Path
import numpy as np
import psycopg
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.retrieval import search as S  # noqa: E402

spec = importlib.util.spec_from_file_location("exp", ROOT / "scripts/run_embedding_experiment.py")
exp = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp)

RRF_K = 60


def tok(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in S.STOP or len(w) < 3:
            continue
        for suf in ("ing", "ed", "es", "s"):          # crude stemmer, enough for an experiment
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


def load_corpus():
    with psycopg.connect("dbname=askmydoc_v2") as c:
        rows = c.execute("SELECT chunk_id, unit_id, doc_type, version, unit_kind, char_start, char_end, header, body "
                         "FROM chunks ORDER BY chunk_id").fetchall()
    meta = [dict(chunk_id=r[0], unit_id=r[1], doc_type=r[2], version=r[3], unit_kind=r[4], char_start=r[5], char_end=r[6]) for r in rows]
    docs = [tok(r[7] + " " + r[8]) for r in rows]
    return meta, docs


def bm25_search(bm, meta, role, question, k, all_versions):
    scores = bm.get_scores(tok(question))
    ok = np.array([m["doc_type"] in S.ALLOWED_TYPES[role] and (all_versions or m["version"] != "enacted") for m in meta])
    scores = np.where(ok, scores, -1.0)
    idx = np.argsort(-scores)[:k]
    return [dict(meta[i], score=float(scores[i])) for i in idx if scores[i] > 0]


def fuse(lists_weights, schedule_penalty, question, k=20):
    fused, info = {}, {}
    for lst, w in lists_weights:
        for rank, r in enumerate(lst, 1):
            fused[r["chunk_id"]] = fused.get(r["chunk_id"], 0.0) + w / (RRF_K + rank)
            info[r["chunk_id"]] = r
    if schedule_penalty != 1.0 and "schedule" not in question.lower():
        for cid, r in info.items():
            if r["unit_kind"] == "schedule":
                fused[cid] *= schedule_penalty
    return [info[c] for c, _ in sorted(fused.items(), key=lambda x: -x[1])[:k]]


def main():
    golden = [json.loads(l) for l in open(ROOT / "eval/golden_set.jsonl")]
    labels = [json.loads(l) for l in open(ROOT / "data/processed/cuad_labels.jsonl")]
    spans = collections.defaultdict(list)
    for l in labels:
        if l["answerable"]:
            for s in l["spans"]:
                spans[(l["doc_id"], l["category"])].append((s["char_start"], s["char_end"]))
    qs = exp.load_questions(spans)
    vecs = json.load(open(ROOT / "data/embeddings/queries_openai-large.json"))
    print("building BM25 index over all chunks ...")
    meta, docs = load_corpus()
    bm = BM25Okapi(docs)
    print(f"{len(meta)} chunks indexed; {len(qs)} scoreable questions\n")

    # retrieve once per question, reuse for every fusion setting
    cache = {}
    for g, kind, gold, sp in qs:
        role, q, qv = g["role"], g["question"], vecs[g["id"]]
        allv = S.wants_history(q)
        with S.session(role) as c:
            d = S.dense(c, role, qv, 50, allv)
            t = S.sparse(c, role, q, 50, allv)
        b = bm25_search(bm, meta, role, q, 50, allv)
        cache[g["id"]] = (d, b, t)

    configs = [("dense", None, 1.0), ("bm25 alone", None, 1.0)]
    for src in ("bm25", "ts_rank"):
        for w in (1, 2, 3, 5):
            for pen in (1.0, 0.85):
                configs.append((f"rrf dense x{w} + {src}", (src, w), pen))

    results = {}
    for name, spec_, pen in configs:
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        missed = []
        for g, kind, gold, sp in qs:
            d, b, t = cache[g["id"]]
            if name == "dense":
                res = d[:20]
            elif name == "bm25 alone":
                res = b[:20]
            else:
                src, w = spec_
                res = fuse([(d, w), (b if src == "bm25" else t, 1)], pen, g["question"])
            rank = None
            for i, r in enumerate(res, 1):
                ok = exp.vkey(r["unit_id"]) in gold if kind == "text" else (
                    r["unit_id"] == gold and any(r["char_start"] < e and r["char_end"] > s for s, e in sp))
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
        m = {grp: {k: round(float(np.mean(v)), 3) for k, v in dd.items()} for grp, dd in per.items()}
        label = name + (f" (sched x{pen})" if spec_ else "")
        results[label] = {"scores": m, "missed": missed}
        a = m["all"]
        print(f"{label:38} R@1 {a['r1']:.3f} R@3 {a['r3']:.3f} R@5 {a['r5']:.3f} R@10 {a['r10']:.3f} MRR {a['mrr']:.3f} "
              f"| formal R@5 {m['formal']['r5']:.3f} casual R@5 {m['casual']['r5']:.3f} contract R@5 {m['contract']['r5']:.3f} | missed@20 {len(missed)}")
    json.dump(results, open(ROOT / "eval/results/bm25_fusion_eval.json", "w"), indent=2)
    print("\nsaved eval/results/bm25_fusion_eval.json")


if __name__ == "__main__":
    main()
