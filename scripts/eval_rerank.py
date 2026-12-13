"""Stage 7 experiment: does a cross-encoder reranker lift R@1/MRR over dense retrieval?

Pipeline per question:  dense top-POOL (pgvector, RLS role)  ->  cross-encoder reads (question, header+body)  ->  reorder.

  python scripts/eval_rerank.py --model minilm            # fast
  python scripts/eval_rerank.py --model bge               # bigger, slower (first run downloads ~2 GB)
  python scripts/eval_rerank.py --model minilm --pool 10
"""
import argparse, collections, importlib.util, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.retrieval import search as S  # noqa: E402

spec = importlib.util.spec_from_file_location("exp", ROOT / "scripts/run_embedding_experiment.py")
exp = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp)

MODELS = {"minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2", "bge": "BAAI/bge-reranker-v2-m3"}


def fetch_text(conn, chunk_ids):
    rows = conn.execute("SELECT chunk_id, header, body FROM chunks WHERE chunk_id = ANY(%s)", [chunk_ids]).fetchall()
    return {r[0]: (r[1] + "\n" + r[2]) for r in rows}


def score_ranking(res, kind, gold, sp):
    for i, r in enumerate(res, 1):
        ok = exp.vkey(r["unit_id"]) in gold if kind == "text" else (
            r["unit_id"] == gold and any(r["char_start"] < e and r["char_end"] > s for s, e in sp))
        if ok:
            return i
    return None


def summarise(ranks_by_group):
    out = {}
    for grp, ranks in ranks_by_group.items():
        out[grp] = {"n": len(ranks)}
        for key, k in (("r1", 1), ("r3", 3), ("r5", 5), ("r10", 10)):
            out[grp][key] = round(float(np.mean([1 if r and r <= k else 0 for r in ranks])), 3)
        out[grp]["mrr"] = round(float(np.mean([1 / r if r else 0 for r in ranks])), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="minilm")
    ap.add_argument("--pool", type=int, default=20)
    a = ap.parse_args()

    from sentence_transformers import CrossEncoder
    print(f"loading {MODELS[a.model]} ...")
    ce = CrossEncoder(MODELS[a.model], max_length=512)

    golden = [json.loads(l) for l in open(ROOT / "eval/golden_set.jsonl")]
    labels = [json.loads(l) for l in open(ROOT / "data/processed/cuad_labels.jsonl")]
    spans = collections.defaultdict(list)
    for l in labels:
        if l["answerable"]:
            for s in l["spans"]:
                spans[(l["doc_id"], l["category"])].append((s["char_start"], s["char_end"]))
    qs = exp.load_questions(spans)
    vecs = json.load(open(ROOT / "data/embeddings/queries_openai-large.json"))

    # reranker scores are cached per model/pool so blends can be re-tested without re-running the slow model
    cache_path = ROOT / f"eval/results/rerank_scores_{a.model}_pool{a.pool}.json"
    score_cache = json.load(open(cache_path)) if cache_path.exists() else {}
    before, after = collections.defaultdict(list), collections.defaultdict(list)
    blends = {w: collections.defaultdict(list) for w in (1, 2, 3, 5)}      # blend = RRF(dense rank x w, reranker rank)
    moved_up, moved_down, rescued, t_rerank = [], [], [], 0.0
    for n, (g, kind, gold, sp) in enumerate(qs, 1):
        role, q = g["role"], g["question"]
        allv = S.wants_history(q)
        with S.session(role) as c:
            cand = S.dense(c, role, vecs[g["id"]], a.pool, allv)
            text = fetch_text(c, [r["chunk_id"] for r in cand]) if g["id"] not in score_cache else None
        if g["id"] in score_cache:
            sc = score_cache[g["id"]]
            scores = [sc[r["chunk_id"]] for r in cand]
        else:
            t0 = time.time()
            scores = ce.predict([(q, text[r["chunk_id"]]) for r in cand], batch_size=16, show_progress_bar=False)
            t_rerank += time.time() - t0
            score_cache[g["id"]] = {r["chunk_id"]: float(s) for r, s in zip(cand, scores)}
        order = sorted(range(len(cand)), key=lambda i: -scores[i])
        reranked = [cand[i] for i in order]
        rerank_rank = {cand[i]["chunk_id"]: pos for pos, i in enumerate(order, 1)}
        rb, ra = score_ranking(cand, kind, gold, sp), score_ranking(reranked, kind, gold, sp)
        wording = "casual" if "casual_wording" in g.get("flags", []) else "formal"
        for grp in ("all", kind, wording):
            before[grp].append(rb); after[grp].append(ra)
        for w in blends:
            fused = sorted(cand, key=lambda r: -(w / (60 + cand.index(r) + 1) + 1 / (60 + rerank_rank[r["chunk_id"]])))
            rw = score_ranking(fused, kind, gold, sp)
            for grp in ("all", kind, wording):
                blends[w][grp].append(rw)
        if rb and ra and ra < rb: moved_up.append((g["id"], rb, ra))
        if rb and ra and ra > rb: moved_down.append((g["id"], rb, ra))
        if (rb is None or rb > 5) and ra and ra <= 5: rescued.append((g["id"], rb, ra))
        if n % 10 == 0:
            print(f"  {n}/{len(qs)} questions reranked")
    json.dump(score_cache, open(cache_path, "w"))

    sb, sa = summarise(before), summarise(after)
    print("\nBLEND = dense rank and reranker rank fused with RRF (dense weight w):")
    for w, d in blends.items():
        s = summarise(d); x = s["all"]
        print(f"  blend dense x{w}  R@1 {x['r1']:.3f} R@3 {x['r3']:.3f} R@5 {x['r5']:.3f} R@10 {x['r10']:.3f} MRR {x['mrr']:.3f} "
              f"| formal R@1 {s['formal']['r1']:.3f} casual R@1 {s['casual']['r1']:.3f} contract R@1 {s['contract']['r1']:.3f} "
              f"| casual R@5 {s['casual']['r5']:.3f}")
    print(f"\nmodel {a.model}  pool {a.pool}  questions {len(qs)}  rerank time {t_rerank:.0f}s total, {t_rerank/len(qs):.2f}s per question\n")
    for label, s in (("dense only", sb), ("dense + rerank", sa)):
        x = s["all"]
        print(f"{label:16} R@1 {x['r1']:.3f} R@3 {x['r3']:.3f} R@5 {x['r5']:.3f} R@10 {x['r10']:.3f} MRR {x['mrr']:.3f} "
              f"| formal R@1 {s['formal']['r1']:.3f} casual R@1 {s['casual']['r1']:.3f} contract R@1 {s['contract']['r1']:.3f} "
              f"| casual R@5 {s['casual']['r5']:.3f} contract R@5 {s['contract']['r5']:.3f}")
    print(f"\nmoved up: {len(moved_up)}  moved down: {len(moved_down)}  rescued into top 5: {len(rescued)}")
    print("moved down (id, rank before, after):", moved_down)
    out = ROOT / f"eval/results/rerank_{a.model}_pool{a.pool}.json"
    json.dump({"before": sb, "after": sa, "moved_up": moved_up, "moved_down": moved_down, "rescued": rescued,
               "seconds_per_question": round(t_rerank / len(qs), 3)}, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
