"""Stage 4: embedding experiment (run LOCALLY - needs network + OPENAI_API_KEY in .env).

What it compares (same 47 scoreable golden questions as Stage 3, role filter applied BEFORE ranking):
  * chunker = C_structure_aware (Stage 3 provisional choice)
  * text variant: raw  vs  enriched (heading path / contract title + text)   [embedding idea #1]
  * models: openai-small, openai-large, bge-small (free, local), optional 'fake' for offline pipeline testing
Dense retrieval = cosine similarity. Stage 6 adds hybrid (dense + BM25) and reranking.

Usage (from AskMyDoc/v2, venv active):
  python scripts/run_embedding_experiment.py --dry-run                 # cost + size estimate, no API calls
  python scripts/run_embedding_experiment.py --models openai-small     # run one model
  python scripts/run_embedding_experiment.py --models openai-small openai-large bge-small
Embeddings are cached in data/embeddings/ (resumable; re-runs cost nothing).
"""
import argparse, json, os, re, sys, time, collections
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.chunking.strategies import chunk_c  # noqa: E402

ALLOWED = {"external": {"statute"}, "adviser": {"statute", "guidance"}, "compliance": {"statute", "guidance", "contract"}}
CONTRACT_Q = {
    "Q24": ("ELECTRAMECCANICA", "Governing Law"), "Q26": ("Zounds", "Governing Law"),
    "Q30": ("CENTRACK", "Termination For Convenience"), "Q31": ("ELECTRAMECCANICA", "Anti-Assignment"),
    "Q32": ("ELECTRAMECCANICA", "Exclusivity"), "Q62": ("CENTRACK", "Cap On Liability"),
    "Q63": ("ELECTRAMECCANICA", "Audit Rights"), "Q64": ("Zounds", "Anti-Assignment"),
    "Q65": ("CENTRACK", "Effective Date"),
}
# USD per 1M tokens - CHECK the current OpenAI pricing page before a big run
PRICE = {"openai-small": 0.02, "openai-large": 0.13, "bge-small": 0.0, "fake": 0.0}
OPENAI_MODEL = {"openai-small": "text-embedding-3-small", "openai-large": "text-embedding-3-large"}
NF_ABSENT = {"Q16", "Q17", "Q37", "Q40", "Q66", "Q69", "Q72"}  # questions whose answer is genuinely not in the accessible sources
HISTORICAL = re.compile(r"first (passed|enacted)|originally|as enacted|was passed|were passed|\bstill\b|at the time|in force in")
BGE_QUERY_PREFIX ="Represent this sentence for searching relevant passages: "


def vkey(uid):
    return uid.replace(":current:", ":*:").replace(":enacted:", ":*:")


def load_questions(spans_by_label):
    golden = [json.loads(l) for l in open(ROOT / "eval/golden_set.jsonl")]
    out = []
    for g in golden:
        if g["expected_behaviour"] != "ANSWER":
            continue
        if g["id"] in CONTRACT_Q:
            sub, cat = CONTRACT_Q[g["id"]]
            doc = [d for d in g["gold_unit_ids"] if sub.lower() in d.lower()]
            if doc:
                out.append((g, "contract", doc[0], spans_by_label[(doc[0], cat)]))
        elif g["gold_unit_ids"] and all(not x.startswith("cuad:") for x in g["gold_unit_ids"]):
            out.append((g, "text", {vkey(x) for x in g["gold_unit_ids"]}, None))
    return out


def build_chunks():
    units = [json.loads(l) for l in open(ROOT / "data/processed/units.jsonl")]
    chunks = []
    for u in units:
        if u.get("searchable"):
            chunks.extend(chunk_c(u))
    return chunks


def chunk_text(c, variant):
    return (c["header"] + "\n" + c["text"]) if variant == "enriched" and c["header"] else c["text"]


# ---------------- embedders ----------------
def embed_openai(texts, model, batch=96):
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT / ".env")
    client = OpenAI()  # reads OPENAI_API_KEY from environment
    out = []
    for i in range(0, len(texts), batch):
        b = [t if t.strip() else " " for t in texts[i:i + batch]]
        for attempt in range(6):
            try:
                r = client.embeddings.create(model=model, input=b)
                out.extend(d.embedding for d in r.data)
                break
            except Exception as e:  # rate limits / transient
                wait = 2 ** attempt
                print(f"  retry {attempt+1} after {wait}s: {type(e).__name__}")
                time.sleep(wait)
        else:
            raise RuntimeError("OpenAI embedding failed repeatedly")
        if (i // batch) % 20 == 0:
            print(f"  embedded {min(i+batch, len(texts))}/{len(texts)}")
    return np.array(out, dtype=np.float32)


def embed_bge(texts, query=False):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-small-en-v1.5")
    if query:
        texts = [BGE_QUERY_PREFIX + t for t in texts]
    return m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)


def embed_fake(texts, dim=1024):
    """Deterministic hashed bag-of-words vectors: lets the pipeline be tested offline."""
    X = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9£]+", t.lower()):
            X[i, hash(w) % dim] += 1.0
    return X


def embed(model, texts, query=False):
    if model in OPENAI_MODEL:
        return embed_openai(texts, OPENAI_MODEL[model])
    if model == "bge-small":
        return embed_bge(texts, query=query)
    if model == "fake":
        return embed_fake(texts)
    raise ValueError(model)


def normalise(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["openai-small"])
    ap.add_argument("--variants", nargs="*", default=["raw", "enriched"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--diagnose", action="store_true", help="print top-5 retrieved chunks for questions ranked below 3")
    ap.add_argument("--policy", default="none", choices=["none", "current", "current+no_schedule"],
                    help="retrieval policy: 'current' drops enacted (historical) versions unless the question asks about history; "
                         "'current+no_schedule' also drops statute Schedule paragraphs unless the question mentions a schedule")
    a = ap.parse_args()

    chunks = build_chunks()
    dtypes = np.array([c["doc_type"] for c in chunks])
    labels = [json.loads(l) for l in open(ROOT / "data/processed/cuad_labels.jsonl")]
    spans = collections.defaultdict(list)
    for l in labels:
        if l["answerable"]:
            for s in l["spans"]:
                spans[(l["doc_id"], l["category"])].append((s["char_start"], s["char_end"]))
    qs = load_questions(spans)
    print(f"{len(chunks)} chunks; {len(qs)} scoreable questions")

    if a.dry_run:
        for v in a.variants:
            toks = sum(len(chunk_text(c, v)) for c in chunks) / 4
            print(f"variant {v}: ~{toks/1e6:.2f}M tokens")
            for m in a.models:
                print(f"   {m}: ~${toks/1e6*PRICE.get(m,0):.2f} (price table may be out of date)")
        return

    ENACTED = np.array([":enacted:" in c["unit_id"] for c in chunks])
    SCHEDULE = np.array([":schedule-" in c["unit_id"] for c in chunks])
    cache = ROOT / "data/embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    results = {}
    for model in a.models:
        for variant in a.variants:
            tag = f"{model}_{variant}"
            f = cache / f"{tag}.npy"
            if f.exists():
                E = np.load(f).astype(np.float32)
                print(f"[{tag}] loaded cache {E.shape}")
            else:
                print(f"[{tag}] embedding {len(chunks)} chunks ...")
                E = normalise(embed(model, [chunk_text(c, variant) for c in chunks]))
                np.save(f, E.astype(np.float16))
            Q = normalise(embed(model, [g["question"] for g, *_ in qs], query=True))
            per = collections.defaultdict(lambda: collections.defaultdict(list))
            misses = []
            answer_top = []
            for qi, (g, kind, gold, sp) in enumerate(qs):
                allowed = np.isin(dtypes, list(ALLOWED[g["role"]]))
                if a.policy != "none":
                    q = g["question"].lower()
                    historical = bool(HISTORICAL.search(q))
                    if not historical:      # default to current law unless the question asks about history
                        allowed = allowed & ~ENACTED
                    if a.policy == "current+no_schedule" and "schedule" not in q:
                        allowed = allowed & ~SCHEDULE
                sc = np.where(allowed, E @ Q[qi], -1e9)
                top = np.argsort(-sc)[:20]
                rank = None
                for r, i in enumerate(top, 1):
                    c = chunks[i]
                    ok = (vkey(c["unit_id"]) in gold) if kind == "text" else (
                        c["unit_id"] == gold and any(c["char_start"] < e and c["char_end"] > s for s, e in sp))
                    if ok:
                        rank = r
                        break
                wording = "casual" if "casual_wording" in g.get("flags", []) else "formal"
                grps = (kind, "all", wording)
                for key, k in (("r1", 1), ("r3", 3), ("r5", 5), ("r10", 10)):
                    for grp in grps:
                        per[grp][key].append(1 if rank and rank <= k else 0)
                for grp in grps:
                    per[grp]["mrr"].append(1 / rank if rank else 0)
                answer_top.append(float(sc[top[0]]))
                if not rank:
                    misses.append(g["id"])
                if a.diagnose and (not rank or rank > 3):
                    print(f"  -- {g['id']} [{g['role']}] rank={rank}  Q: {g['question']}")
                    print(f"     gold: {sorted(gold) if kind == 'text' else gold}")
                    for r, i in enumerate(top[:5], 1):
                        print(f"     {r}. {chunks[i]['chunk_id']}  cos={sc[i]:.3f}  | {chunks[i]['text'][:70]!r}")
            tag = tag if a.policy == "none" else f"{tag}_{a.policy}"
            # how similar is the BEST chunk for questions that should be NOT_FOUND (guardrail preview)
            nf = [json.loads(l) for l in open(ROOT / "eval/golden_set.jsonl")]
            nf = [g for g in nf if g["expected_behaviour"] == "NOT_FOUND" and g["id"] in NF_ABSENT]
            Qn = normalise(embed(model, [g["question"] for g in nf], query=True))
            nf_top = {}
            for qi, g in enumerate(nf):
                allowed = np.isin(dtypes, list(ALLOWED[g["role"]]))
                if a.policy != "none":
                    allowed = allowed & ~ENACTED
                nf_top[g["id"]] = round(float((np.where(allowed, E @ Qn[qi], -1e9)).max()), 3)
            at = sorted(answer_top)
            print(f"   top-1 cosine, answerable questions: min {at[0]:.3f}  p10 {at[len(at)//10]:.3f}  median {at[len(at)//2]:.3f}")
            print(f"   top-1 cosine, truly-absent questions {nf_top}")
            tag = tag if a.policy == "none" or tag.endswith(a.policy) else tag
            results[tag] = {"absent_question_top_cosine": nf_top, "answerable_top_cosine_median": round(at[len(at)//2], 3), "scores": {grp: {m: round(float(np.mean(v)), 3) for m, v in d.items()} for grp, d in per.items()},
                            "missed_questions": misses}
            print(f"[{tag}] all: {results[tag]['scores']['all']}  missed: {misses}")
    out = ROOT / "eval/results"
    out.mkdir(exist_ok=True)
    path = out / "embedding_experiment.json"
    old = json.load(open(path)) if path.exists() else {}
    old.update(results)
    json.dump(old, open(path, "w"), indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
