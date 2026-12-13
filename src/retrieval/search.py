"""Stage 5-6 retrieval on PostgreSQL + pgvector.

Permission model (defence in depth):
  1. The application connects as the limited role 'askmydoc_app' (RLS applies to it).
  2. Every request runs in a transaction that sets  app.role  from the user's login token (SET LOCAL via set_config).
  3. Row-Level Security allows only the rows that role may see - even a query that forgets its own WHERE clause.
  4. The search SQL ALSO filters on the allowed document types explicitly (so the planner can use it).
Restricted chunks are therefore never fetched, never ranked and never reach the prompt.
"""
import os, re
from contextlib import contextmanager

import psycopg
from pgvector import HalfVector

ALLOWED_TYPES = {
    "external": ["statute"],
    "adviser": ["statute", "guidance"],
    "compliance": ["statute", "guidance", "contract"],
}
HISTORICAL = re.compile(r"first (passed|enacted)|originally|as enacted|was passed|were passed|\bstill\b|at the time|in force in")
STOP = set("a an the of to in is are was were be been and or for on at by with as it its this that what which who how do does can i my me if when any under from into not no there their they should must may".split())
RRF_K = 60


def app_dsn():
    return os.environ.get("DATABASE_URL_APP", "dbname=askmydoc_v2 user=askmydoc_app")


@contextmanager
def session(role):
    """Connection + transaction with the user's role bound for Row-Level Security."""
    if role not in ALLOWED_TYPES:
        raise ValueError(f"unknown role {role!r}")
    with psycopg.connect(app_dsn()) as conn:
        with conn.transaction():
            conn.execute("SELECT set_config('app.role', %s, true)", [role])   # true = local to this transaction
            yield conn


def wants_history(question):
    return bool(HISTORICAL.search(question.lower()))


def _vec(v):
    return HalfVector(list(map(float, v))).to_text()


_COLS = "chunk_id, unit_id, doc_type, version, unit_kind, char_start, char_end"


def _row(r, score):
    return {"chunk_id": r[0], "unit_id": r[1], "doc_type": r[2], "version": r[3], "unit_kind": r[4],
            "char_start": r[5], "char_end": r[6], "score": float(score)}


def dense(conn, role, qvec, k=50, all_versions=False):
    sql = f"""SELECT {_COLS}, 1 - (embedding <=> %(q)s::halfvec) AS score
              FROM chunks
              WHERE doc_type = ANY(%(types)s) AND (%(allv)s OR version <> 'enacted')
              ORDER BY embedding <=> %(q)s::halfvec LIMIT %(k)s"""
    rows = conn.execute(sql, {"q": _vec(qvec), "types": ALLOWED_TYPES[role], "allv": all_versions, "k": k}).fetchall()
    return [_row(r, r[7]) for r in rows]


def sparse(conn, role, question, k=50, all_versions=False):
    toks = [w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in STOP and len(w) > 2]
    if not toks:
        return []
    tsq = " | ".join(dict.fromkeys(toks))
    sql = f"""WITH q AS (SELECT to_tsquery('english', %(tsq)s) AS query)
              SELECT {_COLS}, ts_rank(fts, q.query, 1) AS score
              FROM chunks, q
              WHERE fts @@ q.query AND doc_type = ANY(%(types)s) AND (%(allv)s OR version <> 'enacted')
              ORDER BY score DESC LIMIT %(k)s"""
    rows = conn.execute(sql, {"tsq": tsq, "types": ALLOWED_TYPES[role], "allv": all_versions, "k": k}).fetchall()
    return [_row(r, r[7]) for r in rows]


def hybrid(conn, role, question, qvec, k=20, pool=50, schedule_penalty=1.0, all_versions=None):
    """Reciprocal Rank Fusion of dense and keyword results, then an optional soft penalty on Schedule paragraphs.
    all_versions=None -> decided by the history router (current law by default)."""
    if all_versions is None:
        all_versions = wants_history(question)
    d = dense(conn, role, qvec, pool, all_versions)
    s = sparse(conn, role, question, pool, all_versions)
    fused, meta = {}, {}
    for lst in (d, s):
        for rank, r in enumerate(lst, 1):
            fused[r["chunk_id"]] = fused.get(r["chunk_id"], 0.0) + 1.0 / (RRF_K + rank)
            meta[r["chunk_id"]] = r
    if schedule_penalty != 1.0 and "schedule" not in question.lower():
        for cid, r in meta.items():
            if r["unit_kind"] == "schedule":
                fused[cid] *= schedule_penalty
    out = []
    for cid, sc in sorted(fused.items(), key=lambda x: -x[1])[:k]:
        r = dict(meta[cid]); r["score"] = sc
        out.append(r)
    return out
