"""Stage 5: load chunks + saved embeddings into PostgreSQL/pgvector.

Prerequisites (once):
  brew install postgresql@17 pgvector && brew services start postgresql@17
  createdb askmydoc_v2
  psql askmydoc_v2 -f db/schema.sql
  pip install -r requirements-db.txt

Run (from AskMyDoc/v2, venv active):
  python scripts/load_index.py            # loads chunks, then builds the HNSW index
  python scripts/load_index.py --no-hnsw  # skip the approximate index (exact search is fast enough at 24k rows)

Connection: DATABASE_URL in .env (default: dbname=askmydoc_v2 over the local socket as your Mac user).
No embeddings are recomputed: vectors come from data/embeddings/openai-large_enriched.npy (built in Stage 4).
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.chunking.strategies import chunk_c  # noqa: E402

EMB_FILE = ROOT / "data/embeddings/openai-large_enriched.npy"


def unit_kind(c):
    if c["doc_type"] == "statute":
        return "schedule" if ":schedule-" in c["unit_id"] else "section"
    return {"guidance": "page", "contract": "contract"}[c["doc_type"]]


def version_of(c):
    uid = c["unit_id"]
    if c["doc_type"] == "statute":
        return "enacted" if ":enacted:" in uid else "current"
    return "guidance" if c["doc_type"] == "guidance" else "as filed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-hnsw", action="store_true")
    a = ap.parse_args()
    import psycopg
    from dotenv import load_dotenv
    from pgvector.psycopg import register_vector
    from pgvector import HalfVector
    load_dotenv(ROOT / ".env")
    dsn = os.environ.get("DATABASE_URL", "dbname=askmydoc_v2")

    units = [json.loads(l) for l in open(ROOT / "data/processed/units.jsonl")]
    chunks = []
    for u in units:
        if u.get("searchable"):
            chunks.extend(chunk_c(u))          # same order as the Stage 4 embedding run
    E = np.load(EMB_FILE)
    assert E.shape[0] == len(chunks), f"embedding rows {E.shape[0]} != chunks {len(chunks)} - ordering would be wrong"
    print(f"{len(chunks)} chunks, embeddings {E.shape} ({E.dtype})")

    with psycopg.connect(dsn, autocommit=False) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("TRUNCATE chunks")
            sql = ("INSERT INTO chunks (chunk_id, unit_id, doc_type, version, unit_kind, header, body, char_start, char_end, "
                   "parent_start, parent_end, embedding) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)")
            t0 = time.time()
            batch = []
            for i, (c, v) in enumerate(zip(chunks, E)):
                batch.append((c["chunk_id"], c["unit_id"], c["doc_type"], version_of(c), unit_kind(c), c["header"], c["text"],
                              c["char_start"], c["char_end"], c["parent_start"], c["parent_end"], HalfVector(v.astype(np.float32))))
                if len(batch) == 500:
                    cur.executemany(sql, batch); batch = []
                    if (i // 500) % 10 == 0:
                        print(f"  inserted {i+1}/{len(chunks)}  ({time.time()-t0:.0f}s)")
            if batch:
                cur.executemany(sql, batch)
        conn.commit()
        print("rows loaded; analysing ...")
        conn.execute("ANALYZE chunks")
        conn.commit()
        if not a.no_hnsw:
            print("building HNSW index (a few minutes) ...")
            conn.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw")
            conn.execute("CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)")
            conn.commit()
        n = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        print(f"done: {n} rows in chunks")


if __name__ == "__main__":
    main()
