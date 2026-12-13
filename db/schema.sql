-- AskMyDoc v2 - Stage 5 schema (PostgreSQL + pgvector)
-- Run:  psql askmydoc_v2 -f db/schema.sql
-- Re-runnable: drops and recreates the application tables (embeddings are re-loaded by scripts/load_index.py).

CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS query_traces;
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS app_users;

-- ---------------------------------------------------------------- users (demo login, Stage 6)
-- password hashes are created by scripts/seed_users.py (never store plain passwords)
CREATE TABLE app_users (
    username      text PRIMARY KEY,
    password_hash text NOT NULL,
    role          text NOT NULL CHECK (role IN ('external', 'adviser', 'compliance'))
);

-- ---------------------------------------------------------------- chunks
-- one row per chunk (Stage 3 chunker C, structure-aware); embedding = openai text-embedding-3-large (3072 dims)
-- stored as halfvec (16-bit) because HNSW indexes support at most 2000 dims for vector but 4000 for halfvec.
CREATE TABLE chunks (
    chunk_id      text PRIMARY KEY,
    unit_id       text NOT NULL,
    doc_type      text NOT NULL CHECK (doc_type IN ('statute', 'guidance', 'contract')),
    version       text NOT NULL,                      -- 'current' | 'enacted' | 'as filed' | 'guidance'
    unit_kind     text NOT NULL,                      -- 'section' | 'schedule' | 'page' | 'contract'
    header        text NOT NULL DEFAULT '',           -- heading path / contract title
    body          text NOT NULL,                      -- raw chunk text
    char_start    integer NOT NULL,
    char_end      integer NOT NULL,
    parent_start  integer NOT NULL,
    parent_end    integer NOT NULL,
    embedding     halfvec(3072) NOT NULL,             -- embedding of header + body ("enriched" variant)
    fts           tsvector GENERATED ALWAYS AS (
                      to_tsvector('english', coalesce(header, '') || ' ' || body)
                  ) STORED
);

CREATE INDEX chunks_doc_type_version_idx ON chunks (doc_type, version);
CREATE INDEX chunks_unit_idx             ON chunks (unit_id);
CREATE INDEX chunks_fts_idx              ON chunks USING gin (fts);
-- approximate nearest-neighbour index (built after bulk load by scripts/load_index.py)

-- ---------------------------------------------------------------- Row-Level Security (defence in depth)
-- The application sets  SET LOCAL app.role = '<role>'  inside every request transaction.
-- Even a query that forgets its own WHERE clause can then only see rows the role may see.
-- NOTE: PostgreSQL superusers (e.g. your Mac login on Homebrew) and table owners BYPASS row-level security.
-- So the search code must connect as the limited role 'askmydoc_app' (created below), never as the owner.
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;

CREATE OR REPLACE FUNCTION role_may_see(doc text) RETURNS boolean
LANGUAGE sql STABLE AS $$
    SELECT CASE current_setting('app.role', true)
        WHEN 'compliance' THEN true
        WHEN 'adviser'    THEN doc IN ('statute', 'guidance')
        WHEN 'external'   THEN doc = 'statute'
        ELSE false                                   -- no role set = no rows
    END
$$;

CREATE POLICY chunks_read ON chunks FOR SELECT USING (role_may_see(doc_type));

-- ---------------------------------------------------------------- limited application role (RLS applies to it)
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'askmydoc_app') THEN
        CREATE ROLE askmydoc_app LOGIN;              -- local development: no password needed over the local socket
    END IF;
END
$$;
GRANT SELECT ON chunks, app_users TO askmydoc_app;

-- ---------------------------------------------------------------- query traces (Stage 13 uses these)
CREATE TABLE query_traces (
    id            bigserial PRIMARY KEY,
    created_at    timestamptz NOT NULL DEFAULT now(),
    username      text,
    role          text,
    question      text,
    version_mode  text,
    retrieved_ids text[],
    scores        double precision[],
    latency_ms    integer
);
GRANT INSERT ON query_traces TO askmydoc_app;
GRANT USAGE, SELECT ON SEQUENCE query_traces_id_seq TO askmydoc_app;
