"""Permission + version + login tests against the real Postgres index.
Skipped automatically if the database is not reachable. Run:  pytest tests/test_permissions_db.py -q
"""
import random, sys, pathlib
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

psycopg = pytest.importorskip("psycopg")
from src.retrieval import search as S            # noqa: E402
from src.auth import auth as A                   # noqa: E402

try:
    with S.session("compliance") as c:
        N = c.execute("SELECT count(*) FROM chunks").fetchone()[0]
except Exception as e:                           # database not set up
    pytest.skip(f"database not available: {e}", allow_module_level=True)

QV = [random.Random(1).uniform(-1, 1) for _ in range(3072)]
ROLES = ["external", "adviser", "compliance"]


@pytest.mark.parametrize("role", ROLES)
def test_rls_hides_rows_even_without_a_where_clause(role):
    with S.session(role) as c:
        seen = {r[0] for r in c.execute("SELECT DISTINCT doc_type FROM chunks").fetchall()}
    assert seen == set(S.ALLOWED_TYPES[role])


def test_no_role_means_no_rows():
    import psycopg as pg
    with pg.connect(S.app_dsn()) as c:
        assert c.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0


@pytest.mark.parametrize("role", ROLES)
def test_search_never_returns_restricted_types(role):
    q = "who is liable if the shop does not deliver and what does the contract say about termination or tax on interest"
    with S.session(role) as c:
        for fn in (lambda: S.dense(c, role, QV, 50), lambda: S.sparse(c, role, q, 50), lambda: S.hybrid(c, role, q, QV, 20)):
            res = fn()
            assert res and all(r["doc_type"] in S.ALLOWED_TYPES[role] for r in res)


def test_current_law_is_the_default_and_history_switches_enacted_on():
    q_now = "what are the section 75 price limits"
    q_hist = "what were the section 75 price limits as first passed"
    with S.session("external") as c:
        now = S.hybrid(c, "external", q_now, QV, 50)
        hist = S.hybrid(c, "external", q_hist, QV, 50)
    assert all(r["version"] != "enacted" for r in now)
    assert any(r["version"] == "enacted" for r in hist)


def test_login_and_token():
    tok = A.login("external", "demo-external")
    assert tok and A.role_from_token(tok) == "external"
    assert A.login("external", "wrong-password") is None
    import jwt
    with pytest.raises(jwt.InvalidTokenError):
        A.role_from_token(tok[:-3] + "abc")      # tampered signature
