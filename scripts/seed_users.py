"""Seed three DEMO users (development only - fixed demo passwords, never use real credentials here).

  external   / demo-external    -> statutes only
  adviser    / demo-adviser     -> statutes + HMRC guidance
  compliance / demo-compliance  -> statutes + HMRC guidance + contracts

Run as the database owner (your Mac user):  python scripts/seed_users.py
"""
import sys
from pathlib import Path
import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.auth.auth import hash_password  # noqa: E402

DEMO = [("external", "demo-external", "external"), ("adviser", "demo-adviser", "adviser"), ("compliance", "demo-compliance", "compliance")]

with psycopg.connect("dbname=askmydoc_v2") as conn:
    for user, pw, role in DEMO:
        conn.execute("INSERT INTO app_users (username, password_hash, role) VALUES (%s,%s,%s) "
                     "ON CONFLICT (username) DO UPDATE SET password_hash = EXCLUDED.password_hash, role = EXCLUDED.role",
                     [user, hash_password(pw), role])
    conn.commit()
    print("seeded:", [u for u, _, _ in DEMO])
