"""Demo login (Option B): username + password -> signed token (JWT) carrying the role.

The search layer never trusts a role sent by the user; it reads it from a verified token.
Production would replace this with company SSO (Microsoft Entra ID / Okta); the filtering logic would not change.
"""
import os, time
import bcrypt, jwt, psycopg

ALGO = "HS256"
TOKEN_TTL_SECONDS = 3600


def _secret():
    s = os.environ.get("JWT_SECRET")
    if not s:
        s = "dev-only-secret-change-me"      # development fallback; set JWT_SECRET in .env for anything shared
    return s


def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def check_password(pw: str, hashed: str) -> bool:
    return bcrypt.checkpw(pw.encode(), hashed.encode())


def login(username: str, password: str, dsn: str = "dbname=askmydoc_v2 user=askmydoc_app"):
    """Return a signed token if the credentials are valid, else None."""
    with psycopg.connect(dsn) as conn:
        row = conn.execute("SELECT password_hash, role FROM app_users WHERE username = %s", [username]).fetchone()
    if not row or not check_password(password, row[0]):
        return None
    return jwt.encode({"sub": username, "role": row[1], "exp": int(time.time()) + TOKEN_TTL_SECONDS}, _secret(), algorithm=ALGO)


def role_from_token(token: str) -> str:
    """Verify the signature and expiry; raise jwt.InvalidTokenError on any problem."""
    return jwt.decode(token, _secret(), algorithms=[ALGO])["role"]
