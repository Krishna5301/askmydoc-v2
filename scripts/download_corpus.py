"""
download_corpus.py - fetch the AskMyDoc v2 evaluation corpus.

Sources (all openly licensed - see data/SOURCES.md):
  1. UK legislation (legislation.gov.uk, Open Government Licence v3.0)
     - current revised text + enacted text, as CLML XML
  2. HMRC internal manuals (GOV.UK, Open Government Licence v3.0)
     - crawled page by page, main content saved as HTML + plain text
  3. CUAD v1 contracts with expert clause labels (CC BY 4.0)

Run from the v2/ folder:
    pip install requests beautifulsoup4
    python scripts/download_corpus.py            # everything
    python scripts/download_corpus.py --only legislation
    python scripts/download_corpus.py --max-pages 300   # cap per HMRC manual

Re-running is safe: files that already exist are skipped.
A manifest (data/raw/manifest.csv) records every file, its source URL,
licence, size and SHA-256 so the corpus is reproducible.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
import time
import zipfile
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "manifest.csv"

HEADERS = {"User-Agent": "AskMyDoc-v2-research/0.1 (portfolio RAG evaluation project)"}
DELAY = 0.4  # seconds between requests - be polite to public services

OGL = "Open Government Licence v3.0"
CC_BY = "CC BY 4.0"

# ---------------------------------------------------------------------------
# What to download
# ---------------------------------------------------------------------------

# (folder name, legislation.gov.uk path, title)
LEGISLATION = [
    ("consumer_credit_act_1974", "ukpga/1974/39", "Consumer Credit Act 1974"),
    ("insurance_act_2015", "ukpga/2015/4", "Insurance Act 2015"),
    ("consumer_insurance_act_2012", "ukpga/2012/6",
     "Consumer Insurance (Disclosure and Representations) Act 2012"),
    ("consumer_rights_act_2015", "ukpga/2015/15", "Consumer Rights Act 2015"),
]
# For each Act we fetch: current revised version and the enacted version
# (gives two dated versions of the same law - used for time-aware tests).
LEG_VERSIONS = {"current": "data.xml", "enacted": "enacted/data.xml"}

# GOV.UK HMRC manuals to crawl (slug under /hmrc-internal-manuals/)
HMRC_MANUALS = [
    "debt-management-and-banking",
    "savings-and-investment-manual",
]

CUAD_URLS = [
    # Official Zenodo release (DOI 10.5281/zenodo.4595826, CC BY 4.0, ~106 MB):
    # 510 contract PDFs + TXTs, master clauses CSV, SQuAD-style JSON
    "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1",
    # Fallback: GitHub copy (SQuAD-style JSON incl. full contract text)
    "https://github.com/TheAtticusProject/cuad/raw/main/data.zip",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

session = requests.Session()
session.headers.update(HEADERS)


def get(url: str, retries: int = 3, **kw) -> requests.Response:
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, timeout=60, **kw)
            if r.status_code == 429:
                wait = 5 * attempt
                print(f"  rate limited, waiting {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            time.sleep(DELAY)
            return r
        except requests.RequestException as e:
            if attempt == retries:
                raise
            print(f"  retry {attempt} for {url}: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError(url)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_manifest_rows: list[dict] = []


def record(path: Path, url: str, source: str, licence: str, title: str = "") -> None:
    _manifest_rows.append({
        "file": str(path.relative_to(RAW)),
        "source": source,
        "title": title,
        "url": url,
        "licence": licence,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })


def write_manifest() -> None:
    if not _manifest_rows:
        return
    existing = {}
    if MANIFEST.exists():
        with open(MANIFEST, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing[row["file"]] = row
    for row in _manifest_rows:
        existing[row["file"]] = {k: str(v) for k, v in row.items()}
    fields = list(_manifest_rows[0].keys())
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key in sorted(existing):
            w.writerow(existing[key])
    print(f"\nManifest: {MANIFEST} ({len(existing)} files)")


# ---------------------------------------------------------------------------
# 1. Legislation
# ---------------------------------------------------------------------------

def download_legislation() -> None:
    print("\n=== Legislation (legislation.gov.uk) ===")
    for folder, path, title in LEGISLATION:
        out_dir = RAW / "legislation" / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        for version, suffix in LEG_VERSIONS.items():
            out = out_dir / f"{version}.xml"
            url = f"https://www.legislation.gov.uk/{path}/{suffix}"
            if out.exists() and out.stat().st_size > 0:
                print(f"  skip (exists) {out.name} - {title}")
            else:
                print(f"  {title} [{version}] <- {url}")
                r = get(url)
                out.write_bytes(r.content)
            record(out, url, "legislation.gov.uk", OGL, f"{title} ({version})")


# ---------------------------------------------------------------------------
# 2. HMRC internal manuals (crawl)
# ---------------------------------------------------------------------------

def _extract_main(html: str) -> tuple[str, str, list[str]]:
    """Return (title, main_html, links) from a GOV.UK manual page."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    main = soup.find("main") or soup.body or soup
    links = [a.get("href", "") for a in main.find_all("a")]
    return title, str(main), links


def download_hmrc(max_pages: int) -> None:
    print("\n=== HMRC internal manuals (GOV.UK) ===")
    for manual in HMRC_MANUALS:
        prefix = f"/hmrc-internal-manuals/{manual}"
        out_dir = RAW / "hmrc_manuals" / manual
        out_dir.mkdir(parents=True, exist_ok=True)
        queue: deque[str] = deque([prefix])
        seen: set[str] = set()
        saved = 0
        while queue and saved < max_pages:
            path = queue.popleft()
            if path in seen:
                continue
            seen.add(path)
            slug = path.rstrip("/").split("/")[-1] if path != prefix else "_index"
            out_html = out_dir / f"{slug}.html"
            out_txt = out_dir / f"{slug}.txt"
            url = urljoin("https://www.gov.uk", path)

            if out_html.exists():
                html = out_html.read_text(encoding="utf-8")
                _, _, links = _extract_main(html)
            else:
                try:
                    r = get(url)
                except requests.RequestException as e:
                    print(f"  failed {url}: {e}")
                    continue
                title, main_html, links = _extract_main(r.text)
                out_html.write_text(main_html, encoding="utf-8")
                text = BeautifulSoup(main_html, "html.parser").get_text("\n", strip=True)
                out_txt.write_text(f"{title}\n{url}\n\n{text}", encoding="utf-8")
            record(out_html, url, "GOV.UK HMRC manual", OGL, f"{manual}/{slug}")
            saved += 1
            if saved % 25 == 0:
                print(f"  {manual}: {saved} pages")

            for href in links:
                p = urlparse(urljoin(url, href)).path.rstrip("/")
                if p.startswith(prefix) and p not in seen and "/updates" not in p:
                    queue.append(p)
        print(f"  {manual}: done, {saved} pages (cap {max_pages})")


# ---------------------------------------------------------------------------
# 3. CUAD
# ---------------------------------------------------------------------------

def download_cuad() -> None:
    print("\n=== CUAD v1 (The Atticus Project) ===")
    out_dir = RAW / "cuad"
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / ".complete"
    if marker.exists():
        print("  skip (exists)")
        for f in sorted(out_dir.rglob("*")):
            if f.is_file() and f.name != ".complete":
                record(f, "see SOURCES.md", "CUAD v1", CC_BY, f.name)
        return
    zip_path = out_dir / "_download.zip"
    for url in CUAD_URLS:
        try:
            print(f"  trying {url}")
            # Stream large file to disk; generous read timeout for slow servers
            with session.get(url, stream=True, timeout=(15, 300)) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                done = 0
                with open(zip_path, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
                        done += len(block)
                        if total:
                            print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="")
                print()
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(out_dir)
            zip_path.unlink()
            for f in sorted(out_dir.rglob("*")):
                if f.is_file():
                    record(f, url, "CUAD v1", CC_BY, f.name)
            marker.write_text(url)
            print(f"  extracted to {out_dir}")
            return
        except (requests.RequestException, zipfile.BadZipFile) as e:
            print(f"  failed: {e}")
    print("  CUAD download failed from all sources - download manually from "
          "https://www.atticusprojectai.org/cuad and unzip into data/raw/cuad/")


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["legislation", "hmrc", "cuad"])
    ap.add_argument("--max-pages", type=int, default=400,
                    help="max pages per HMRC manual (default 400)")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    try:
        if args.only in (None, "legislation"):
            download_legislation()
        if args.only in (None, "hmrc"):
            download_hmrc(args.max_pages)
        if args.only in (None, "cuad"):
            download_cuad()
    finally:
        write_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
