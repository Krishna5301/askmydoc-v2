"""Stage 3 chunking strategies for AskMyDoc v2.

Every chunk is a dict:
  chunk_id, unit_id, doc_type, text, char_start, char_end (offsets into the unit text),
  header (heading path string, kept separate so it can be embedded or not),
  parent_start, parent_end (offsets of the parent window in the unit text).

Sizes: 1 token ~ 4 characters (approximation; exact tokeniser is chosen in Stage 4).
"""
import re

CHARS_PER_TOKEN = 4
V1_MAX, V1_OVERLAP = 500, 75                 # v1 baseline: 500 characters, 15% overlap
B_MAX = 400 * CHARS_PER_TOKEN                # 1600 chars
STATUTE_MAX = 400 * CHARS_PER_TOKEN
HMRC_MAX = 500 * CHARS_PER_TOKEN
CONTRACT_MAX = 400 * CHARS_PER_TOKEN
CONTRACT_OVERLAP = int(CONTRACT_MAX * 0.12)
CONTRACT_PARENT = 1500 * CHARS_PER_TOKEN

SEPS = ["\n\n", "\n", ". ", " "]
SUBSECTION = re.compile(r"(?:(?<=[.;:—]\s)|(?<=\n))\(\d+[A-Z]*\)\s+[A-Z]")
HEADING = re.compile(r"(?=\n## )")
CLAUSE = re.compile(r"(?<=[.;]\s)(?=\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z])")


def _pieces(text, s, e, sep):
    """Contiguous spans of text[s:e] cut after every occurrence of sep (str)."""
    spans, cur = [], s
    while True:
        i = text.find(sep, cur, e)
        if i == -1 or i + len(sep) >= e:
            break
        spans.append((cur, i + len(sep)))
        cur = i + len(sep)
    spans.append((cur, e))
    return spans


def _regex_pieces(text, s, e, pattern):
    cuts = [m.start() for m in pattern.finditer(text, s, e) if s < m.start() < e]
    bounds = [s] + cuts + [e]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _merge(spans, max_chars):
    out, cur = [], None
    for a, b in spans:
        if cur is None:
            cur = [a, b]
        elif b - cur[0] <= max_chars:
            cur[1] = b
        else:
            out.append(tuple(cur))
            cur = [a, b]
    if cur:
        out.append(tuple(cur))
    return out


def recursive_spans(text, s, e, max_chars, seps=SEPS):
    if e - s <= max_chars:
        return [(s, e)]
    for sep in seps:
        parts = _pieces(text, s, e, sep)
        if len(parts) > 1:
            fine = []
            for a, b in parts:
                fine.extend(recursive_spans(text, a, b, max_chars, seps[seps.index(sep) + 1:] or [" "]) if b - a > max_chars else [(a, b)])
            return _merge(fine, max_chars)
    return [(s + i, min(s + i + max_chars, e)) for i in range(0, e - s, max_chars)]  # hard cut


def _with_overlap(spans, overlap):
    out = []
    for i, (a, b) in enumerate(spans):
        out.append((max(spans[i - 1][0], a - overlap) if i and overlap else a, b))
    return out


def _mk(unit, spans, header, parent_fn=None, tag=""):
    chunks = []
    t = unit["text"]
    for i, (a, b) in enumerate(spans):
        ps, pe = parent_fn(a, b) if parent_fn else (0, len(t))
        chunks.append({"chunk_id": f"{unit['unit_id']}#{tag}{i}", "unit_id": unit["unit_id"],
                       "doc_type": unit["doc_type"], "text": t[a:b], "char_start": a, "char_end": b,
                       "header": header, "parent_start": ps, "parent_end": pe})
    return chunks


def _header(unit):
    hp = unit.get("heading_path") or []
    if unit["doc_type"] == "contract":
        return unit.get("title", "")
    return " > ".join(hp[-3:]) if hp else unit.get("title", "")


def chunk_v1(unit):
    t = unit["text"]
    sp = recursive_spans(t, 0, len(t), V1_MAX, ["\n\n", "\n", " "])
    return _mk(unit, _with_overlap(sp, V1_OVERLAP), "", tag="v1_")


def chunk_b(unit):
    t = unit["text"]
    sp = recursive_spans(t, 0, len(t), B_MAX)
    return _mk(unit, _with_overlap(sp, int(B_MAX * 0.15)), "", tag="b_")


def chunk_c(unit):
    t, dt = unit["text"], unit["doc_type"]
    hdr = _header(unit)
    if dt == "statute":
        if len(t) <= STATUTE_MAX:
            sp = [(0, len(t))]
        else:
            parts = _regex_pieces(t, 0, len(t), SUBSECTION)
            fine = []
            for a, b in parts:
                fine.extend(recursive_spans(t, a, b, STATUTE_MAX) if b - a > STATUTE_MAX else [(a, b)])
            sp = _merge(fine, STATUTE_MAX)
        return _mk(unit, sp, hdr, tag="c_")
    if dt == "guidance":
        if len(t) <= HMRC_MAX:
            sp = [(0, len(t))]
        else:
            parts = _regex_pieces(t, 0, len(t), HEADING)
            fine = []
            for a, b in parts:
                fine.extend(recursive_spans(t, a, b, HMRC_MAX) if b - a > HMRC_MAX else [(a, b)])
            sp = _merge(fine, HMRC_MAX)
        return _mk(unit, sp, hdr, tag="c_")
    # contract: clause-aware pieces, then merge to size, then overlap; parent = larger window
    parts = _regex_pieces(t, 0, len(t), CLAUSE)
    fine = []
    for a, b in parts:
        fine.extend(recursive_spans(t, a, b, CONTRACT_MAX) if b - a > CONTRACT_MAX else [(a, b)])
    sp = _with_overlap(_merge(fine, CONTRACT_MAX), CONTRACT_OVERLAP)

    def parent(a, b):
        mid = (a + b) // 2
        ps = max(0, mid - CONTRACT_PARENT // 2)
        return ps, min(len(t), ps + CONTRACT_PARENT)
    return _mk(unit, sp, hdr, parent_fn=parent, tag="c_")


STRATEGIES = {"v1_baseline": chunk_v1, "B_recursive_400tok": chunk_b, "C_structure_aware": chunk_c}
