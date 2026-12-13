"""Future task F1, item 3: independent AI review of the golden-set answer keys.

A second-opinion review by a model from a different vendor (OpenAI)
reads each ANSWER row's expected answer against the full text of its gold source units and reports:
  * unsupported claims in the key (the key says something the source text does not support)
  * missing points (important content in the source that the key leaves out)
  * whether the question is ambiguous or the key is too narrow/wide
It does NOT decide legal truth beyond the provided text. Flagged rows are triaged manually.

Run locally (needs OPENAI_API_KEY in .env):
  python scripts/review_golden_set_with_llm.py --dry-run          # print one prompt, no API call
  python scripts/review_golden_set_with_llm.py                    # review all ANSWER rows
  python scripts/review_golden_set_with_llm.py --model gpt-4o --only Q94 Q81
Output: eval/results/golden_review_openai.json  and  eval/results/golden_review_flags.md
"""
import argparse, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_UNIT_CHARS = 6000

SYSTEM = (
    "You are a careful reviewer checking an answer key for a retrieval-augmented question-answering test. "
    "You are given a user question, the expected answer (key points) written by someone else, and the full text of the source "
    "sections the key cites. Judge ONLY against the provided source text; do not use outside legal knowledge to add facts. "
    "Return strict JSON."
)

TEMPLATE = """QUESTION (asked by a user with role '{role}'):
{question}

EXPECTED ANSWER (key points to be checked):
{expected}

CITED SOURCE TEXT:
{sources}

Tasks:
1. For each distinct claim in the expected answer, say whether the cited source text SUPPORTS it.
2. List any important points in the cited source text that directly answer the question but are MISSING from the expected answer.
3. Say whether the question is AMBIGUOUS (could reasonably be answered from other sections or different Acts) and why.
4. If the question is casual wording, say whether the expected answer is still the right one.

Return JSON with keys:
  "unsupported_claims": [strings],
  "missing_points": [strings],
  "ambiguous": true/false,
  "ambiguity_note": string,
  "verdict": one of "OK", "MINOR_ISSUE", "NEEDS_FIX",
  "explanation": short string
"""


def load():
    units = {}
    for l in open(ROOT / "data/processed/units.jsonl"):
        x = json.loads(l); units[x["unit_id"]] = x
    G = [json.loads(l) for l in open(ROOT / "eval/golden_set.jsonl")]
    return units, G


def sources_text(g, units):
    parts = []
    ev = {e["unit_id"]: [] for e in g.get("evidence", [])}
    for e in g.get("evidence", []):
        ev[e["unit_id"]].append(e["quote"])
    for uid in g["gold_unit_ids"]:
        u = units.get(uid)
        if not u:
            continue
        if uid.startswith("cuad:"):
            body = "\n...\n".join(ev.get(uid, [])) or u["text"][:1500]
            parts.append(f"[{uid}] (contract; expert-labelled clause text)\n{body}")
        else:
            t = re.sub(r"\n{3,}", "\n\n", u["text"])
            parts.append(f"[{uid}]\n{t[:MAX_UNIT_CHARS]}")
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    units, G = load()
    rows = [g for g in G if g["expected_behaviour"] == "ANSWER" and (not a.only or g["id"] in a.only)]
    if a.dry_run:
        g = rows[0]
        print(SYSTEM, "\n\n", TEMPLATE.format(role=g["role"], question=g["question"], expected=g["expected_answer"], sources=sources_text(g, units))[:3500])
        print(f"\n[dry run] would review {len(rows)} rows with model {a.model}")
        return
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT / ".env")
    client = OpenAI()
    out = {}
    for n, g in enumerate(rows, 1):
        prompt = TEMPLATE.format(role=g["role"], question=g["question"], expected=g["expected_answer"], sources=sources_text(g, units))
        for attempt in range(5):
            try:
                r = client.chat.completions.create(model=a.model, temperature=0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
                out[g["id"]] = json.loads(r.choices[0].message.content)
                break
            except Exception as e:
                print(f"  retry {attempt+1} {g['id']}: {type(e).__name__}: {e}")
                time.sleep(2 ** attempt)
        else:
            out[g["id"]] = {"verdict": "ERROR"}
        print(f"[{n}/{len(rows)}] {g['id']}: {out[g['id']].get('verdict')}")
    res = ROOT / "eval/results"
    res.mkdir(exist_ok=True)
    json.dump(out, open(res / "golden_review_openai.json", "w"), indent=2)
    flagged = {k: v for k, v in out.items() if v.get("verdict") != "OK"}
    byid = {g["id"]: g for g in G}
    md = [f"# Golden-set key review by {a.model} (independent vendor)\n", f"{len(out)} rows reviewed; {len(flagged)} not 'OK'.\n"]
    for k, v in flagged.items():
        md.append(f"## {k} - {v.get('verdict')}\n**Q:** {byid[k]['question']}\n\n**Key:** {byid[k]['expected_answer']}\n")
        md.append(f"- Unsupported: {v.get('unsupported_claims')}\n- Missing: {v.get('missing_points')}\n- Ambiguous: {v.get('ambiguous')} - {v.get('ambiguity_note')}\n- Explanation: {v.get('explanation')}\n")
    (res / "golden_review_flags.md").write_text("\n".join(md))
    print(f"done. {len(flagged)} flagged -> eval/results/golden_review_flags.md")


if __name__ == "__main__":
    main()
