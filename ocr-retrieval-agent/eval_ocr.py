"""Score OCR output against NASA's retyped text. That text is never indexed.

    python eval_ocr.py pages.jsonl [more.jsonl ...]

Pages are matched by shared word triples, not by page number. The retyped text
has typos of its own, so a perfect OCR would not score exactly zero errors.
"""
import html
import re
import sys
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from apollo_chat import load_pages

REFERENCE = Path("data/reference/a11transcript_tec.html")
CODES = ("CDR", "CMP", "LMP", "CC")
# Days run 00 to 08. Requiring the 0 stops "REV 15 04 07 49 19" from being read shifted.
STAMP = re.compile(r"(?<!\d)(0\d) (\d\d) (\d\d) (\d\d|--)(?!\d)")
ENTRY = re.compile(STAMP.pattern + r"\W{0,4}([A-Z]{1,6})?\b")


def clean(text):
    """Drop markup and layout, keep every word, digit and punctuation mark."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    text = re.sub(r"[*#|$`\\{}]|_(?=\w)|:?-{3,}:?", " ", text)
    text = re.sub(r"\((TRANQ|EVA|COLUMBIA|EAGLE)\)", " ", text)  # often added by the retypist
    text = re.sub(r"(\w)-\s*\n\s*([a-z])", r"\1\2", text)        # words split across lines
    for a, b in {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
                 "\u2013": "-", "\u2014": "--", "\u2026": "..."}.items():
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text).strip()


def body(text):
    """Remove the running header, which the retyped text lays out differently."""
    text = re.sub(r"APOLLO 11 AIR-TO-GROUND VOICE TRANSCRIPTION", " ", text)
    text = re.sub(r"\(GOSS NET ?\d\)|Tape \d+/\d+|Page \d+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def reference_pages():
    raw = REFERENCE.read_text("latin-1")
    parts = re.split(r"\(GO[SD]S NET ?\d\)\s*Tape[^<]*?Pa[g6]e (\d+)", raw)
    return {int(n): body(clean(t)) for n, t in zip(parts[1::2], parts[2::2])}


def triples(text):
    w = re.findall(r"\w+", text.lower())
    return set(zip(w, w[1:], w[2:]))


def match(text, ref_triples):
    mine = triples(text)
    best = max(ref_triples, key=lambda n: len(mine & ref_triples[n]))
    return best, len(mine & ref_triples[best]) / max(1, len(mine))


def entries(text):
    return [(" ".join(m.groups()[:4]), m.group(5) or "") for m in ENTRY.finditer(text)]


def spoken(text):
    """{timestamp: words}, skipping stamps that appear twice on the page."""
    marks, out = list(STAMP.finditer(text)), {}
    for m, after in zip(marks, marks[1:] + [None]):
        words = text[m.end():after.start() if after else len(text)]
        words = re.sub(r"\((TRANQ|EAGLE|COLUMBIA|EVA)\)", "", words)
        words = re.sub(r"^\W*[A-Z:']{1,6}\b", "", words).strip().lower()
        stamp = " ".join(m.groups())
        out[stamp] = None if stamp in out else words
    return out


def slipped(ref, got):
    """Stamps whose words belong to a neighbouring row, and how many were compared."""
    r, g = spoken(ref), spoken(got)
    keys, bad, compared = list(r), [], 0
    for i, k in enumerate(keys):
        if r[k] and g.get(k):
            compared += 1
            near = [r[n] for n in keys[max(0, i - 2):i + 3] if n != k and r[n]]
            if fuzz.ratio(r[k], g[k]) < 60 and any(fuzz.ratio(n, g[k]) > 85 for n in near):
                bad.append(k)
    return bad, compared


def aligned(ref, got):
    """Yield (ref item, OCR item or None) from the cheapest alignment."""
    for op in Levenshtein.opcodes(ref, got):
        for k in range(op.src_start, op.src_end):
            j = op.dest_start + k - op.src_start
            yield k, j if op.tag != "delete" and j < op.dest_end else None


def score(path):
    refs = reference_pages()
    ref_triples = {n: triples(t) for n, t in refs.items()}
    tot = dict(err=0, chars=0, ts=0, ts_ok=0, extra=0, slip=0, rows=0)
    codes = {c: [0, 0] for c in CODES}
    print(f"\n{path}\n page  ref  overlap    CER  timestamps  speakers")
    unmatched = []
    for page, raw in sorted(load_pages(Path(path)).items()):
        text = body(clean(raw))
        ref_n, overlap = match(text, ref_triples)
        if overlap < 0.5:
            unmatched.append(page)
            continue
        ref = refs[ref_n]
        err = Levenshtein.distance(ref, text)
        r, g = entries(ref), entries(text)
        ts_ok = sp_ok = sp = 0
        for i, j in aligned([e[0] for e in r], [e[0] for e in g]):
            ts_ok += j is not None and r[i][0] == g[j][0]
            if r[i][1] in codes:
                sp += 1
                codes[r[i][1]][1] += 1
                if j is not None and g[j][1] == r[i][1]:
                    sp_ok += 1
                    codes[r[i][1]][0] += 1
                elif j is not None or "-v" in sys.argv:
                    print(f"        speaker: {r[i]} read as {g[j] if j is not None else None}")
            if j is None or r[i][0] != g[j][0]:
                print(f"        timestamp: {r[i][0]} read as {g[j][0] if j is not None else 'missing'}")
        slips, rows = slipped(ref, text)
        tot["slip"] += len(slips); tot["rows"] += rows
        if slips:
            print(f"        words on the wrong row at: {', '.join(slips)}")
        tot["err"] += err; tot["chars"] += len(ref)
        tot["ts"] += len(r); tot["ts_ok"] += ts_ok; tot["extra"] += max(0, len(g) - len(r))
        print(f"{page:5}{ref_n:5}{overlap:9.0%}{err / max(1, len(ref)):7.2%}{ts_ok:8}/{len(r)}{sp_ok:7}/{sp}")
    ok, n = (sum(v[i] for v in codes.values()) for i in (0, 1))
    print(f"  ALL  CER {tot['err'] / max(1, tot['chars']):.2%} | timestamps {tot['ts_ok']}/{tot['ts']}"
          f" ({tot['extra']} extra) | speakers {ok}/{n} | "
          + ", ".join(f"{c} {a}/{b}" for c, (a, b) in codes.items()))
    print(f"       words attached to the wrong timestamp: {tot['slip']}/{tot['rows']}")
    if unmatched:
        print(f"  Not scored, no matching page in the retyped text: {unmatched}")


if __name__ == "__main__":
    for p in [a for a in sys.argv[1:] if a != "-v"] or ["pages.jsonl"]:
        score(p)
