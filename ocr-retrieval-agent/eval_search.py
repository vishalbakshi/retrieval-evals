"""How often is the right page in the top 4?

    python eval_search.py practice      # compare index formats and BM25
    python eval_search.py test          # score index.pt, as chat uses it

Choices such as the index format were made on 'practice' only.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import torch

import apollo_chat as ac

K = 4


def bm25(chunks, k1=1.5, b=0.75):
    docs = [Counter(re.findall(r"\w+", c["text"].lower())) for c in chunks]
    size = [sum(d.values()) for d in docs]
    mean, df = sum(size) / len(size), Counter(w for d in docs for w in d)

    def search(query, k=K):
        words = re.findall(r"\w+", query.lower())
        scores = [sum(math.log(1 + (len(docs) - df[w] + .5) / (df[w] + .5)) * d[w] * (k1 + 1)
                      / (d[w] + k1 * (1 - b + b * n / mean)) for w in words if w in d)
                  for d, n in zip(docs, size)]
        return [chunks[i] for i in sorted(range(len(docs)), key=lambda i: -scores[i])[:k]]
    return search


def find_text(query):
    """What the find_text tool returns when given just the timestamp."""
    stamp = re.search(r"\d\d \d\d \d\d \d\d", query)
    text = ac.make_tools(None, PAGES)["find_text"](stamp[0]) if stamp else ""
    return [{"page": int(p)} for p in re.findall(r"^\[page (\d+)\]", text, re.M)][:K]


def report(name, search, questions):
    hits, misses = Counter(), []
    for q in questions:
        pages = [c["page"] for c in search(q["q"])]
        good = any(p in q["pages"] for p in pages)
        hits[q["type"]] += good
        if not good:
            misses.append(f"      missed: {q['q']} (page {q['pages'][0]}, got {pages})")
    total = Counter(q["type"] for q in questions)
    print(f"{name:14}" + "  ".join(f"{t} {hits[t]}/{total[t]}" for t in total)
          + f"  all {sum(hits.values())}/{len(questions)}")
    print("\n".join(misses))


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    questions = json.loads(Path("questions.json").read_text())[split]
    PAGES = ac.clean_pages()
    searcher = ac.Searcher()
    if split == "practice":
        saved = torch.load(ac.INDEX, weights_only=True)
        if saved["kind"] != "float":
            sys.exit("Run 'python apollo_chat.py index --kind float' first, to compare from floats.")
        flat, base = ac.unpack(saved["vecs"], "float"), []
        for kind in ("float", "int8", "1bit"):
            packed = ac.pack(flat, kind)
            searcher.use(packed, kind)
            top = [{(c["page"], c["text"]) for c in searcher.search(q["q"])} for q in questions]
            base = base or top
            same = sum(len(a & b) for a, b in zip(base, top)) / sum(map(len, base))
            report(kind, searcher.search, questions)
            print(f"      {packed['data'].nbytes / 1e6:.1f} MB of vectors, {same:.0%} same results as float")
    else:
        report("ColBERT", searcher.search, questions)
    report("BM25", bm25(searcher.chunks), questions)
    report("find_text", find_text, [q for q in questions if q["type"] == "timestamp"])
