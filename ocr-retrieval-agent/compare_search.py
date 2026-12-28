"""Save each search tool's top 4 passages for the 20 test questions to results/search.json.

    python apollo_chat.py index --kind float    # needed to compare index formats
    python compare_search.py index.pt
    python apollo_chat.py index                 # back to the 8-bit index that chat uses
"""
import json
import sys
from pathlib import Path

import torch

import apollo_chat as ac
from eval_search import bm25

if __name__ == "__main__":
    questions = json.loads(Path("questions.json").read_text())["test"]
    saved = torch.load(sys.argv[1] if len(sys.argv) > 1 else ac.INDEX, weights_only=True)
    if saved["kind"] != "float":
        raise SystemExit("Run 'python apollo_chat.py index --kind float' first.")
    floats, searcher = ac.unpack(saved["vecs"], "float"), ac.Searcher()
    tools = {"bm25": ("BM25", bm25(searcher.chunks), None)}
    for kind, name in (("int8", "ColBERT 8-bit"), ("float", "ColBERT float"), ("1bit", "ColBERT 1-bit")):
        packed = ac.pack(floats, kind)
        searcher.use(packed, kind)
        tools[kind] = name, {q["q"]: searcher.search(q["q"]) for q in questions}.get, packed["data"].nbytes
    out = {"questions": questions, "tools": [
        {"id": i, "name": name, "bytes": size, "top": [[[c["page"], c["text"]] for c in search(q["q"])] for q in questions]}
        for i, (name, search, size) in tools.items()]}
    Path("results/search.json").write_text(json.dumps(out, indent=1))
    for t in out["tools"]:
        print(t["name"], sum(any(p in q["pages"] for p, _ in top) for q, top in zip(questions, t["top"])), "of", len(questions))
