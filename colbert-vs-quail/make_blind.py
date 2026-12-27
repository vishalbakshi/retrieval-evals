"""Blind copies of both tools' top 25 for the 5 rare yes/no questions. ColBERT and Quail only, not BM25 or Shimmer. Row numbers are shuffled; the mapping stays in results/claude_labels/map.json."""
import json, re, random, sys, pathlib
B = pathlib.Path(sys.argv[1]); d = json.loads(re.search(r'application/json">(.*?)</script>', open("explorers/side_by_side.html").read(), re.S).group(1)); M = {}
SQL = dict(json.load(open("data/rare_quail.json"))["sql"])
for q in d["questions"]:
    if q["group"] != "Rare yes/no (5)": continue
    ids = sorted({r[0] for t in q["tools"][2:4] for r in t["top"]}); random.Random("blind" + q["id"]).shuffle(ids); n = q["id"].split(".")[-1]
    M[q["id"]] = {f"{i+1:03d}": x for i, x in enumerate(ids)}
    (B / f"{n}.txt").write_text("\n".join(f"===== ROW {i+1:03d} =====\n{d['docs'][q['corpus']][x].strip()}" for i, x in enumerate(ids)))
    print("\n", n, len(ids), "rows", (B / f"{n}.txt").stat().st_size, "bytes", (B / f"{n}.txt").read_text().count("\n"), "lines"); print(SQL["if." + q["id"]])
json.dump(M, open("results/claude_labels/map.json", "w"), indent=1)
