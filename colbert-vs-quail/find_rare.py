"""List every yes/no question in QUAIL-B with its share of matches. No GPU. Writes data/all_questions.json."""
import json, sys, collections, numpy as np, quail_b
from concurrent.futures import ThreadPoolExecutor
from quail_b import predicates as P
import pyarrow.compute as pc
spec = {s.key: s for s in P.PREDICATES}; pre = collections.defaultdict(list)
for i in quail_b.queries(include_privacy=True) if callable(quail_b.queries) else quail_b.queries.queries(include_privacy=True): pre[i.rsplit("-", 1)[0]].append(i)
print({k: len(v) for k, v in pre.items()}, "total", sum(map(len, pre.values())))
def load(p):
    for sf in (0.1, 1.0):
        try:
            b = quail_b.load_benchmark(only=pre[p], scale_factor=sf); return p, sf, next(v for v in vars(b).values() if hasattr(v, "predicates")), None
        except Exception as e: err = f"{type(e).__name__}: {str(e)[:200]}"
    return p, None, None, err
rows = []
with ThreadPoolExecutor(4) as ex:
    for p, sf, truth, err in ex.map(load, pre):
        if err: print("FAILED", p, err); continue
        for key, L in truth.predicates.items():
            s = spec.get(key); n = L.table.num_rows; r = dict(set=p, sf=sf, key=key.replace("quailb.", ""), kind=L.kind, n=n, sources=L.source_rows, prompt=str(L.predicate.get("template"))[:400], policy=getattr(s, "source_policy", None))
            if L.kind in ("filter", "join"):
                y = np.asarray(L.table.column("answer").to_pylist(), bool); r["yes"] = float(y.mean())
                if L.kind == "join":
                    for side in ("left", "right"):
                        c = collections.Counter(L.table.column(side + "_id").to_pylist()); h = collections.Counter(np.asarray(L.table.column(side + "_id").to_pylist(), object)[y]); v = np.array([h[k] / c[k] for k in c]); cnt = np.array([h[k] for k in c])
                        r[side] = dict(items=len(c), rows_each=int(np.median(list(c.values()))), median_rate=float(np.median(v)), median_matches=float(np.median(cnt)), with_5plus=int((cnt >= 5).sum()), with_5plus_under20pct=int(((cnt >= 5) & (v < .2)).sum()))
            elif L.kind == "classify": r["labels"] = {k: round(v / n, 4) for k, v in collections.Counter(L.table.column("label").to_pylist()).most_common()}
            rows.append(r)
json.dump(rows, open("data/all_questions.json", "w"), indent=1)
print("\nFILTERS"); [print(f'{r["yes"]:6.1%} of {r["n"]:6d}  {r["key"]}') for r in sorted((r for r in rows if r["kind"] == "filter"), key=lambda r: r["yes"])]
print("\nJOINS"); [print(f'{r["yes"]:7.2%} of {r["n"]:8d}  {r["key"]} [{r["policy"]}]\n     left {r["left"]}\n     right {r["right"]}') for r in sorted((r for r in rows if r["kind"] == "join"), key=lambda r: r["yes"])]
print("\nCLASSIFY"); [print(r["key"], r["n"], list(r["labels"].items())[:14]) for r in rows if r["kind"] == "classify"]
print("\nother kinds", collections.Counter(r["kind"] for r in rows))
