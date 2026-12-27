"""Simulate ColBERT -> Quail from saved scores: ColBERT keeps some reviews, Quail judges only those. No GPU.
Quail's cutoff and the adaptive ColBERT cut are picked on the 20% tuning reviews; metrics are on the other 80%.
ColBERT cost uses Modal's listed T4 price, $0.00015 per second."""
import json, sys, io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()): from compare import Q, S, dev, prf, load, col, ids, t, log, out, RUN, SUF
d = ~t; words = np.array([len(x["body"].split()) for x in json.load(open("data/tables.json"))["reviews"]]); assert [x["id"] for x in json.load(open("data/tables.json"))["reviews"]] == ids
T = json.load(open(f"results/{RUN}/timing.json"))["corpora"]["reviews"]; COLBERT = sum(T[k] for k in ("chunk_s", "encode_docs_s", "encode_queries_s", "score_s")) * 0.00015 / 15; rng = np.random.default_rng(0); rows = []
for q in Q:
    if q["kind"] == "claim": continue
    k = q["id"][5:]; P = set(q["positives"]); y = np.array([i in P for i in ids]); f = load("score." + k); z = dict(zip(col(f, "id"), col(f, "score"))); s = np.array([float(z[i]) for i in ids])
    c = np.array([S[q["id"]][out["imdb"][q["id"]]["chosen_phrasing"]][i] for i in ids]); usd = log["score." + k]["report"]["usd_per_query"]
    cut = max(np.quantile(s[d], np.linspace(0, .99, 100)), key=lambda x: prf(y[d], s[d] >= x)["f1"]); yes = s >= cut; order = np.argsort(-c, kind="stable"); perm = rng.permutation(len(ids))
    def ev(keep, name, colbert=True):
        m = prf(y[t], (keep & yes)[t]); share = words[keep].sum() / words.sum()
        rows.append(dict(question=k, base=float(y.mean()), method=name, kept=int(keep.sum()), kept_recall=float((keep & y)[t].sum() / y[t].sum()), of_quail_yes=float((keep & yes & y)[t].sum() / (yes & y)[t].sum()), usd=usd * share + (COLBERT if colbert else 0), **m))
    ev(np.ones(len(ids), bool), "Quail alone", False)
    for n in (500, 1000, 2000, 3000):
        a = np.zeros(len(ids), bool); a[order[:n]] = 1; ev(a, f"ColBERT top {n}"); b = np.zeros(len(ids), bool); b[perm[:n]] = 1; ev(b, f"random {n}", False)
    for r in (.8, .9, .95): ev(c >= np.quantile(c[d & y], 1 - r), f"ColBERT cut for {r:.0%}")
json.dump(rows, open(f"results/cascade{SUF}.json", "w"), indent=1)
qs = sorted({(r["base"], r["question"]) for r in rows}); rare = {q for b, q in qs if b < .2}; mid = {q for b, q in qs if .2 <= b < .5}
for title, grp in (("ALL 15", None), (f"RARE (<20% yes) {sorted(rare)}", rare), (f"MIDDLE (20-50%) {sorted(mid)}", mid), ("COMMON (>50%)", {q for b, q in qs if b >= .5})):
    print("\n" + title); print(f'{"method":22s} kept   F1   prec  recall  Quail-hits-kept   $/question  vs Quail')
    R = [r for r in rows if grp is None or r["question"] in grp]; full = np.mean([r["usd"] for r in R if r["method"] == "Quail alone"])
    for m in dict.fromkeys(r["method"] for r in R):
        g = [r for r in R if r["method"] == m]; A = lambda x: np.mean([r[x] for r in g]); print(f'{m:22s} {A("kept"):5.0f}  {A("f1"):.3f} {A("precision"):.3f} {A("recall"):.3f}   {A("of_quail_yes"):.3f}           {A("usd"):.4f}     {A("usd")/full:.0%}')
print("\nper question, ColBERT cut for 90%")
for r in rows:
    if r["method"] == "ColBERT cut for 90%": q0 = next(x for x in rows if x["question"] == r["question"] and x["method"] == "Quail alone"); print(f'{r["question"]:32s} yes {r["base"]:.2f} kept {r["kept"]:4d}  F1 {q0["f1"]:.2f} -> {r["f1"]:.2f}')
