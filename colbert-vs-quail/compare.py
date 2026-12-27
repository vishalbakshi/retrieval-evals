"""ColBERT vs Quail on the same held-out reviews. Writes results/comparison.json."""
import json, os, sys, io, contextlib, pathlib, numpy as np
RUN = os.environ.get("COLBERT_RUN", "full"); SUF = "" if RUN == "full" else f"_{RUN}"      # which ColBERT run to compare
sys.argv = ["x", RUN]
with contextlib.redirect_stdout(io.StringIO()): from evaluate import Q, S, dev, auc, ap, prf, out
D = pathlib.Path("results/quail_full"); log = {e["name"]: e for e in json.load(open(D / "log.json"))}
load = lambda n: json.load(open(D / f"{n}.json")) if (D / f"{n}.json").exists() else None
col = lambda t, *names: next(t[c] for c in t if c.split(".")[-1] in names)
aspects = {a["aspect"]: a["id"] for a in json.load(open("data/tables.json"))["aspects"]}
J = load("if.aspects"); pairs = set(zip(col(J, "id"), col(J, "aspect_id"))) if J else None
ids = list(S[Q[0]["id"]]["keywords"]); t = np.array([not dev(i) for i in ids]); res = {}
print(f'{"question (held-out reviews)":32s} yes% |  F1: ColB Quail | rank: ColB Quail |   AP: ColB Quail | P@25 ColB Quail | P@50 ColB Quail')
for q in Q:
    if q["kind"] == "claim": continue
    k = q["id"][5:]; pos = set(q["positives"]); y = np.array([i in pos for i in ids])
    m = out["imdb"][q["id"]]; c = m["phrasings"][m["chosen_phrasing"]]["test"]; r = dict(base=m["base_rate"], colbert=c)
    if q["kind"] == "aspect": yes = {a for a, b in pairs if b == aspects[k.split(".", 1)[1]]} if pairs is not None else None
    else: f = load("if." + k); yes = set(col(f, "id")) if f else None
    if yes is not None: r["quail_if"] = prf(y[t], np.array([i in yes for i in ids])[t])
    sc = load("score." + k)
    if sc:
        z = dict(zip(col(sc, "id"), col(sc, "score"))); s = np.array([float(z[i]) for i in ids]); o = np.argsort(-s[t], kind="stable")
        r["quail_score"] = dict(auc=auc(y[t], s[t]), ap=ap(y[t], s[t]), distinct_scores=len(set(s)), **{f"p@{n}": float(y[t][o][:n].mean()) for n in (25, 50, 100)})
    res[q["id"]] = r; a, b = r.get("quail_if", {}), r.get("quail_score", {}); g = lambda d, x: f"{d.get(x, float('nan')):.2f}"
    print(f'{k:32s} {r["base"]:.2f} |  {c["at_dev_cutoff"]["f1"]:.2f}  {g(a,"f1")}  |  {c["auc"]:.2f}  {g(b,"auc")}  |  {c["ap"]:.2f}  {g(b,"ap")}  |  {c["p@25"]:.2f}  {g(b,"p@25")}  |  {c["p@50"]:.2f}  {g(b,"p@50")}')
M = lambda f: round(float(np.mean([f(r) for r in res.values()])), 3)
try: print("MEAN", dict(f1_colbert=M(lambda r: r["colbert"]["at_dev_cutoff"]["f1"]), f1_quail=M(lambda r: r["quail_if"]["f1"]), auc_colbert=M(lambda r: r["colbert"]["auc"]), auc_quail=M(lambda r: r["quail_score"]["auc"]), ap_colbert=M(lambda r: r["colbert"]["ap"]), ap_quail=M(lambda r: r["quail_score"]["ap"]), p25_colbert=M(lambda r: r["colbert"]["p@25"]), p25_quail=M(lambda r: r["quail_score"]["p@25"])))
except KeyError as e: print("incomplete:", e)
print("\nQuail timing"); 
for n, e in log.items():
    r = e.get("report", {}); print(f'{n:36s} start {e["started_s"]:7.1f} end {e["finished_s"]:7.1f}', {k: (round(r[k], 5) if isinstance(r.get(k), float) else r.get(k)) for k in ("wall_s", "boot_s", "boot_kind", "fresh_tokens", "cached_tokens", "usd_per_query")}, (e.get("error") or e.get("skipped") or "")[:200])
json.dump(dict(questions=res, quail_timing={n: dict(started_s=e["started_s"], finished_s=e["finished_s"], report=e.get("report")) for n, e in log.items()}, colbert_timing=json.load(open(f"results/{RUN}/timing.json"))), open(f"results/comparison{SUF}.json", "w"), indent=1, default=str)
