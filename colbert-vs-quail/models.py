"""Three ColBERT models side by side, with a paired bootstrap over reviews. Writes results/models.json."""
import json, numpy as np
from evaluate import dev, auc
M = {r: (json.load(open(f"results/{r}/metrics.json"))["imdb"], json.load(open(f"results/{r}/scores.json"))) for r in ("full", "lateon", "mlateon")}
Q = [q for q in json.load(open("data/questions.json"))["questions"] if q["kind"] != "claim"]; o = {}
for q in Q:
    b = len(q["positives"]) / 5000; g = "rare" if b < .2 else "middle" if b < .5 else "common"
    o[q["id"]] = dict(group=g, **{r: dict(phrasing=m[q["id"]]["chosen_phrasing"], **m[q["id"]]["phrasings"][m[q["id"]]["chosen_phrasing"]]["test"]) for r, (m, _) in M.items()})
json.dump(o, open("results/models.json", "w"), indent=1)
for g in ("rare", "middle", "common", "all"):
    R = [v for v in o.values() if g in (v["group"], "all")]; print(f"{g:7s}", {r: {k: round(float(np.mean([v[r][k] if k != "f1" else v[r]["at_dev_cutoff"]["f1"] for v in R])), 3) for k in ("auc", "ap", "p@25", "p@100", "f1")} for r in M})
rng = np.random.default_rng(0); ids = [i for i in next(iter(M["full"][1].values()))["keywords"] if not dev(i)]; D = {r: [] for r in ("lateon", "mlateon")}
Y = [np.array([i in s for i in ids]) for s in (set(q["positives"]) for q in Q)]; S = {r: [np.array([sc[q["id"]][o[q["id"]][r]["phrasing"]][i] for i in ids]) for q in Q] for r, (_, sc) in M.items()}
def fast(y, s): r = np.empty(len(s)); r[np.argsort(s)] = np.arange(1, len(s) + 1); n = y.sum(); return (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
for _ in range(200):
    k = rng.integers(0, len(ids), len(ids)); a = {r: np.mean([fast(y[k], s[k]) for y, s in zip(Y, S[r])]) for r in M}
    for r in D: D[r].append(a[r] - a["full"])
print("mean AUC gain over the small model, 95% interval:", {r: np.percentile(v, [2.5, 50, 97.5]).round(3).tolist() for r, v in D.items()})
print("questions where it beats the small model:", {r: sum(v[r]["auc"] > v["full"]["auc"] for v in o.values()) for r in D}, "of 15")
