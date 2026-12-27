"""Local checks: is the join result believable, and what F1 do Quail's scores give with a cutoff chosen the way ColBERT's was?"""
import json, sys, io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()): from compare import Q, S, dev, prf, load, col, pairs, aspects, ids, t, log, out
from collections import Counter
truth = {(i, aspects[q["id"].split(".", 2)[2]]) for q in Q if q["kind"] == "aspect" for i in q["positives"]}
print("reference pairs", len(truth), "| join returned", len(pairs), "| correct", len(pairs & truth), "| reviews with any match", len({a for a, _ in pairs}))
print("returned per aspect", Counter({v: k for k, v in aspects.items()}[b] for _, b in pairs).most_common())
print(log["if.aspects"]["plan"][-1300:]); print({k: v for k, v in log["if.aspects"]["report"].items() if "document" in k or "row" in k or "pair" in k or "warn" in k.lower()})
d = ~t; R = []
print("F1 with a cutoff picked on the 20% tuning reviews: ColBERT | Quail AI.SCORE | Quail score >= 0.5")
for q in Q:
    if q["kind"] == "claim": continue
    k = q["id"][5:]; y = np.array([i in set(q["positives"]) for i in ids]); f = load("score." + k); z = dict(zip(col(f, "id"), col(f, "score"))); s = np.array([float(z[i]) for i in ids])
    cut = max(np.quantile(s[d], np.linspace(0, .99, 100)), key=lambda c: prf(y[d], s[d] >= c)["f1"]); m = out["imdb"][q["id"]]
    r = (m["phrasings"][m["chosen_phrasing"]]["test"]["at_dev_cutoff"]["f1"], prf(y[t], s[t] >= cut)["f1"], prf(y[t], s[t] >= .5)["f1"], m["say_yes_to_all_f1"]); R.append(r)
    print(f"{k:32s} {r[0]:.2f} | {r[1]:.2f} | {r[2]:.2f}   score range {s.min():.3f}..{s.max():.3f} cutoff {cut:.4f}")
print("MEAN", np.mean(R, 0).round(3), "(last = say yes to everything)")
