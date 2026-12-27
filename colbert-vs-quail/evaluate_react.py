"""Same 10 reactions, same reports: Quail with the reaction as a second document vs written into the question. Writes results/react.json."""
import json, pathlib, numpy as np
Q = {q["id"]: q for q in json.load(open("data/rare_questions.json"))["questions"]}; IDS = list(json.load(open("data/rare_corpus.json"))["reports"])
A = json.load(open("results/rare.json")); D = pathlib.Path("results/quail_react_full"); col = lambda t, c: next(t[k] for k in t if k.split(".")[-1] == c)
def auc(y, s):
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True); r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]; n = y.sum(); return float((r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
def met(y, s): h = y[np.argsort(-s, kind="stable")]; n = h.sum(); return dict(auc=auc(y, s), ap=float((np.cumsum(h) / np.arange(1, len(h) + 1))[h].mean()), p10=float(h[:10].mean()))
out = {}
for k in [q["name"][6:] for q in json.load(open("results/quail_react_full/log.json")) if q["name"].startswith("score.") and "report" in q] if D.exists() else []:
    P = set(Q[k]["positives"]); y = np.array([i in P for i in IDS]); t = json.load(open(D / f"score.{k}.json")); z = dict(zip(map(str, col(t, "id")), map(float, col(t, "score")))); assert len(z) == len(IDS)
    r = dict(reaction=Q[k]["phrasings"]["keywords"], positives=len(P), m={m: {x: A[k]["m"][m][x] for x in ("auc", "ap", "p10")} for m in ("bm25", "shimmer", "small", "lateon", "quail")}); r["m"]["quail_one_doc"] = met(y, np.array([z[i] for i in IDS])); r["if_two_docs"] = A[k]["quail_if"]
    f = D / f"if.{k}.json"
    if f.exists(): yes = set(map(str, col(json.load(open(f)), "id"))); tp = len(yes & P); r["if_one_doc"] = dict(returned=len(yes), precision=tp / max(1, len(yes)), recall=tp / len(P), f1=2 * tp / (len(yes) + len(P)))
    out[k] = r
json.dump(out, open("results/react.json", "w"), indent=1); M = ["bm25", "shimmer", "small", "lateon", "quail", "quail_one_doc"]
print("auc/ap/p10"); [print(f'{r["reaction"]:36s}{r["positives"]:3d}', {m: "/".join(f"{v:.2f}" for v in r["m"][m].values()) for m in M}) for r in out.values()]
print("MEAN", {m: "/".join(f'{np.mean([r["m"][m][x] for r in out.values()]):.3f}' for x in ("auc", "ap", "p10")) for m in M})
for m in ("quail", "small"): d = np.array([r["m"]["quail_one_doc"]["auc"] - r["m"][m]["auc"] for r in out.values()]); b = np.random.default_rng(0).choice(d, (5000, len(d))).mean(1); print("one_doc minus", m, "auc", d.mean().round(3), "95%", np.percentile(b, [2.5, 97.5]).round(3), "wins", (d > 0).sum(), "of", len(d))
for f in ("if_two_docs", "if_one_doc"):
    R = [r for r in out.values() if f in r]; ret = sum(r[f]["returned"] for r in R); tp = sum(r[f]["recall"] * r["positives"] for r in R); print(f, len(R), "reactions: returned", ret, "correct", round(tp), "of", sum(r["positives"] for r in R), "mean F1", round(np.mean([r[f]["f1"] for r in R]), 3))
L = json.load(open(D / "log.json")); print("cost $", round(sum(e["report"]["usd_per_query"] for e in L if "report" in e), 3), "container s", L[-1]["finished_s"], "problems", [(e["name"], e.get("error", e.get("skipped"))) for e in L if "report" not in e])
