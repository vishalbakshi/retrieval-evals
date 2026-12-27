"""Compare ColBERT scores with QUAIL-B's reference answers. Writes results/<run>/metrics.json."""
import json, sys, hashlib, numpy as np
run = sys.argv[1] if len(sys.argv) > 1 else "full"
Q = json.load(open("data/questions.json"))["questions"]; S = json.load(open(f"results/{run}/scores.json"))
dev = lambda i: int(hashlib.sha256(i.encode()).hexdigest(), 16) % 5 == 0          # fixed 20% used only to choose phrasing and cutoff
def auc(y, s):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s): m = s == v; r[m] = r[m].mean()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
def ap(y, s): h = y[np.argsort(-s, kind="stable")]; return float((np.cumsum(h) / np.arange(1, len(h) + 1))[h].mean())
def prf(y, p): t = (y & p).sum(); P, R = t / max(1, p.sum()), t / max(1, y.sum()); return dict(precision=float(P), recall=float(R), f1=float(2 * P * R / max(1e-9, P + R)))
out = dict(imdb={}, fever={})
for q in Q:
    if q["kind"] == "claim": continue
    pos = set(q["positives"]); ids = list(next(iter(S[q["id"]].values()))); y = np.array([i in pos for i in ids]); d = np.array([dev(i) for i in ids]); ph = {}
    for p, sc in S[q["id"]].items():
        s = np.array([sc[i] for i in ids]); cut = max(np.quantile(s[d], np.linspace(0, .99, 100)), key=lambda c: prf(y[d], s[d] >= c)["f1"])
        o = np.argsort(-s[~d], kind="stable"); yt = y[~d][o]
        ph[p] = dict(dev_ap=ap(y[d], s[d]), test=dict(auc=auc(y[~d], s[~d]), ap=ap(y[~d], s[~d]), **{f"p@{k}": float(yt[:k].mean()) for k in (25, 50, 100)}, at_dev_cutoff=prf(y[~d], s[~d] >= cut)))
    b = max(ph, key=lambda p: ph[p]["dev_ap"]); base = float(y[~d].mean())
    out["imdb"][q["id"]] = dict(base_rate=base, say_yes_to_all_f1=2 * base / (1 + base), chosen_phrasing=b, phrasings=ph)
R = []
for q in Q:
    if q["kind"] != "claim" or not q["positives"] or q["id"] not in S: continue
    sc = S[q["id"]]["statement"]; rank = sorted(sc, key=sc.get, reverse=True); pos = set(q["positives"]); R.append((1 / (1 + min(rank.index(x) for x in pos)), *[len(pos & set(rank[:k])) / len(pos) for k in (1, 5, 10)], rank[0] in pos))
R = np.array(R, float); out["fever"] = {} if not len(R) else dict(claims=len(R), mrr=R[:, 0].mean(), recall_at_1=R[:, 1].mean(), recall_at_5=R[:, 2].mean(), recall_at_10=R[:, 3].mean(), top1_correct=R[:, 4].mean())
json.dump(out, open(f"results/{run}/metrics.json", "w"), indent=1)
print(f'{"IMDB question (test split)":34s} base  | AUC stmt ques keyw | chosen    AP   P@25  P@50 | F1   (all-yes F1)')
for k, v in out["imdb"].items():
    t = v["phrasings"][v["chosen_phrasing"]]["test"]; a = [v["phrasings"][p]["test"]["auc"] for p in ("statement", "question", "keywords")]
    print(f'{k[5:]:34s} {v["base_rate"]:.2f}  | {a[0]:.3f} {a[1]:.3f} {a[2]:.3f} | {v["chosen_phrasing"]:9s} {t["ap"]:.2f}  {t["p@25"]:.2f}  {t["p@50"]:.2f} | {t["at_dev_cutoff"]["f1"]:.2f} ({v["say_yes_to_all_f1"]:.2f})')
print("mean AUC", {p: round(float(np.mean([v["phrasings"][p]["test"]["auc"] for v in out["imdb"].values()])), 3) for p in ("statement", "question", "keywords")}); print("FEVER", {k: round(float(v), 3) for k, v in out["fever"].items()})
