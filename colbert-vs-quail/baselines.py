"""No-GPU baselines on the same test split: BM25 (plain word matching), Shimmer (its trained replacement) and review length. Writes results/full/baselines.json."""
import json, sys, io, contextlib, numpy as np
from bm25 import BM25
sys.argv = ["x", "full"]
with contextlib.redirect_stdout(io.StringIO()): from evaluate import Q, S, dev, auc, ap, out
C = json.load(open("data/corpus.json")); SH = json.load(open("results/shimmer.json"))["full"]["scores"]
b = BM25(C["reviews"].values()); f, L = b.scores, b.length; ids = list(C["reviews"]); t = np.array([not dev(i) for i in ids]); res = {}; acc = []
print(f'{"":28s} ColBERT kw/ques |  BM25 kw/ques  | length | corr(ColBERT kw, length)')
for q in Q:
    if q["kind"] == "claim": continue
    pos = set(q["positives"]); y = np.array([i in pos for i in ids]); p = q["phrasings"]; c = {k: np.array([S[q["id"]][k][i] for i in ids]) for k in p}
    r = [auc(y[t], c["keywords"][t]), auc(y[t], c["question"][t]), auc(y[t], f(p["keywords"])[t]), auc(y[t], f(p["question"])[t]), auc(y[t], L[t].astype(float))]
    r += [float(np.corrcoef(np.argsort(np.argsort(c["keywords"])), np.argsort(np.argsort(L)))[0, 1])]
    r += [ap(y[t], c["keywords"][t]), ap(y[t], f(p["keywords"])[t])]; z = np.array([SH[q["id"]][i] for i in ids]); r += [auc(y[t], z[t]), ap(y[t], z[t])]
    acc.append(r); res[q["id"]] = dict(zip(("colbert_kw_auc", "colbert_q_auc", "bm25_kw_auc", "bm25_q_auc", "length_auc", "rank_corr_length", "colbert_kw_ap", "bm25_kw_ap", "shimmer_kw_auc", "shimmer_kw_ap"), r))
    print(f'{q["id"][5:33]:28s}  {r[0]:.3f}  {r[1]:.3f}   | {r[2]:.3f}  {r[3]:.3f} | {r[4]:.3f} | {r[5]:.2f}')
print("MEAN", dict(zip(("colbert_kw", "colbert_q", "bm25_kw", "bm25_q", "length", "corr", "colbert_kw_ap", "bm25_kw_ap", "shimmer_kw", "shimmer_kw_ap"), np.mean(acc, 0).round(3))))
fe = BM25(C["evidence"].values()).scores; eid = list(C["evidence"]); src = {}
import quail_b; src = {r["id"]: (r["evidence_wiki_url"], r["label"]) for r in quail_b.load_table("claims", scale_factor=0.1).to_pylist()}
cl = [q for q in Q if q["kind"] == "claim"]; n = np.array([len(q["positives"]) for q in cl if q["positives"]])
print("FEVER passages marked as supporting, per claim: median", np.median(n), "max", n.max(), "| claims with more than 5:", int((n > 5).sum()), "of", len(n))
for name, sc in (("ColBERT", lambda q: np.array([S[q["id"]]["statement"][e] for e in eid])), ("BM25", lambda q: fe(q["phrasings"]["statement"]))):
    H = [];
    for q in cl:
        u, lab = src[q["id"].split(".")[-1]]
        if u not in eid: continue
        s = sc(q); H.append(int((s > s[eid.index(u)]).sum()) + 1)
    H = np.array(H); res["fever_" + name] = dict(claims=len(H), top1=float((H == 1).mean()), top5=float((H <= 5).mean()), mrr=float((1 / H).mean()))
    print(name, "finds the human-chosen Wikipedia page:", res["fever_" + name])
json.dump(res, open("results/full/baselines.json", "w"), indent=1)
x = max((q for q in cl), key=lambda q: len(q["positives"])); print("most positives:", x["phrasings"]["statement"], len(x["positives"]), x["positives"][:8])
