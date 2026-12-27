"""Is the frustration result real? Break the 76 YES rows down by who is speaking, and rescore on customer messages only. Writes results/frustration_check.json."""
import json, numpy as np, quail_b
from collections import Counter
J = lambda p: json.load(open(p)); k = "support.message.customer_frustrated"; q = next(q for q in J("data/rare_questions.json")["questions"] if q["id"] == k); pos = set(q["positives"])
R = quail_b.load_table("support_messages", scale_factor=0.1).to_pylist(); role = {r["id"]: r["role"] for r in R}; txt = {r["id"]: r["content"] or "" for r in R}
S = {m: J(f"results/rare_{m}/scores.json")[k][p] for m, p in (("small", "keywords"), ("lateon", "question"))}; f = J(f"results/quail_rare_full/score.{k}.json"); S["quail"] = dict(zip(f["d.id"], map(float, f["score"])))
def auc(y, s):
    _, inv, c = np.unique(s, return_inverse=True, return_counts=True); r = (np.cumsum(c) - (c - 1) / 2)[inv]; n = y.sum(); return float((r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
print("all rows", Counter(role.values())); print("YES rows by speaker", Counter(role[i] for i in pos))
short = [i for i in pos if len(txt[i].split()) <= 3]; print("YES rows with 3 words or fewer", len(short), Counter(txt[i].strip() for i in short).most_common(8))
for r in sorted(set(role.values())): print(r, [txt[i][:110] for i in sorted(pos) if role[i] == r][:6])
out = dict(yes_by_role=Counter(role[i] for i in pos), yes_short=len(short), subsets={})
for name, keep in dict(all=lambda i: True, customer=lambda i: role[i] == "user", not_tool=lambda i: role[i] != "tool", agent=lambda i: role[i] == "assistant").items():
    ids = [i for i in role if keep(i)]; y = np.array([i in pos for i in ids]); o = dict(rows=len(ids), yes=int(y.sum()))
    for m, s in S.items(): v = np.array([s[i] for i in ids]); o[m] = dict(auc=round(auc(y, v), 3), right_in_25=int(y[np.argsort(-v, kind="stable")[:25]].sum()))
    out["subsets"][name] = o; print(name, o)
json.dump(out, open("results/frustration_check.json", "w"), indent=1)
