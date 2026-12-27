"""Score the 63 rare questions. Wording was fixed from the earlier 15-question test: keywords for the small model, question for LateOn.
Metrics use every document (nothing is tuned here). Writes results/rare.json."""
import json, pathlib, numpy as np
from bm25 import BM25
Q = json.load(open("data/rare_questions.json"))["questions"]; C = json.load(open("data/rare_corpus.json")); D = pathlib.Path("results/quail_rare_full")
S = {m: json.load(open(f"results/rare_{m}/scores.json")) for m in ("small", "lateon")}; FIX = dict(small="keywords", lateon="question")
load = lambda n: json.load(open(D / f"{n}.json")) if (D / f"{n}.json").exists() else None
col = lambda t, c: next(t[k] for k in t if k.split(".")[-1] == c)
def auc(y, s):
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True); r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]; n = y.sum(); return float((r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
def met(y, s):
    o = np.argsort(-s, kind="stable"); h = y[o]; n = h.sum(); k = max(1, round(.2 * len(y)))
    return dict(auc=auc(y, s), ap=float((np.cumsum(h) / np.arange(1, len(h) + 1))[h].mean()), p10=float(h[:10].mean()), found_in_top20pct=float(h[:k].sum() / n), best_f1=float((2 * np.cumsum(h) / (np.arange(1, len(h) + 1) + n)).max()))
index = {t: BM25(d.values()) for t, d in C.items()}; bm25 = lambda t, q: index[t].scores(q); SH = json.load(open("results/shimmer.json"))["rare_small"]["scores"]
R = load("score.reactions"); RX = {}
if R:
    for i, t, s in zip(col(R, "id"), col(R, "term_id"), col(R, "score")): RX.setdefault(str(t), {})[str(i)] = float(s)
J = load("if.reactions"); JP = set(zip(map(str, col(J, "id")), map(str, col(J, "term_id")))) if J else set()
out = {}
for q in Q:
    ids = list(C[q["corpus"]]); P = set(q["positives"]); y = np.array([i in P for i in ids]); r = dict(group=q["group"], corpus=q["corpus"], n=len(ids), positives=len(P), keywords=q["phrasings"]["keywords"])
    v = {f"{m}|{p}": np.array([S[m][q["id"]][p][i] for i in ids]) for m in S for p in q["phrasings"]}; v["small"], v["lateon"] = v["small|keywords"], v["lateon|question"]; v["bm25"] = bm25(q["corpus"], q["phrasings"]["keywords"]); v["shimmer"] = np.array([SH[q["id"]][i] for i in ids])
    if q["kind"] == "reaction": z = RX.get(q["id"].split(".")[-1]); yes = {a for a, b in JP if b == q["id"].split(".")[-1]} if J else None
    else: f = load("score." + q["id"]); z = dict(zip(map(str, col(f, "id")), map(float, col(f, "score")))) if f else None; g = load("if." + q["id"]); yes = set(map(str, col(g, "id"))) if g else None
    if z:
        v["quail"] = np.array([z[i] for i in ids]); k = max(1, round(.2 * len(ids)))
        for m in ("small", "lateon"): c = v[m]; keep = np.zeros(len(ids), bool); keep[np.argsort(-c, kind="stable")[:k]] = 1; v[f"{m}+quail"] = np.where(keep, 10 + v["quail"], (c - c.min()) / (np.ptp(c) + 1e-9))
    r["m"] = {k: met(y, s) for k, s in v.items()}
    if yes is not None: tp = len(yes & P); r["quail_if"] = dict(returned=len(yes), precision=tp / max(1, len(yes)), recall=tp / len(P), f1=2 * tp / (len(yes) + len(P)))
    out[q["id"]] = r
json.dump(out, open("results/rare.json", "w"), indent=1)
G = ["yes/no", "positive about X", "medical reaction"]; M = ["bm25", "shimmer", "small", "lateon", "quail", "small+quail", "lateon+quail"]
for g in G + ["ALL (each group counts equally)"]:
    print("\n" + g); 
    for m in M:
        a = {k: [np.mean([r["m"][m][k] for r in out.values() if r["group"] == h and m in r["m"]] or [np.nan]) for h in ([g] if g in G else G)] for k in ("auc", "ap", "p10", "found_in_top20pct", "best_f1")}; print(f"  {m:13s}", {k: round(float(np.mean(x)), 3) for k, x in a.items()})
print("\nper question: auc / ap / p10"); 
for k, r in out.items():
    if r["group"] != "medical reaction": print(f'{k:42s} {r["positives"]:4d}/{r["n"]}', {m: "/".join(f'{r["m"][m][x]:.2f}' for x in ("auc", "ap", "p10")) for m in M[:5] if m in r["m"]}, r.get("quail_if", ""))
print("\nwording, mean auc/ap by group"); [print(f"  {g:18s}", {f"{m}|{p}": "/".join(f'{np.mean([r["m"][f"{m}|{p}"][x] for r in out.values() if r["group"] == g]):.2f}' for x in ("auc", "ap")) for m in S for p in ("statement", "question", "keywords")}) for g in G]
rx = [r for r in out.values() if r["group"] == "medical reaction"]
if J: print("\nreactions AI.IF join: returned", len(JP), "of reference", sum(r["positives"] for r in rx), "mean precision", np.mean([r["quail_if"]["precision"] for r in rx if r["quail_if"]["returned"]]), "mean recall", np.mean([r["quail_if"]["recall"] for r in rx]))
for m in ("lateon", "bm25", "quail"): print("reactions where", m, "AP beats small:", sum(r["m"][m]["ap"] > r["m"]["small"]["ap"] for r in rx if m in r["m"]), "of", len(rx))
print("\nCOST"); log = json.load(open(D / "log.json")); u = lambda f: sum(e["report"]["usd_per_query"] for e in log if "report" in e and f(e["name"])); w = lambda f: sum(e["report"]["wall_s"] for e in log if "report" in e and f(e["name"]))
print("quail score.*: $", round(u(lambda n: n.startswith("score")), 4), "s", round(w(lambda n: n.startswith("score")), 1), "| if.*: $", round(u(lambda n: n.startswith("if")), 4), "| container s", log[-1]["finished_s"], "| boot", [round(e["report"]["boot_s"]) for e in log if e.get("report", {}).get("boot_s")])
for m in S: c = json.load(open(f"results/rare_{m}/timing.json")); t = sum(sum(x[k] for k in ("chunk_s", "encode_docs_s", "encode_queries_s", "score_s")) for x in c["corpora"].values()); print(m, "gpu s", round(t, 1), "$", round(t * .00015, 4), "| container s", round(c["function_s"]))
