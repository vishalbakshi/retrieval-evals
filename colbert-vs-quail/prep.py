"""Export QUAIL-B texts, questions and reference answers to data/*.json (no GPU)."""
import json, pathlib, dataclasses
import quail_b
from quail_b import predicates as P
OUT = pathlib.Path("data"); OUT.mkdir(exist_ok=True)
SF = 0.1
def table(name, col): return {r["id"]: r[col] for r in quail_b.load_table(name, scale_factor=SF).to_pylist()}
reviews, aspects = table("reviews", "body"), table("aspects", "aspect")
claims, evidence = table("claims", "claim"), table("evidence", "text")
b = quail_b.load_benchmark(only=[f"IMDB-{i}" for i in range(1, 16)] + [f"FEV-{i}" for i in range(1, 12)], scale_factor=SF)
truth = next(v for v in vars(b).values() if hasattr(v, "predicates"))
labels = {k.split("quailb.")[-1]: v for k, v in truth.predicates.items()}
print("collection", truth.collection_id, "| reference", truth.reference_model); print(*[(k, v.kind, v.table.num_rows) for k, v in labels.items()], sep="\n")
spec = {s.key.split("quailb.")[-1]: s for s in P.PREDICATES}
# Three phrasings per question. Fixed before looking at any score.
F = {
 "imdb.review.discusses_ending": ("This review discusses the ending of the movie.", "What did the reviewer think of the movie's ending?", "movie ending"),
 "imdb.review.mentions_named_actor": ("This review mentions an actor by name.", "Which actors does the reviewer name?", "actor names"),
 "imdb.review.mentions_positive_aspect": ("This review mentions at least one positive aspect of the movie.", "What did the reviewer like about the movie?", "movie positive aspects"),
}
questions = []
def add(qid, kind, corpus, phr, rel, n):
    questions.append(dict(id=qid, kind=kind, corpus=corpus, phrasings=dict(zip(("statement", "question", "keywords"), phr)), positives=sorted(rel), n_labeled=n))
for key, phr in F.items():
    t = labels[key].table.to_pylist(); add(key, "filter", "reviews", phr, [r["left_id"] for r in t if r["answer"]], len(t))
t = labels["imdb.review.discusses_aspect"].table.to_pylist()
for aid, a in aspects.items():
    rows = [r for r in t if r["right_id"] == aid]
    add(f"imdb.aspect.{a}", "aspect", "reviews", (f"This review discusses {a} of the movie.", f"What did the reviewer think of {a}?", a.removeprefix("the ")), [r["left_id"] for r in rows if r["answer"]], len(rows))
sup = {}
for r in labels["fever.passage.supports_claim"].table.to_pylist():
    if r["answer"]: sup.setdefault(r["left_id"], []).append(r["right_id"])
for cid, c in claims.items():
    questions.append(dict(id=f"fever.supports.{cid}", kind="claim", corpus="evidence", phrasings={"statement": c}, positives=sorted(sup.get(cid, [])), n_labeled=len(evidence)))
json.dump(dict(scale_factor=SF, collection_id=truth.collection_id, reference_model=truth.reference_model, original_prompts={k: spec[k].template for k in list(F) + ["imdb.review.discusses_aspect", "fever.passage.supports_claim"] if hasattr(spec[k], "template")}, questions=questions), open(OUT / "questions.json", "w"), indent=1)
json.dump(dict(reviews=reviews, evidence=evidence), open(OUT / "corpus.json", "w"), indent=0)
json.dump(dict(reviews=[dict(id=i, body=t) for i, t in reviews.items()], aspects=[dict(id=i, aspect=t) for i, t in aspects.items()]), open(OUT / "tables.json", "w"))      # input for quail_modal.py
for q in questions[:15]: print(f'{q["id"]:45s} labeled {q["n_labeled"]:5d}  yes {len(q["positives"])/max(1,q["n_labeled"]):.1%}')
c = [q for q in questions if q["kind"] == "claim"]; print("claims", len(c), "with support", sum(bool(q["positives"]) for q in c))
