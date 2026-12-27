"""Export the 63 rare QUAIL-B questions (<20% matches). Writes data/rare_{corpus,questions,quail}.json."""
import json, random, collections, quail_b
from quail_b import predicates as P
spec = {s.key.replace("quailb.", ""): s for s in P.PREDICATES}
def truth(ids): b = quail_b.load_benchmark(only=ids, scale_factor=0.1); return {k.replace("quailb.", ""): v for k, v in next(v for v in vars(b).values() if hasattr(v, "predicates")).predicates.items()}
fam = lambda p: [q for q in quail_b.queries.queries() if q.rsplit("-", 1)[0] == p]
T = {}; [T.update(truth(fam(p))) for p in ("SUPPORT", "LEP", "SALES", "FEV", "IMDB", "BIO")]
ph = {  # statement, question, keywords. Fixed before looking at any score.
 "support.message.customer_frustrated": ("The customer expresses frustration with the agent.", "Is the customer frustrated with the agent?", "frustrated customer complaint"),
 "lepard.excerpt.reasoning_does_not_apply": ("The cited case's reasoning does not apply here.", "Does the court say the cited case does not apply here?", "cited case distinguishable inapplicable"),
 "sales.call.customer_commits": ("The customer commits to buying.", "Does the customer agree to buy?", "customer agrees to sign contract"),
 "sales.call.rep_offers_discount": ("The sales rep offers the customer a discount.", "Does the sales rep offer a discount?", "discount price concession"),
 "fever.claim.contains_date": ("This claim contains a specific date or year.", "What date or year is mentioned?", "date year")}
score = {"support.message.customer_frustrated": "Does the customer express frustration or dissatisfaction with the agent in this message?", "lepard.excerpt.reasoning_does_not_apply": "Does this excerpt argue that the cited case's reasoning does not apply here?",
 "sales.call.customer_commits": "Does the customer commit to buying in this sales call?", "sales.call.rep_offers_discount": "Does the sales rep offer the customer a discount or another price concession in this sales call?", "fever.claim.contains_date": "Does this claim contain a specific date or year?"}
corpus, qs, sql, tabs = {}, [], [], {}
lit = lambda s: "'" + s.replace("'", "''") + "'"
def table(s, side="left"):
    d = [v for v in (getattr(s, f) for f in s.__dataclass_fields__) if isinstance(v, str)]; t, c = (s.left_source, s.left_column) if hasattr(s, "left_source") else (d[6], d[7]); return t, c
def add(id, kind, t, phr, pos, n, group): qs.append(dict(id=id, kind=kind, group=group, corpus=t, phrasings=dict(zip(("statement", "question", "keywords"), phr)), positives=sorted(pos), n_labeled=n))
def reg(t, c):
    if t not in corpus:
        rows = quail_b.load_table(t, scale_factor=0.1).select(["id", c]).to_pylist(); corpus[t] = {str(r["id"]): r[c] for r in rows}; tabs[t] = [dict(id=str(r["id"]), text=r[c]) for r in rows]
for k, p in ph.items():
    s = spec[k]; t, c = table(s); reg(t, c); L = T[k].table.to_pylist(); lab = {str(r["left_id"]) for r in L}; assert lab == set(corpus[t]), (k, len(lab), len(corpus[t]))
    add(k, "filter", t, p, [str(r["left_id"]) for r in L if r["answer"]], len(L), "yes/no"); tpl = next(v for v in vars(s).values() if isinstance(v, str) and "{0}" in v) if hasattr(s, "__dict__") else s.template
    sql += [(f"if.{k}", f"SELECT d.id FROM {t} d WHERE AI.IF(PROMPT({lit(tpl)}, d.text))"), (f"score.{k}", f"SELECT d.id, AI.SCORE(PROMPT({lit(score[k] + ' {0}')}, d.text)) AS score FROM {t} d")]
A = {r["id"]: r["aspect"] for r in quail_b.load_table("aspects", scale_factor=0.1).to_pylist()}; reg("reviews", "body"); by = collections.defaultdict(list)
for r in T["imdb.review.positive_sentiment_about_aspect"].table.to_pylist():
    if r["answer"]: by[r["right_id"]].append(r["left_id"])
for a, name in A.items():
    if len(by[a]) / 5000 >= .2: continue
    x = name.removeprefix("the "); k = f"imdb.positive.{name}"; add(k, "aspect", "reviews", (f"The reviewer liked {name} of the movie.", f"Did the reviewer like {name}?", f"great {x}"), by[a], 5000, "positive about X")
    sql.append((f"score.{k}", f"SELECT d.id, AI.SCORE(PROMPT({lit(f'Does this review express positive sentiment about {name} of the movie? ' + '{0}')}, d.text)) AS score FROM reviews d"))
s = spec["biodex.report.experienced_reaction"]; reg("reports", "report"); terms = {str(r["id"]): r["term"] for r in quail_b.load_table("terms", scale_factor=0.1).select(["id", "term"]).to_pylist()}; by = collections.defaultdict(list)
for r in T["biodex.report.experienced_reaction"].table.to_pylist():
    if r["answer"]: by[str(r["right_id"])].append(str(r["left_id"]))
pick = random.Random(0).sample(sorted(k for k, v in by.items() if 5 <= len(v) < 100), 50); tabs["picked_terms"] = [dict(id=k, text=terms[k]) for k in pick]
for k in pick: add(f"biodex.reaction.{k}", "reaction", "reports", (f"The patient experienced {terms[k]}.", f"Did the patient experience {terms[k]}?", terms[k]), by[k], 500, "medical reaction")
q = "Did the patient in the report in DOCUMENT {0} experience the reaction in DOCUMENT {1}?"
sql += [("score.reactions", f"SELECT d.id, t.id AS term_id, AI.SCORE(PROMPT({lit(q)}, d.text, t.text)) AS score FROM reports d CROSS JOIN picked_terms t"),
        ("if.reactions", f"SELECT d.id, t.id AS term_id FROM reports d JOIN picked_terms t ON AI.IF(PROMPT({lit('Does the medical report in DOCUMENT {0} describe the reaction in DOCUMENT {1} as something the patient experienced?')}, d.text, t.text))")]
json.dump(corpus, open("data/rare_corpus.json", "w")); json.dump(dict(questions=qs), open("data/rare_questions.json", "w"), indent=1); json.dump(dict(tables=tabs, sql=sql), open("data/rare_quail.json", "w"))
print(len(qs), "questions,", len(sql), "Quail queries"); [print(t, len(d), "docs", sum(len(x.split()) for x in d.values()), "words") for t, d in corpus.items()]
for q in qs[:16]: print(q["id"], len(q["positives"]), f'{len(q["positives"])/q["n_labeled"]:.1%}', q["phrasings"])
