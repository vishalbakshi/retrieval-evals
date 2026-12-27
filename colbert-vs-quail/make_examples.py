"""Write explorers/examples.js: one real example for each "get questions" box in the Code tab. Each text is a short excerpt."""
import json, re
J = lambda p: json.load(open(p))
A, B = ({q["id"]: q for q in J(f"data/{p}questions.json")["questions"]} for p in ("", "rare_")); CA, CB = J("data/corpus.json"), J("data/rare_corpus.json")
SQL = dict(J("data/rare_quail.json")["sql"] + J("data/react_quail.json")["sql"])
from quail_prompts import SCORES
def row(q, texts, i, around=None):
    t = re.sub(r"\s+", " ", re.sub(r"<br\s*/?>", " ", texts[i])).strip(); m = around and re.search(re.escape(around), t, re.I)
    if m: a = t.rfind(". ", 0, m.start()) + 2 if ". " in t[:m.start()] else 0; b = t.find(". ", m.end()) + 1 or len(t); t = "... " + t[a:b] + " ..."
    if texts is CA["reviews"]:  # a few words only: the reviews have no stated license
        w = t.split(); k = next((j for j, x in enumerate(w) if q["phrasings"]["keywords"] in x.lower()), None); a, b = (max(k - 6, 0), k + 7) if k is not None else (0, 12)
        t = ("... " if a else "") + " ".join(w[a:b]) + (" ..." if b < len(w) else "")
    return dict(text=t, yes=i in set(q["positives"]))
prompt = lambda name: re.search(r"PROMPT\('((?:[^']|'')*)'", SQL[name]).group(1).replace("''", "'")
share = lambda q, unit: f'{len(q["positives"]):,} of {q["n_labeled"]:,} {unit} are YES ({len(q["positives"]) / q["n_labeled"]:.0%})'
m, r, x = A["imdb.aspect.the soundtrack"], B["fever.claim.contains_date"], B["biodex.reaction.tm585"]; term = x["phrasings"]["keywords"]
M = J("results/full/metrics.json")["imdb"].values(); auc = lambda p: sum(v["phrasings"][p]["test"]["auc"] for v in M) / len(M)
note = f'ColBERT gets keywords and Quail gets a question. Keywords worked better than full questions for this ColBERT model (average ranking score {auc("keywords"):.2f} vs {auc("question"):.2f} on the 15 movie questions).'
out = {
    "prep.py": dict(share=share(m, "reviews"), asks=[["ColBERT", m["phrasings"]["keywords"]], ["Quail", SCORES["aspect.the soundtrack"].replace(" {0}", "")]], rows=[row(m, CA["reviews"], i) for i in ("rv2410", "rv3479")]),
    "prep_rare.py": dict(share=share(r, "claims"), asks=[["ColBERT", r["phrasings"]["keywords"]], ["Quail", prompt("score.fever.claim.contains_date").replace(" {0}", "")]], rows=[row(r, CB["claims"], i) for i in ("cl27", "cl5")]),
    "prep_react.py": dict(share=share(x, "reports"), asks=[["ColBERT", term], ["Quail", prompt("score." + x["id"]) + "\n  {0} = the report"]], tip="Keeping the reaction as a separate document gave worse results.", rows=[row(x, CB["reports"], "rp214", term)])}
open("explorers/examples.js", "w").write("window.EXAMPLES = " + json.dumps(dict(note=note, boxes=out), indent=1) + ";\n"); print(json.dumps(out, indent=1))
