"""10 of the 50 medical reactions (random, seed 1, picked without looking at scores), with the reaction written INTO the question (one document per prompt)."""
import json, random
Q = [q for q in json.load(open("data/rare_questions.json"))["questions"] if q["kind"] == "reaction"]; R = json.load(open("data/rare_quail.json"))["tables"]["reports"]
lit = lambda s: "'" + s.replace("'", "''") + "'"; pick = random.Random(1).sample(sorted(Q, key=lambda q: q["id"]), 10)
sql = [(f'score.{q["id"]}', f'SELECT d.id, AI.SCORE(PROMPT({lit("Did the patient in the report in DOCUMENT {0} experience the reaction " + q["phrasings"]["keywords"] + "?")}, d.text)) AS score FROM reports d') for q in pick]
sql += [(f'if.{q["id"]}', f'SELECT d.id FROM reports d WHERE AI.IF(PROMPT({lit("Does the medical report in DOCUMENT {0} describe the reaction " + q["phrasings"]["keywords"] + " as something the patient experienced?")}, d.text))') for q in pick]
json.dump(dict(tables=dict(reports=R), sql=sql), open("data/react_quail.json", "w"))
for q in pick: print(q["id"], q["phrasings"]["keywords"], len(q["positives"]))
