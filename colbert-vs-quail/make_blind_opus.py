"""Blind copies of the rows on the Evals page for the 7 stream questions, for Opus 5.6 to judge. For the questions in FULL, every row in the table.
Rows are shuffled and renumbered, with no key, score or tool name. The mapping goes to results/opus_labels/map.json.
  python3 make_blind_opus.py <folder>"""
import json, re, random, sys, pathlib, textwrap
OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); FULL = {"fever.claim.contains_date", "lepard.excerpt.reasoning_does_not_apply"}; PART = 70_000  # characters per file, so one read fits
d = json.loads(re.search(r'application/json">(.*?)</script>', open("explorers/side_by_side.html").read(), re.S).group(1)); picks = json.load(open("stream_picks.json")); M = {}
for q in d["questions"]:
    if q["id"] not in picks and q["id"] not in FULL: continue
    tools = [t for t in q["tools"] if t["name"] != "OPUS"]; full = q["id"] in FULL; texts = json.load(open("data/rare_corpus.json"))[q["corpus"]] if full else d["docs"][q["corpus"]]; ids = sorted(texts if full else {r[0] for t in tools for r in t["top"]}); random.Random("opus" + q["id"]).shuffle(ids)
    name = re.sub(r"\W+", "_", q["title"]).strip("_").lower(); M[q["id"]] = dict(file=name, full=full, question=tools[-1]["asked"].strip('"').replace("in DOCUMENT ", ""), rows={f"{i + 1:03d}": x for i, x in enumerate(ids)}); parts = [""]
    for n, i in M[q["id"]]["rows"].items():
        text = "\n".join(textwrap.fill(x, 200, break_long_words=False) for x in texts[i].strip().split("\n")); block = f"===== ROW {n} =====\n{text}\n\n"
        if parts[-1] and len(parts[-1]) + len(block) > PART: parts.append("")
        parts[-1] += block
    for k, p in enumerate(parts): (OUT / f"{name}.{k + 1}.txt").write_text(p)
    print(name, len(ids), "rows |", M[q["id"]]["question"], "|", [(len(re.findall("^===== ROW", p, re.M)), re.findall(r"ROW (\d+)", p)[0], re.findall(r"ROW (\d+)", p)[-1], len(p)) for p in parts])
pathlib.Path("results/opus_labels").mkdir(exist_ok=True); json.dump(M, open("results/opus_labels/map.json", "w"), indent=1)
