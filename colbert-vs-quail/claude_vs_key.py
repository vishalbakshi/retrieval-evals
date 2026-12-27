"""Compare the blind Claude labels with the benchmark key. Writes results/claude_labels/summary.json."""
import json, re
d = json.loads(re.search(r'application/json">(.*?)</script>', open("explorers/side_by_side.html").read(), re.S).group(1)); out = {}
for q in d["questions"]:
    if "claude" not in q: continue
    L = q["claude"]; key = {r[0]: r[1] for t in q["tools"][2:4] for r in t["top"]}; dis = [i for i in key if key[i] != L[i][0]]
    o = dict(rows=len(key), agree=len(key) - len(dis), key_no_claude_yes=sum(L[i][0] for i in dis), key_yes_claude_no=sum(key[i] for i in dis), unsure=sum(not L[i][1] for i in key), sure_disagreements=sum(L[i][1] for i in dis))
    for n, t in zip(("colbert", "quail"), q["tools"][2:4]): R = [r[0] for r in t["top"]]; o[n] = dict(key=sum(key[i] for i in R), claude=sum(L[i][0] for i in R), claude_strict=sum(L[i][0] and L[i][1] for i in R))
    out[q["id"]] = o; print("\n" + q["title"], o)
    for i in dis:
        if L[i][1]: print("   key", "YES" if key[i] else "NO ", "claude", "YES" if L[i][0] else "NO ", "|", L[i][2], "|", d["docs"][q["corpus"]][i].strip()[:130].replace("\n", " ") if q["corpus"] in ("support_messages", "claims") else i)
json.dump(out, open("results/claude_labels/summary.json", "w"), indent=1)
