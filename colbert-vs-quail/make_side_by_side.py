"""Build both Evals pages from saved scores (no GPU, no network).

explorers/side_by_side.html has the full texts and stays local. explorers/side_by_side_excerpts.html has short excerpts only and is the one on the site."""
import json, random, re, html, pathlib, numpy as np, quail_b
from bm25 import BM25, words
J = lambda p: json.load(open(p)); col = lambda t, c: next(t[k] for k in t if k.split(".")[-1] == c)
A, B = J("data/questions.json")["questions"], J("data/rare_questions.json")["questions"]; CA, CB = J("data/corpus.json"), J("data/rare_corpus.json")
react = {e["name"][6:] for e in J("results/quail_react_full/log.json") if e["name"].startswith("score.") and "report" in e}
UNIT = dict(reviews="movie reviews", support_messages="customer messages", citation_contexts="court excerpts", sales_calls="sales calls", claims="claims", reports="medical reports")
NAME = {"imdb.review.discusses_ending": "Discusses the ending", "imdb.review.mentions_named_actor": "Names an actor", "imdb.review.mentions_positive_aspect": "Says something positive", "support.message.customer_frustrated": "Customer is frustrated", "lepard.excerpt.reasoning_does_not_apply": "Cited case does not apply", "sales.call.customer_commits": "Customer commits to buying", "sales.call.rep_offers_discount": "Rep offers a discount", "fever.claim.contains_date": "Claim contains a date"}
def auc(y, s):
    _, inv, c = np.unique(s, return_inverse=True, return_counts=True); r = (np.cumsum(c) - (c - 1) / 2)[inv]; n = y.sum(); return float((r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
clean = lambda t: html.unescape(re.sub(r"<br\s*/?>", "\n", t))
# The support table mixes customers, agents and system output; the key marks bare usernames and prices as "frustrated customer". Keep customers only.
CUST = {r["id"] for r in quail_b.load_table("support_messages", scale_factor=0.1).to_pylist() if r["role"] == "user"}
runs = {}
for r in ("full", "rare_small"): runs[r] = (J(f"results/{r}/scores.json"), J(f"results/{r}/timing.json")["corpora"])
logs = {d: {e["name"]: e for e in J(f"results/{d}/log.json")} for d in ("quail_full", "quail_rare_full", "quail_react_full")}
MATCH = J("results/colbert_matches.json")  # the words ColBERT matched, from colbert_matches_modal.py
SHIMMER = J("results/shimmer.json")  # from shimmer.py
index = {}  # one BM25 index per table, over every row
def build(q, run, corpus, qdir, qname, group, title):
    S, T = runs[run]; c = q["corpus"]; docs = corpus[c]; allids = list(docs); ids = [i for i in allids if c != "support_messages" or i in CUST]; pos = set(q["positives"]) & set(ids); y = np.array([i in pos for i in ids])
    a = np.array([S[q["id"]]["keywords"][i] for i in ids]); f = J(f"results/{qdir}/{qname}.json"); z = dict(zip(map(str, col(f, "id")), map(float, col(f, "score")))); assert set(z) == set(allids); b = np.array([z[i] for i in ids])
    oa, ob = np.argsort(-a, kind="stable"), np.argsort(-b, kind="stable"); ra, rb = np.empty(len(ids), int), np.empty(len(ids), int); ra[oa] = rb[ob] = np.arange(1, len(ids) + 1)
    if c not in index: index[c] = BM25(docs.values())
    kwd = dict(zip(allids, index[c].scores(q["phrasings"]["keywords"]))); kwd = np.array([kwd[i] for i in ids]); ow = np.argsort(-kwd, kind="stable"); rw = np.empty(len(ids), int); rw[ow] = np.arange(1, len(ids) + 1)
    rw[kwd == 0] = 0; ow = ow[kwd[ow] > 0]  # a row without any of the words has no BM25 rank
    sh = SHIMMER[run]["scores"][q["id"]]; sh = np.array([sh[i] for i in ids]); os_ = np.argsort(-sh, kind="stable"); rs = np.empty(len(ids), int); rs[os_] = np.arange(1, len(ids) + 1); rs[sh == 0] = 0; os_ = os_[sh[os_] > 0]
    ranks = lambda i: [int(rw[i]), int(rs[i]), int(ra[i]), int(rb[i])]
    e = logs[qdir][qname]; t = T[c]; idx = (t["chunk_s"] + t["encode_docs_s"]) * .00015 * 100
    kw = q["phrasings"]["keywords"]; st = sorted({re.escape(w[:6] if len(w) > 6 else w) for w in re.findall(r"[a-z]+", kw.lower()) if len(w) > 3}) or [re.escape(kw.lower())]
    return dict(every={i: [i, int(v), "", ranks(k)] for k, (i, v) in enumerate(zip(ids, y))}, id=q["id"], group=group, title=title, note="Customer messages only. The full table has 3,442 rows, but the answer key also marks system output such as usernames and prices as frustrated customers, so those rows are left out here." if c == "support_messages" else "", corpus=c, run=run, keywords=kw, unit=UNIT[c], n=len(ids), positives=len(pos), stems=st, shared=[[len(set(x[:25]) & set(y[:25])) for y in (ow, os_, oa, ob)] for x in (ow, os_, oa, ob)], tools=[
        dict(name="BM25", auc=auc(y, kwd), asked=f'"{kw}"', cost=f"no GPU, only counts words. {len(ow):,} of {len(ids):,} rows contain any of them", top=[[ids[i], int(y[i]), f"{kwd[i]:.2f}", ranks(i)] for i in ow[:25]]),
        dict(name="SHIMMER", auc=auc(y, sh), asked=f'"{kw}"', cost=f"no GPU, looks up related words in a fixed table. {len(os_):,} of {len(ids):,} rows contain any", top=[[ids[i], int(y[i]), f"{sh[i]:.2f}", ranks(i)] for i in os_[:25]]),
        dict(name="COLBERT", auc=auc(y, a), asked=f'"{kw}"', cost=f"{idx:.2f} cents to index all {len(allids):,} rows once, then reused for every question", top=[[ids[i], int(y[i]), f"{a[i]:.2f}", ranks(i)] for i in oa[:25]]),
        dict(name="QUAIL", auc=auc(y, b), asked=f'"{re.search(r"PROMPT.(.*), d\.text|PROMPT.(.*), r\.body|PROMPT.(.*), ", e["sql"]).group(0)[7:].split(", d.")[0].split(", r.")[0].strip(chr(39)+", ").replace(chr(39)*2, chr(39)).replace(" {0}", "").replace("in DOCUMENT {0} ", "")}"', cost=f'{e["report"]["usd_per_query"]*100:.2f} cents for this one question, reads every row', top=[[ids[i], int(y[i]), f"{b[i]:.3f}", ranks(i)] for i in ob[:25]])])
out = [build(q, "full", CA, "quail_full", "score." + q["id"][5:], "Movie reviews (15)", NAME.get(q["id"]) or "Discusses " + q["id"].split(".")[-1]) for q in A if q["kind"] != "claim"]
for q in B:
    if q["group"] == "yes/no": out.append(build(q, "rare_small", CB, "quail_rare_full", "score." + q["id"], "Rare yes/no (5)", NAME[q["id"]]))
for q in B:
    if q["group"] == "positive about X": out.append(build(q, "rare_small", CB, "quail_rare_full", "score." + q["id"], "Positive about X (8)", "Liked " + q["id"].split(".")[-1]))
for q in B:
    if q["id"] in react: out.append(build(q, "rare_small", CB, "quail_react_full", "score." + q["id"], "Medical reactions (10)", "Patient had: " + q["phrasings"]["keywords"]))
# Blind second opinion: labels Claude gave without seeing the key, the scores or the tool (make_blind.py).
if pathlib.Path("results/claude_labels/map.json").exists():
    M = J("results/claude_labels/map.json")
    for q in out:
        if q["id"] not in M: continue
        L = J(f'results/claude_labels/{q["id"].split(".")[-1]}.labels.json'); assert set(L) == set(M[q["id"]])
        q["claude"] = {M[q["id"]][n]: [int(v["label"] == "YES"), int(v["sure"]), v["why"]] for n, v in L.items()}; assert all(r[0] in q["claude"] for t in q["tools"][2:] for r in t["top"])  # Claude did not label the rows that only BM25 or Shimmer found
# Opus 5.6 at medium effort read the full text of every row in the four top 25s, for the stream questions, without seeing the key, the scores or the tool (make_blind_opus.py).
# Its column ranks only those rows, by its own 0 to 1 score. Ties are in random order. Where the map says "full" it read every row in the table, so it also gets a ranking score.
if pathlib.Path("results/opus_labels/map.json").exists():
    M = J("results/opus_labels/map.json")
    for q in out:
        if q["id"] not in M: continue
        m = M[q["id"]]; L = J(f'results/opus_labels/{m["file"]}.json'); assert set(L) == set(m["rows"]); L = {m["rows"][n]: v for n, v in L.items()}
        shown = {r[0] for t in q["tools"] for r in t["top"]}; known = q["every"]; assert set(L) == (set(known) if m["full"] else shown), q["id"]
        q["opus"] = {i: [int(v["label"] == "YES"), int(v["sure"]), v["why"]] for i, v in L.items() if i in shown}
        order = sorted(L); random.Random("opus ties").shuffle(order); order.sort(key=lambda i: -L[i]["score"])
        cutoff = L[order[24]]["score"] if len(order) > 24 else None; tied = sum(v["score"] == cutoff for v in L.values()); ties = f". {tied} rows tie at {cutoff:.2f}, so which of them show here is random" if len(order) > 25 and L[order[25]]["score"] == cutoff else ""
        if q["corpus"] == "support_messages": q["note"] += " Opus read \"frustrated with the agent\" strictly, so anger about a late flight counts as NO. The answer key was told to also count things like repeating a request or objecting to a refusal. Opus was unsure on 30 of 45 rows."
        q["tools"].append(dict(name="OPUS", auc=auc(np.array([known[i][1] for i in order]) == 1, np.array([L[i]["score"] for i in order])) if m["full"] else None, asked=f'"{m["question"]}"', cost=f"Opus 5.6, medium effort. " + (f"Read all {len(L)} rows" if m["full"] else f"Read only the {len(L)} rows in the other columns, not all {q['n']:,}") + ties, top=[[i, known[i][1], f'{L[i]["score"]:.2f}', known[i][3]] for i in order[:25]])); q["opus"] |= {i: [int(L[i]["label"] == "YES"), int(L[i]["sure"]), L[i]["why"]] for i in order[:25]}
docs = {}
for q in out:
    src = CB if q["corpus"] in CB else CA
    for t in q["tools"]:
        for r in t["top"]: docs.setdefault(q["corpus"], {})[r[0]] = clean(src[q["corpus"]][r[0]])
start = next(i for i, q in enumerate(out) if q["title"] == "Discusses the soundtrack")
def locate(raw, text, s, e):
    """Character positions in the raw text, moved to the cleaned text and widened to whole words. None if they are inside a tag such as <br />."""
    a, b = len(clean(raw[:s])), len(clean(raw[:e]))
    if a == b or clean(raw[s:e]) != text[a:b] or raw[:s].rfind("<br") > raw[:s].rfind(">"): return None
    if any(ch.isalnum() for ch in text[a:b]):  # a hyphen stays a hyphen
        while a > 0 and text[a - 1].isalnum(): a -= 1
        while b < len(text) and text[b].isalnum(): b += 1
    return a, b
def shimmer(q, i):
    """The words Shimmer counted in one row: [[start, end, strength], ...], the strongest one for each keyword, and the line that lists them."""
    raw = (CB if q["corpus"] in CB else CA)[q["corpus"]][i]; text = docs[q["corpus"]][i]; marks, best, line = {}, [], []
    for word, part, hits in SHIMMER[q["run"]]["matches"][q["id"]][i]:
        total, top = {}, None
        for s, e, v in hits:
            at = locate(raw, text, s, e)
            if not at: continue
            marks[at] = max(v, marks.get(at, 0)); w = text[at[0]:at[1]].lower(); total[w] = total.get(w, 0) + v
            if not top or v > top[2]: top = [*at, v]
        if top: best.append(top)
        line.append([word, sorted(total, key=total.get, reverse=True)[:3], round(part, 2), 1])
    return [[a, b, min(v, 1)] for (a, b), v in sorted(marks.items())], best, dict(words=line)
def colbert(q, i):
    """ColBERT's matches in one row: [[start, end, similarity], ...] in the cleaned text, and the line that lists them."""
    raw = (CB if q["corpus"] in CB else CA)[q["corpus"]][i]; text = docs[q["corpus"]][i]; m = MATCH[q["run"]][q["id"]][i]; marks, line = {}, []
    for word, pieces in m["words"]:
        hit = []
        for s, e, sim in pieces:
            if s < 0: hit.append("(start or end marker)"); continue
            a, b = len(clean(raw[:s])), len(clean(raw[:e])); assert clean(raw[s:e]) == text[a:b], (q["id"], i, raw[s:e], text[a:b])
            while a > 0 and text[a - 1].isalnum(): a -= 1  # whole words, not word pieces
            while b < len(text) and text[b].isalnum(): b += 1
            marks[a, b] = max(sim, marks.get((a, b), 0)); hit.append(text[a:b])
        line.append([word, list(dict.fromkeys(hit)), round(sum(p[2] for p in pieces) / len(pieces), 2), len(pieces)])
    return [[a, b, v] for (a, b), v in sorted(marks.items())], dict(words=line, other=[m["other"][0], round(m["other"][1], 2)])
def exact(q, text):
    """The whole words BM25 counts."""
    return [[m.start(), m.end(), 1] for m in re.finditer(r"(?<![a-z0-9])(" + "|".join(words(q["keywords"])) + r")(?![a-z0-9])", text, re.I | re.A)]
def cut(text, spans, marks):
    """The parts of the text in spans, as [text, similarity] pieces where 0 means no highlight. Parts that touch are joined, and " ... " marks what is left out."""
    parts = []
    for a, b in sorted(spans):
        if parts and not text[parts[-1][1]:a].strip(): parts[-1][1] = max(parts[-1][1], b)
        else: parts.append([a, b])
    out = [["... ", 0]] if text[:parts[0][0]].strip() else []
    for k, (a, b) in enumerate(parts):
        piece, p = [], a
        for s, e, v in marks:
            if e <= p or s >= b: continue
            s, e = max(s, p), min(e, b); piece += [[text[p:s], 0], [text[s:e], v]]; p = e
        piece = [[re.sub(r"\s+", " ", t), v] for t, v in piece + [[text[p:b], 0]] if t]
        piece[0][0] = piece[0][0].lstrip(); piece[-1][0] = piece[-1][0].rstrip(); out += ([[" ... ", 0]] if k else []) + piece
    return out + ([[" ...", 0]] if text[parts[-1][1]:].strip() else [])
def excerpt(text, hit):
    """About 230 characters, starting shortly before the hit."""
    a = hit[0] - 80 if hit and hit[0] > 110 else 0
    if a: s = text.find(" ", a); a = s + 1 if 0 <= s < a + 30 else a
    return a, min(a + 230, len(text))
def brief(text, hit, n=6):
    """n words on each side of the hit, or the first 2n words if there is none. Medical reports skip the title then, because the page already shows it."""
    top = re.match(r"TITLE:\s*.+\s+(ABSTRACT:\s*)?", text)
    if not hit and top and text[top.end():].strip(): a = top.end(); return a, a + [m.end() for m in re.finditer(r"\S+", text[a:])][:2 * n][-1]
    w = [m.span() for m in re.finditer(r"\S+", text)]
    if not hit: return 0, w[:2 * n][-1][1]
    k = [j for j, (s, e) in enumerate(w) if e > hit[0] and s < hit[1]]
    return w[max(0, k[0] - n)][0], w[min(len(w) - 1, k[-1] + n)][1]
WHOLE = {"citation_contexts"}  # shown in full on both pages, because a few words of a court excerpt say too little
BRIEF = {"reviews", "reports", "sales_calls"}  # only a few words of these go on the site. Support messages and claims are short already
def rows(q, t, short):
    """Add to each row: its excerpt, ColBERT's matches and, for the full page, every highlight. Quail gives no sign of which words it used, so it has no highlights."""
    for r in t["top"]:
        text, info = docs[q["corpus"]][r[0]], None
        if t["name"] == "COLBERT": marks, info = colbert(q, r[0]); hit = max(marks, key=lambda m: m[2], default=None); show = marks
        elif t["name"] == "SHIMMER": marks, show, info = shimmer(q, r[0]); hit = max(show, key=lambda m: m[2], default=None)
        elif t["name"] == "BM25": marks = exact(q, text); hit = marks[0] if marks else None
        else: marks = []; m = re.search(r"\b(" + "|".join(q["stems"]) + r")\w*", text, re.I | re.A); hit = m and m.span()
        spans = [(brief if short and q["corpus"] in BRIEF else excerpt)(text, hit)]
        if info: spans += [brief(text, m) for m in show if not spans[0][0] <= m[0] < m[1] <= spans[0][1]]  # a few words around each match that the excerpt misses. For Shimmer, only the strongest per keyword
        if q["corpus"] in WHOLE: spans = [(0, len(text))]
        yield r + [cut(text, spans, marks), info] + ([] if short else [full_marks(text, marks)])
def full_marks(text, marks):
    """The highlights in the units JavaScript counts in, where an emoji is two."""
    js = lambda n: len(text[:n].encode("utf-16-le")) // 2
    return [[js(a), js(b), v] for a, b, v in marks]
links = J("results/source_links.json") if pathlib.Path("results/source_links.json").exists() else {}  # where each full text is online, from source_links.py
picks = J("stream_picks.json") if pathlib.Path("stream_picks.json").exists() else {}  # The show notes, checked here and loaded by index.html when they are turned on. Rows to read on the stream, shown in faint green or red: {question: {tool: {row id: {"right": what the text says, even if the key differs, "note": what is noteworthy}}}}
for k, v in picks.items():
    q = next(q for q in out if q["id"] == k)
    for name, ids in v.items(): assert set(ids) <= {r[0] for t in q["tools"] if t["name"] == name for r in t["top"]}, (k, name)
def write(path, short, **d):
    qs = [dict({k: v for k, v in q.items() if k not in ("run", "keywords", "stems", "every")}, tools=[dict(t, top=list(rows(q, t, short))) for t in q["tools"]]) for q in out]
    p = pathlib.Path(path); data = json.dumps(dict(d, questions=qs, start=start, links=links, picks={}), ensure_ascii=False).replace("<", "\\u003c")
    p.write_text(pathlib.Path("explorers/side_by_side.template.html").read_text().replace("__DATA__", data)); print(p, round(p.stat().st_size / 1e6, 1), "MB", len(out), "questions")
write("explorers/side_by_side.html", False, docs=docs)
# The excerpts page has no full texts. Most rows show only a few words around each match (BRIEF). Medical rows also name their paper.
used = {r[0] for q in out if q["corpus"] == "reports" for t in q["tools"] for r in t["top"]}
titles = {i: re.match(r"TITLE:\s*(.+)", docs["reports"][i]).group(1).strip() for i in sorted(used)}
write("explorers/side_by_side_excerpts.html", True, titles=titles, excerpts=True)
# The Notes tab: the explanations, plus one table row per question.
PAIRS = [(a, b) for a in range(4) for b in range(a + 1, 4)]; TOOL = ["BM25", "Shimmer", "ColBERT", "Quail"]
line = lambda tag, cells: "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"
table = "<thead>" + line("th", ["Question", "YES rows", "Share", "Random picks", *(f"{TOOL[a]} and {TOOL[b]}" for a, b in PAIRS)]) + "</thead><tbody>" + "\n".join(line("td", [html.escape(q["title"]), f'{q["positives"]:,} of {q["n"]:,}', f'{q["positives"] / q["n"]:.1%}', f'{25 * q["positives"] / q["n"]:.1f}', *(q["shared"][a][b] for a, b in PAIRS)]) for q in out) + "</tbody>"
num = lambda pattern, q, k: re.search(pattern, q["tools"][k]["cost"]).group(1)
asked = "<thead>" + line("th", ["Question", "Keywords: BM25, Shimmer, ColBERT", "Full question: Quail, Opus", "Rows with a keyword (BM25)", "Rows with a related word (Shimmer)", "ColBERT cents, once per table", "Quail cents, per question"]) + "</thead><tbody>" + "\n".join(line("td", [html.escape(q["title"]), html.escape(q["tools"][2]["asked"].strip('"')), html.escape(q["tools"][3]["asked"].strip('"')), num(r"([\d,]+) of", q, 0), num(r"([\d,]+) of", q, 1), num(r"([\d.]+) cents", q, 2), num(r"([\d.]+) cents", q, 3)]) for q in out) + "</tbody>"
# Average ranking scores: over all questions, then per group. The best tool in each row is bold.
means = lambda qs: [np.mean([q["tools"][k]["auc"] for q in qs]) for k in range(4)]
bold = lambda v: [f"<b>{x:.2f}</b>" if x == max(v) else f"{x:.2f}" for x in v]
best = [sum(q["tools"][k]["auc"] == max(t["auc"] for t in q["tools"][:4]) for q in out) for k in range(4)]  # a tie counts for both
overall = "<thead>" + line("th", ["Tool", "Average ranking score", "Questions where it scored highest (a tie counts for both)"]) + "</thead><tbody>" + "\n".join(line("td", [TOOL[k], s, f"{best[k]} of {len(out)}"]) for k, s in enumerate(bold(means(out)))) + "</tbody>"
by_type = "<thead>" + line("th", ["Question type", *TOOL]) + "</thead><tbody>" + "\n".join(line("td", [html.escape(g), *bold(means([q for q in out if q["group"] == g]))]) for g in dict.fromkeys(q["group"] for q in out)) + "</tbody>"
pathlib.Path("explorers/notes.html").write_text(pathlib.Path("explorers/notes.template.html").read_text().replace("__TABLE__", table).replace("__ASKED__", asked).replace("__OVERALL__", overall).replace("__BY_TYPE__", by_type))
for q in out: print(f'{q["title"]:46s} {q["positives"]:4d}/{q["n"]} right in 25: {[sum(r[1] for r in t["top"]) for t in q["tools"]]} auc {[round(t["auc"],2) for t in q["tools"] if t["auc"]]} shared {q["shared"]} | {q["tools"][0]["asked"][:95]}')
