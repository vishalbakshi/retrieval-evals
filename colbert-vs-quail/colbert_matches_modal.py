"""Find which words ColBERT matched in its top 25 rows, from the token vectors colbert_modal.py saved. CPU only, nothing is scored again.
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run colbert_matches_modal.py
For each word of the query: the token in the row's best window with the highest similarity, as character positions in the row's text.
Stops if the recomputed scores or token positions do not match the saved run. Writes results/colbert_matches.json."""
import json, pathlib
import modal
from colbert_modal import MODEL, QLEN, DLEN, hf, out

# Same versions as the saved run (results/full/timing.json).
image = modal.Image.debian_slim(python_version="3.12").pip_install("pylate==1.6.0", "torch==2.11.0", "sentence-transformers==5.3.0", "transformers==5.3.0").env({"HF_HOME": "/hf"})
app = modal.App("quail-colbert-matches", image=image.add_local_python_source("colbert_modal"))

@app.function(cpu=4, memory=8192, timeout=10 * 60, retries=0, volumes={"/hf": hf, "/out": out})
def match(run: str, corpus: str, queries: list, rows: dict, docs: dict, spans: dict):
    """queries: [question id, wording, text] in the order colbert_modal.py encoded them. rows: {question id: {row id: saved score}}. spans: {row id: [[window number, start, end], ...]}."""
    import numpy as np, torch
    from pylate import models
    model = models.ColBERT(MODEL, query_length=QLEN, document_length=DLEN, device="cpu"); model.eval(); tok = model.tokenizer
    z = np.load(f"/out/{run}/embeddings_{corpus}.npz"); V, L, Q = z["vectors"], z["lengths"], z["queries"]; at = np.concatenate([[0], np.cumsum(L)])
    assert len(Q) == len(queries) and at[-1] == len(V)
    skip = set(tok.convert_tokens_to_ids(list(model.skiplist_words))) if hasattr(model, "skiplist_words") else set(model.skiplist)
    def positions(text):
        """Character span of each saved vector. [CLS], the [D] marker and [SEP] have none, and punctuation has no vector."""
        e = tok(text, truncation=True, max_length=DLEN - 1, return_offsets_mapping=True); ids, off = e["input_ids"], [tuple(o) for o in e["offset_mapping"]]
        return [(0, 0)] * 2 + [o for i, o in zip(ids[1:], off[1:]) if i not in skip]
    # Position check: encode some windows again and compare each vector with the saved one.
    flat = [(d, w, a, b) for d, ws in spans.items() for w, a, b in ws]; some = flat[::max(1, len(flat) // 12)][:12]
    again = model.encode([docs[d][a:b] for d, w, a, b in some], is_query=False, convert_to_numpy=True, show_progress_bar=False)
    same = [float((np.asarray(x, np.float32) * V[at[w]:at[w + 1]].astype(np.float32)).sum(1).min()) for x, (d, w, a, b) in zip(again, some)]
    assert min(same) > .99, same
    def saved_tokens():
        for p in pathlib.Path(f"/out/{run}").glob("top50_*.json"):
            for q, v in json.loads(p.read_text()).items():
                for r in v.get("keywords", {}).get("results", []): yield (q, r["id"]), r["query_token_scores"]
    saved = dict(saved_tokens()); res, worst, worst_tok, checked = {}, 0., 0., 0
    for n, (qid, wording, text) in enumerate(queries):
        if wording != "keywords" or qid not in rows: continue
        e = tok(text, add_special_tokens=False, return_offsets_mapping=True); off = e["offset_mapping"]; groups = []
        for k, (s, t) in enumerate(off):  # join word pieces: a new word starts after a space
            if k and s == off[k - 1][1]: groups[-1].append(k)
            else: groups.append([k])
        q = Q[n].astype(np.float32); res[qid] = {}
        for d, score in rows[qid].items():
            best = max(((q @ V[at[w]:at[w + 1]].astype(np.float32).T, w, a, b) for w, a, b in spans[d]), key=lambda x: x[0].max(1).sum()); sim, w, a, b = best
            pos = positions(docs[d][a:b]); assert len(pos) == L[w], (d, w, len(pos), int(L[w]))
            top, arg = sim.max(1), sim.argmax(1); worst = max(worst, abs(float(top.sum()) - score))
            if (qid, d) in saved: worst_tok = max(worst_tok, float(np.abs(top - np.array(saved[qid, d])).max())); checked += 1
            words = [[text[off[g[0]][0]:off[g[-1]][1]], [[a + pos[arg[k + 2]][0], a + pos[arg[k + 2]][1], round(float(top[k + 2]), 3)] if pos[arg[k + 2]][1] else [-1, -1, round(float(top[k + 2]), 3)] for k in g]] for g in groups]
            res[qid][d] = dict(window=[a, b], score=round(float(top.sum()), 4), words=words, own=round(float(top[2:2 + len(off)].sum()), 3), other=[len(top) - len(off), round(float(np.delete(top, range(2, 2 + len(off))).sum()), 3)])
    assert worst < .02 and worst_tok < .002, (worst, worst_tok)
    return res, f"{run}/{corpus}: {sum(map(len, res.values()))} rows, largest score difference {worst:.4f}, per query token {worst_tok:.4f} ({checked} rows), lowest re-encoded similarity {min(same):.4f}"

@app.local_entrypoint()
def main():
    import numpy as np, quail_b
    J = lambda p: json.load(open(p))
    customers = {r["id"] for r in quail_b.load_table("support_messages", scale_factor=0.1).to_pylist() if r["role"] == "user"}  # same rows as make_side_by_side.py
    jobs = []
    for run, data in (("full", ""), ("rare_small", "rare_")):
        docs, qs = J(f"data/{data}corpus.json"), J(f"data/{data}questions.json")["questions"]; S, W = J(f"results/{run}/scores.json"), J(f"results/{run}/windows.json")
        for c in docs:
            if c == "evidence": continue
            ids = [i for i in docs[c] if c != "support_messages" or i in customers]; rows = {}
            for q in qs:
                if q["corpus"] != c: continue
                s = S[q["id"]]["keywords"]; order = np.argsort(-np.array([s[i] for i in ids]), kind="stable")[:25]; rows[q["id"]] = {ids[k]: s[ids[k]] for k in order}
            used = {i for r in rows.values() for i in r}; spans = {}
            for n, w in enumerate(W[c]["windows"]):
                if w["doc"] in used: spans.setdefault(w["doc"], []).append([n, *w["chars"]])
            jobs.append((run, c, [[q["id"], p, t] for q in qs if q["corpus"] == c for p, t in q["phrasings"].items()], rows, {i: docs[c][i] for i in used}, spans))
    found = {}
    for (run, *_), (res, line) in zip(jobs, list(match.starmap(jobs))): found.setdefault(run, {}).update(res); print(line)
    p = pathlib.Path("results/colbert_matches.json"); p.write_text(json.dumps(found, ensure_ascii=False)); print(p, round(p.stat().st_size / 1e6, 2), "MB")
