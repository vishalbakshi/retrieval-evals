"""Score every row with Shimmer, a trained replacement for BM25 (https://huggingface.co/minishlab/shimmer, MIT). No GPU. Same texts and keywords as BM25 and ColBERT.
  uv run --with "model2vec[sparse]==0.13.0" shimmer.py
Shimmer has a fixed table of related words, so "music" in a text also counts a little toward "soundtrack". For its top 25 rows, this saves which words counted.
By default it reads only the first 2,048 tokens. Here it reads the whole text, as BM25 and ColBERT do.
Writes results/shimmer.json."""
import json, pathlib, time, numpy as np, quail_b
from huggingface_hub import snapshot_download
from model2vec.sparse import SparseStaticModel
REVISION = "5340bba846fb05cd1f1b8f027f2659f5fdbf2f06"
model = SparseStaticModel.from_pretrained(snapshot_download("minishlab/shimmer", revision=REVISION, allow_patterns=["*.json", "*.safetensors"]))
codes, tok = model.embedding.tocsc(), model.tokenizer; tok.no_truncation(); tok.no_padding()
J = lambda p: json.load(open(p)); encode = lambda text: tok.encode(text, add_special_tokens=False)
customers = {r["id"] for r in quail_b.load_table("support_messages", scale_factor=0.1).to_pylist() if r["role"] == "user"}  # same rows as make_side_by_side.py
own = codes.diagonal(); k1, power = model.k1, model.length_exponent
columns = {}
def column(t):
    if t not in columns: columns[t] = codes[:, [t]].toarray()[:, 0]
    return columns[t]
def by_hand(ids, query):
    """The formula in model2vec/sparse.py, to check that the words found here are the ones that make the score."""
    ids = ids[ids != model.unk_token_id]  # Shimmer skips symbols it does not know
    length = own[ids].sum(); q = encode(query).ids; terms, counts = np.unique(q, return_counts=True); parts = {}
    for t, n in zip(terms, counts):
        tf = column(t)[ids].sum() ** .7 / length ** power if length else 0
        parts[int(t)] = float(np.sqrt(n) * own[t] ** model.norm_coefficient * tf * (k1 + 1) / (tf + k1))
    return parts
out, seconds, worst = {}, 0., 0.
for run, data in (("full", ""), ("rare_small", "rare_")):
    C, Q = J(f"data/{data}corpus.json"), J(f"data/{data}questions.json")["questions"]; scores, matches = {}, {}
    for c, docs in C.items():
        qs = [q for q in Q if q["corpus"] == c and "keywords" in q["phrasings"]]
        if not qs: continue
        t = time.perf_counter(); D = model.encode_document(list(docs.values()), max_length=None); seconds += time.perf_counter() - t; ids = list(docs)
        S = (model.encode_query([q["phrasings"]["keywords"] for q in qs]) @ D.T).toarray()
        for q, s in zip(qs, S):
            kw = q["phrasings"]["keywords"]; scores[q["id"]] = {i: round(float(v), 5) for i, v in zip(ids, s)}; enc = encode(kw); words = []
            for t, (a, b) in zip(enc.ids, enc.offsets):  # join word pieces
                if words and a == words[-1][1]: words[-1][1] = b; words[-1][2].append(t)
                else: words.append([a, b, [t]])
            keep = [k for k in np.argsort(-s, kind="stable") if s[k] > 0 and (c != "support_messages" or ids[k] in customers)][:25]; matches[q["id"]] = {}
            for k in keep:
                e = encode(docs[ids[k]]); d = np.array(e.ids); parts = by_hand(d, kw); worst = max(worst, abs(sum(parts.values()) - s[k])); row = []
                for a, b, ts in words:
                    v = sum(column(t)[d] / own[t] for t in ts) / len(ts)  # 1 = the word itself, lower = a related word
                    row.append([kw[a:b], round(sum(parts[t] / enc.ids.count(t) for t in ts), 4), [[*e.offsets[j], round(float(v[j]), 3)] for j in np.flatnonzero(v > 0)]])
                matches[q["id"]][ids[k]] = row
    out[run] = dict(scores=scores, matches=matches)
print("largest difference from the formula by hand:", worst, "| seconds to index:", round(seconds, 2))
assert worst < .001
p = pathlib.Path("results/shimmer.json"); p.write_text(json.dumps(dict(revision=REVISION, index_seconds=round(seconds, 2), **out))); print(p, round(p.stat().st_size / 1e6, 1), "MB")
