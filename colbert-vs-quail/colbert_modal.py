"""Score every document against every question with ColBERT (PyLate) on one Modal GPU.
  uv run modal run --detach colbert_modal.py --run smoke --limit 200
  uv run modal run --detach colbert_modal.py --run full
  uv run modal run --detach colbert_modal.py --run lateon --model lightonai/LateOn --only reviews
Results are saved to the "quail-colbert" Volume under /<run>, then copied to results/<run>."""
import json, pathlib, time
import modal

MODEL, GPU, QLEN, DLEN = "answerdotai/answerai-colbert-small-v1", "T4", 32, 512
WINDOW, STRIDE = 500, 400            # long texts are split into overlapping windows; best window counts
image = modal.Image.debian_slim(python_version="3.12").pip_install("pylate").env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "true"})
app = modal.App("quail-colbert", image=image)
hf, out = modal.Volume.from_name("hf-cache", create_if_missing=True), modal.Volume.from_name("quail-colbert", create_if_missing=True)

@app.function(gpu=GPU, timeout=20 * 60, retries=0, volumes={"/hf": hf, "/out": out}, max_containers=1)
def score(run: str, corpus: dict, questions: list, limit: int, MODEL: str):
    t0 = time.perf_counter()
    import numpy as np, torch, importlib.metadata as md
    from pylate import models
    model = models.ColBERT(MODEL, query_length=QLEN, document_length=DLEN, device="cuda")
    model.eval(); hf.commit()
    def clock(): torch.cuda.synchronize(); return time.perf_counter()
    model.encode(["warm up"], is_query=True, show_progress_bar=False); t_load = clock() - t0
    tok = model.tokenizer
    timing = dict(gpu=torch.cuda.get_device_name(0), load_s=t_load, model=MODEL, query_length=QLEN, document_length=DLEN, window=WINDOW, stride=STRIDE,
                  versions={p: md.version(p) for p in ("pylate", "torch", "sentence-transformers", "transformers")}, corpora={})
    d = pathlib.Path("/out") / run; d.mkdir(parents=True, exist_ok=True)
    scores, chunks_out, top = {}, {}, {}
    for name, docs in corpus.items():
        ids = list(docs)[:limit or None]
        s = clock(); owner, texts, spans = [], [], []
        enc = tok([docs[i] for i in ids], add_special_tokens=False, return_offsets_mapping=True, truncation=False)["offset_mapping"]
        for n, (i, off) in enumerate(zip(ids, enc)):
            start = 0
            while True:
                w = off[start:start + WINDOW]
                a, b = (w[0][0], w[-1][1]) if w else (0, len(docs[i]))
                owner.append(n); texts.append(docs[i][a:b]); spans.append((a, b))
                if start + WINDOW >= len(off): break
                start += STRIDE
        t_chunk = clock() - s; s = clock()
        D = model.encode(texts, is_query=False, batch_size=64, convert_to_numpy=False, convert_to_tensor=False, show_progress_bar=False)
        D = [torch.as_tensor(x).to("cuda").float() for x in D]; t_doc = clock() - s
        qs = [(q["id"], p, t) for q in questions if q["corpus"] == name for p, t in q["phrasings"].items()]
        s = clock(); Q = model.encode([t for *_, t in qs], is_query=True, batch_size=64, convert_to_numpy=False, show_progress_bar=False)
        Q = [torch.as_tensor(x).to("cuda").float() for x in Q]; qlen = [len(x) for x in Q]; Q = torch.nn.utils.rnn.pad_sequence(Q, batch_first=True); t_q = clock() - s
        s = clock(); order = sorted(range(len(D)), key=lambda k: len(D[k])); S = torch.empty(len(qs), len(D), device="cuda")
        for k in range(0, len(order), 128):
            idx = order[k:k + 128]; P = torch.nn.utils.rnn.pad_sequence([D[j] for j in idx], batch_first=True)
            mask = torch.arange(P.shape[1], device="cuda")[None] < torch.tensor([len(D[j]) for j in idx], device="cuda")[:, None]
            for a in range(0, len(qs), 32):
                sim = torch.einsum("qth,dsh->qdts", Q[a:a + 32], P).float().masked_fill(~mask[None, :, None, :], -1e4)
                S[a:a + 32, idx] = sim.amax(-1).sum(-1)
        own = torch.tensor(owner, device="cuda"); best = torch.full((len(qs), len(ids)), -1e4, device="cuda").scatter_reduce(1, own.expand(len(qs), -1), S, "amax")
        t_score = clock() - s
        timing["corpora"][name] = dict(documents=len(ids), windows=len(texts), docs_split=sum(owner.count(n) > 1 for n in set(owner)) if len(ids) < 1000 else int((np.bincount(owner) > 1).sum()),
                                       doc_vectors=sum(map(len, D)), queries=len(qs), chunk_s=t_chunk, encode_docs_s=t_doc, query_vectors=sorted(set(qlen)), encode_queries_s=t_q, score_s=t_score)
        B, SC = best.cpu().numpy(), S.cpu().numpy()
        for r, (qid, p, t) in enumerate(qs):
            scores.setdefault(qid, {})[p] = {i: round(float(v), 4) for i, v in zip(ids, B[r])}
            rank = np.argsort(-B[r])[:50]; qt = tok.convert_ids_to_tokens(model.tokenize([t], is_query=True)["input_ids"][0].tolist()); rows = []
            for rk, n in enumerate(rank, 1):
                c = max((j for j in range(len(owner)) if owner[j] == n), key=lambda j: SC[r, j]) if len(owner) < 1000 else int(np.flatnonzero(np.asarray(owner) == n)[SC[r, np.asarray(owner) == n].argmax()])
                row = dict(rank=rk, id=ids[n], score=round(float(B[r, n]), 4), best_window_chars=spans[c], text=docs[ids[n]] if len(docs[ids[n]]) < 20000 and name != "reports" else texts[c])
                row["query_token_scores"] = [round(v, 4) for v in (Q[r][:qlen[r]] @ D[c].T).float().amax(-1).tolist()]; rows.append(row)
            top.setdefault(qid, {})[p] = dict(query=t, query_tokens=qt, results=rows)
        chunks_out[name] = dict(windows=[dict(doc=ids[n], chars=sp) for n, sp in zip(owner, spans)], scores={f"{q}|{p}": [round(float(v), 4) for v in SC[r]] for r, (q, p, _) in enumerate(qs)} if name == "reviews" else None)
        np.savez(d / f"embeddings_{name}.npz", vectors=torch.cat(D).cpu().numpy(), lengths=np.array([len(x) for x in D]), queries=Q.cpu().numpy(), query_lengths=np.array(qlen))
    timing["function_s"] = time.perf_counter() - t0
    for f, o in dict(scores=scores, windows=chunks_out, timing=timing, **{f"top50_{g}": {k: v for k, v in top.items() if k.split(".")[0] == g} for g in {k.split(".")[0] for k in top}}).items(): (d / f"{f}.json").write_text(json.dumps(o, indent=1 if f == "timing" or f.startswith("top50") else None))
    out.commit(); return timing

@app.local_entrypoint()
def main(run: str = "smoke", limit: int = 0, model: str = MODEL, only: str = "", data: str = ""):
    c, q = json.load(open(f"data/{data}corpus.json")), json.load(open(f"data/{data}questions.json"))["questions"]
    if only: c = {only: c[only]}; q = [x for x in q if x["corpus"] == only]
    t = time.time(); r = score.remote(run, c, [{k: x[k] for k in ("id", "corpus", "phrasings")} for x in q], limit, model)
    r["wall_s_including_container_start"] = time.time() - t; print(json.dumps(r, indent=1))
