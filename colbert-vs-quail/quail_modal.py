"""Run the same 15 IMDB questions through Quail (Qwen3 4B) on one Modal H100, saving after every query.
  uv run modal run --detach quail_modal.py --mode check     # no GPU: plans every query, runs no model
  uv run modal run --detach quail_modal.py --mode full      # H100, hard stop at 20 minutes
Results: "quail-colbert" Volume under /quail_<mode>."""
import json, pathlib, time
import modal
from quail_prompts import F1, F4, F5, DISCUSS_ASPECT, SCORES

MODEL, DEVICE, GPU = "qwen3-4b-fp8", "h100-sxm", "H100!"
HARD_STOP_S, LAST_START_S = 20 * 60, 14 * 60      # Modal kills it at 20 min; no new query starts after 14
image = (modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12").entrypoint([]).apt_install("git")
         .uv_pip_install("quail-engine==0.2.0")
         .env({"HF_HOME": "/cache/huggingface", "QUAIL_CACHE_DIR": "/cache/kernels", "VLLM_LOGGING_LEVEL": "WARNING"})
         .add_local_python_source("quail_prompts"))
cache, out = modal.Volume.from_name("quail-cache", create_if_missing=True), modal.Volume.from_name("quail-colbert", create_if_missing=True)
app = modal.App("quail-if", image=image)

def queries():
    lit = lambda s: "'" + s.replace("'", "''") + "'"
    q = [(f"if.{k}", f"SELECT r.id FROM reviews r WHERE AI.IF(PROMPT({lit(p)}, r.body))")
         for k, p in (("review.discusses_ending", F4), ("review.mentions_named_actor", F5), ("review.mentions_positive_aspect", F1))]
    q.append(("if.aspects", f"SELECT r.id, a.id AS aspect_id FROM reviews r JOIN aspects a ON AI.IF(PROMPT({lit(DISCUSS_ASPECT)}, r.body, a.aspect))"))
    return q + [(f"score.{k}", f"SELECT r.id, AI.SCORE(PROMPT({lit(p)}, r.body)) AS score FROM reviews r") for k, p in SCORES.items()]

def work(reviews, aspects, mode):
    t0 = time.time(); import quail
    d = pathlib.Path(f"/out/quail_{mode}"); d.mkdir(parents=True, exist_ok=True); log = []
    for n, rows in (("reviews", reviews), ("aspects", aspects)):
        pathlib.Path(f"/tmp/{n}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    with quail.Session(config=quail.EngineConfig(model=MODEL, device=DEVICE)) as s:
        for n in ("reviews", "aspects"): s.register_json(n, f"/tmp/{n}.jsonl", id_col="id")
        for name, sql in queries():
            e = dict(name=name, sql=sql, started_s=round(time.time() - t0, 2))
            if mode != "check" and e["started_s"] > LAST_START_S: e["skipped"] = "time limit"
            else:
                try:
                    q = s.sql(sql)
                    if mode == "check": e["plan"] = str(q.explain())
                    else:
                        r = q.run(); rows = r.collect().to_pydict(); e.update(report=dict(r.report), plan=str(r.explain()), rows_returned=len(next(iter(rows.values()))), columns=list(rows))
                        (d / f"{name}.json").write_text(json.dumps(rows, default=str))
                except Exception as x: e["error"] = f"{type(x).__name__}: {x}"[:3000]
            e["finished_s"] = round(time.time() - t0, 2); log.append(e)
            (d / "log.json").write_text(json.dumps(log, indent=1, default=str)); out.commit()
            print(name, {k: e.get(k) for k in ("started_s", "finished_s", "rows_returned", "columns", "skipped")}, (e.get("error") or "ok")[:700], flush=True)
            if mode == "full" and name == "if.review.discusses_ending" and "error" in e: break      # don't pay for more if the first one fails
    if mode == "full": cache.commit()
    return log

kw = dict(volumes={"/cache": cache, "/out": out}, memory=32_768, max_containers=1, retries=0)
@app.function(gpu=GPU, timeout=HARD_STOP_S, **kw)
def gpu(r, a): return work(r, a, "full")
@app.function(timeout=8 * 60, **kw)
def check(r, a): return work(r, a, "check")

@app.local_entrypoint()
def main(mode: str = "check"):
    rows = json.load(open("data/tables.json")); t = time.time()
    (gpu if mode == "full" else check).remote(rows["reviews"], rows["aspects"]); print("wall_s", round(time.time() - t, 1))
