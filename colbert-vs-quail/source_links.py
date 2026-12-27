"""Find the Hugging Face row that holds each movie review and medical report on the Evals page. No GPU.
  uv run source_links.py <folder>
The folder needs three files, 175 MB in all, from https://huggingface.co/datasets/<name>/tree/refs%2Fconvert%2Fparquet:
  imdb_train.parquet    stanfordnlp/imdb          plain_text/train/0000.parquet
  imdb_test.parquet     stanfordnlp/imdb          plain_text/test/0000.parquet
  biodex_train.parquet  BioDEX/BioDEX-Reactions   default/train/0000.parquet
A row counts only if its text is exactly ours. Writes results/source_links.json, which has row numbers and PubMed IDs but no texts."""
import json, pathlib, re, sys
import pyarrow.parquet as pq
D = pathlib.Path(sys.argv[1]); page = json.loads(re.search(r'application/json">(.*?)</script>', open("explorers/side_by_side.html").read(), re.S).group(1))["docs"]
texts = json.load(open("data/rare_corpus.json")); links = {"reviews": {}, "reports": {}}
ours = {c: {} for c in links}
for c in ours:
    for i in page[c]: ours[c].setdefault(texts[c][i], []).append(i)  # a few reviews appear twice
for split in ("train", "test"):
    for n, text in enumerate(pq.read_table(D / f"imdb_{split}.parquet", columns=["text"]).column("text").to_pylist()):
        for i in ours["reviews"].get(text, []): links["reviews"].setdefault(i, [split, n])
n = 0
for batch in pq.ParquetFile(D / "biodex_train.parquet").iter_batches(200, columns=["fulltext_processed", "abstract", "pmid"]):
    for r in batch.to_pylist():
        for i in ours["reports"].get(str(r["fulltext_processed"] or r["abstract"]), []): links["reports"].setdefault(i, [n, str(r["pmid"])])
        n += 1
pathlib.Path("results/source_links.json").write_text(json.dumps(links)); print({c: f"{len(links[c])} of {len(page[c])} found" for c in links})
