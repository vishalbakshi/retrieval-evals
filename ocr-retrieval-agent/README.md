# OCR retrieval agent

Ask questions about the Apollo 11 air-to-ground transcript with small models that run on a laptop.

The source is NASA's [626-page scan](https://www.nasa.gov/wp-content/uploads/2026/01/as11-tec.pdf). Three steps turn it into a chat:

1. **OCR**: LightOnOCR-2-1B-base reads each page into `pages.jsonl`.
2. **Search**: answerai-colbert-small-v1 (through PyLate) indexes the text into `index.pt`.
3. **Chat**: qwen3.5:2b on Ollama answers with three tools: `search`, `find_text` and `read_page`.

`pages.jsonl` and `index.pt` are in the repo, so you can go straight to the chat.

## Setup

You need Python 3.11, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
uv venv --python 3.11 .venv
```
```bash
uv pip install -r requirements.txt --override overrides.txt
```
```bash
source .venv/bin/activate
```

The pinned versions suit Intel Macs, where PyTorch stopped at 2.2.2. `overrides.txt` skips `fast-plaid`, which has no Intel Mac build and is not used here.

## Chat

Turn thinking off (`LM_EFFORT=none`). With it on, this model often ends a turn without replying.

Start Ollama with a larger context than its default, or long tool results get cut off:

```bash
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```
```bash
ollama pull qwen3.5:2b
```
```bash
LM_EFFORT=none python apollo_chat.py chat
```

`LM_URL` and `LM_MODEL` switch to any other OpenAI-compatible server or model.

Every turn is saved as one line of JSON in `traces.jsonl`: the exact messages sent, the model's thinking, each tool call with its full result, times, token counts, the answer, and problems a script can spot, such as a missing page citation. The file stays on your computer and is ignored by Git, because it holds whatever you type.

## Rebuild it yourself

Get the scan, and NASA's retyped text for scoring. The retyped text is never indexed.

```bash
curl -L -o AS11_TEC.PDF https://www.nasa.gov/wp-content/uploads/2026/01/as11-tec.pdf
```
```bash
curl -L --create-dirs -o data/reference/a11transcript_tec.html https://nasa.gov/wp-content/uploads/static/history/alsj/a11/a11transcript_tec.html
```

Delete or move `pages.jsonl` first, because finished pages are skipped. Then pick one:

```bash
modal run ocr_modal.py
```
```bash
python apollo_chat.py ocr AS11_TEC.PDF
```

The first uses a [Modal](https://modal.com) GPU: 13 minutes and about $0.22 of GPU time. The second runs locally. It has not been tested, and will be slow without an NVIDIA GPU.

```bash
python apollo_chat.py check
```
```bash
python apollo_chat.py index
```

`check` lists suspicious timestamps and speaker codes. It never changes them. `index` takes about 90 seconds on an 8-core Intel laptop.

## Score it

OCR, against the retyped text:

```bash
python eval_ocr.py > results/ocr.txt
```

Search, on the 20 test questions:

```bash
python eval_search.py test
```

Chat, 10 conversations of 3 questions, with Ollama running as above. This adds to `results/chats.jsonl`:

```bash
LM_EFFORT=none python eval_chat.py
```

The same chat test on a Modal GPU, about 2 minutes and $0.03 of GPU time:

```bash
modal run chat_modal.py --effort none --out results/chats.jsonl
```

## The site

The OCR Evals tab shows 14 pieces of the scan next to what the OCR model wrote: 6 it read right and 8 it got wrong. They were picked by hand, so they are not a score. The RAG Evals tab shows every step of the 60 chat turns, and the search test.

In both tabs you can mark each result, select any text to comment on it, and export it all as JSON. Your notes stay in your browser.

```bash
python make_pages.py
```

This rebuilds the two Evals tabs and the Notes tab from `results/`. The OCR examples are listed in `results/ocr_examples.json`. It reads `results/chats_thinking_off.jsonl` and `results/chats_thinking_on.jsonl`, so move new chat runs there first. `results/claude_reading.json` judges those exact answers, so new runs need new readings. To redo the search comparison, see `compare_search.py`.

The Code tab comes from `pipeline.json`. From the repo's main folder:

```bash
python3 scripts/code_map.py ocr-retrieval-agent
```

## Results

### OCR, all 626 pages

Scored against NASA's retyped text, which has mistakes of its own. 618 pages could be matched.

| Measure | Result |
|---|---|
| Character error rate | 0.74% |
| Timestamps correct | 8,362 of 8,472 (98.7%) |
| Speaker codes correct | 7,994 of 8,346 (95.8%) |
| Words attached to the wrong timestamp | 22 of 8,336, on pages 312 and 475 |

### Search, 20 test questions, right page in the top 4

| Tool | Meaning (13) | Exact timestamp (7) | Vectors |
|---|---|---|---|
| ColBERT, 8-bit (used) | 9 | 4 | 19.9 MB |
| ColBERT, float | 9 | 4 | 39.8 MB |
| ColBERT, 1-bit | 9 | 0 | 2.5 MB |
| BM25 | 7 | 4 | none |
| `find_text` | not for this | 7 | none |

The 8-bit format was chosen on 16 separate practice questions. The 1-bit format follows [Mixedbread's asymmetric quantization](https://www.mixedbread.com/blog/asymmetric-quant), and needs the vectors' mean removed first to work with this model.

### Chat, 10 conversations

| 30 questions, `qwen3.5:2b` on Modal | Thinking off | Thinking on |
|---|---|---|
| Right | 6 | 4 |
| Partly right | 9 | 4 |
| Wrong | 15 | 7 |
| No reply | 0 | 15 |
| No page cited, or no reply | 17 | 25 |
| Typical turn | 1.4 s | 3.6 s |

All tool calls were valid. Claude Opus 5.6 judged the answers against the transcript, knowing which run they came from. Treat its reading as one opinion. Each conversation's later questions depend on its first, so these are not 30 independent results.

## Known problems

- The text is uncorrected OCR. Check the scan before quoting it.
- LMP is often read as IMP or LMF.
- On page 151 the timestamps are unreadable, on the scan as well.
- The OCR model sometimes drops a faint line, and added its own remarks to 5 pages. The remarks are in `pages.jsonl` but left out of the index.
- The chat model often states wrong facts with confidence. Open the cited page before trusting an answer.
- The question sets are small, so a difference of one or two answers means little.

## Sources and licenses

The code is MIT licensed (see [LICENSE](../LICENSE)). The transcript is a NASA document. The models are not included here, and have their own licenses: [LightOnOCR-2-1B-base](https://huggingface.co/lightonai/LightOnOCR-2-1B-base), [answerai-colbert-small-v1](https://huggingface.co/answerdotai/answerai-colbert-small-v1) and [qwen3.5](https://ollama.com/library/qwen3.5).
