# ColBERT vs Quail

Two ways to find the rows that match a question:

- **ColBERT** indexes the texts once, then ranks them quickly for each new question. The main model here is `answerdotai/answerai-colbert-small-v1` (33M parameters), run with PyLate on a T4.
- **[Quail](https://github.com/fsdatalab/quail)** lets a SQL query ask a language model about every row. Here it runs Qwen3 4B on an H100. Its scores and rankings come from the `AI.SCORE` function, which gives each row a score from 0 to 1.

The questions, texts and answer key come from [QUAIL-B](https://github.com/fsdatalab/quail-bench), Quail's own benchmark, at its smallest scale (0.1).

## Read this first

- **An AI model wrote the answer key.** It was Qwen3 32B. Quail also runs a Qwen model, so the key may favor it. Read "correct" below as "matches the key".
- **The key has mistakes.** For "is the customer frustrated?", 31 of its 76 YES rows are system output such as usernames and prices.
- **Costs are GPU time at list price.** They leave out startup, which took Quail about two to three minutes per run. ColBERT reads a table once for all questions, and Quail reads it again for each one. So Quail costs about 2 times more for one movie question, but about 30 times more for all 15.
- **These results are for this setup.** Every ColBERT model got the same 500-token windows, which may not suit the larger ones.

## Results

Ranking score is AUC: 0.50 is a coin flip and 1.00 is perfect.

### 15 movie review questions, 5,000 reviews

| Average | ColBERT | Quail |
|---|---|---|
| Ranking score | 0.82 | **0.93** |
| Top 25 that match the key | 99.7% | 99.5% |
| Yes/no accuracy (F1) | 0.69 | **0.84** |
| GPU cost, all 15 questions | **about $0.008** | about $0.24 |

These use the 80% of reviews not used for choosing cutoffs and wording. Quail's F1 comes from its `AI.SCORE` output with a cutoff chosen the same way as ColBERT's.

### Rare questions, where under 20% of rows match

| Ranking score | BM25 | Shimmer | ColBERT | Quail |
|---|---|---|---|---|
| 8 "positive about X" movie questions | 0.67 | 0.75 | 0.79 | **0.82** |
| 10 medical reactions, name written into the question | 0.74 | 0.84 | 0.86 | **0.90** |

| Ranking score | ColBERT | Quail |
|---|---|---|
| Rep offers a discount | 0.96 | **0.99** |
| Customer commits to buying | 0.96 | **0.99** |
| Claim contains a date | 0.82 | **1.00** |
| Cited case does not apply | 0.79 | **0.95** |
| Customer is frustrated, customer messages only | 0.73 | **0.92** |

On all support rows, ColBERT scores 0.45 on frustration. That number mostly reflects the bad rows in the key, so don't quote it. `results/rare.json` still uses all rows; `results/frustration_check.json` has the corrected numbers.

### BM25 and Shimmer

[Shimmer](https://huggingface.co/minishlab/shimmer) is a trained replacement for BM25 with 76k parameters. It needs no GPU. A fixed table links related words, so "music" in a review also counts a little toward "soundtrack". Both got the same keywords as ColBERT.

| Ranking score | Longest review first | BM25 | Shimmer | ColBERT |
|---|---|---|---|---|
| 15 movie questions | 0.65 | 0.60 | 0.69 | **0.81** |

It beats BM25's ranking score on 33 of the 38 questions in the Evals tab, and ColBERT's on 7. The top 25s are about as good as BM25's. By default it reads only the first 2,048 tokens of a text. Here it reads all of it, which barely changes the scores.

### Who checks the answer key?

**Opus 5.6 on the 7 stream questions.** Opus 5.6 at medium effort read the full text of all 424 rows in the four top 25s, without seeing the key, the scores or the tool. These are the YES rows it counts in each top 25, next to the key's count.

| Question | BM25 key / Opus | Shimmer key / Opus | ColBERT key / Opus | Quail key / Opus |
|---|---|---|---|---|
| Discusses the soundtrack | 25 / 25 | 25 / 25 | 25 / 25 | 25 / 25 |
| Names an actor | 19 / 18 | 20 / 17 | 25 / 25 | 25 / 25 |
| Rep offers a discount | 19 / 20 | 22 / 24 | 18 / 24 | 24 / 25 |
| Claim contains a date | 3 / 3 of 5 | 3 / 3 of 10 | 17 / 18 | 25 / 25 |
| Customer is frustrated | 7 / 7 | 11 / 9 | 13 / 11 | 20 / 12 |
| Liked the pacing | 17 / 7 | 16 / 7 | 20 / 12 | 18 / 20 |
| Patient had hypovolaemia | 0 of 0 | 1 / 2 | 2 / 5 | 5 / 9 |

**All 500 claims.** For "Claim contains a date", Opus 5.6 then read every claim in the table, also without seeing the key. This gives it a real top 25 and a ranking score.

| Ranking score | BM25 | Shimmer | ColBERT | Quail | Opus 5.6 |
|---|---|---|---|---|---|
| By the key (67 YES) | 0.520 | 0.514 | 0.815 | 0.999 | 0.999 |
| By Opus's labels (61 YES) | 0.522 | 0.517 | 0.826 | 0.998 | |

Opus agrees with the key on 492 of 500 claims. The key says YES to four claims that only name a decade ("the 1970s"), one that only names a month, the "19th G7 summit" and the film title "November Rule". Opus says NO to those seven. Opus says YES to "before 2000", and the key says NO.

**All 500 court excerpts.** For "Cited case does not apply", a harder question, Opus 5.6 also read every row.

| | BM25 | Shimmer | ColBERT | Quail | Opus 5.6 |
|---|---|---|---|---|---|
| Right in top 25, by the key (15 YES) | 4 | 2 | 6 | 10 | 12 |
| Ranking score by the key | 0.733 | 0.678 | 0.793 | 0.952 | 0.978 |
| Ranking score by Opus's labels (14 YES) | 0.789 | 0.785 | 0.791 | 0.945 | |

Opus agrees with the key on 489 of 500 excerpts, but most of those are clear NO rows. Only 9 rows are YES for both. With so few YES rows, one row can move these scores noticeably.

It ran as Claude Code agents, not through the API, so there is no cost to compare. It is one run and one AI's opinion. On customer frustration it was unsure about 30 of 45 rows, because it read "with the agent" more strictly than the key did.

**An earlier check.** Claude labeled ColBERT's and Quail's top 25 for the five rare yes/no questions, without seeing the key, the scores or which tool picked each row. It agreed with the key on 165 of 210 rows (79%).

| YES rows in the top 25 | ColBERT: key | ColBERT: Claude | Quail: key | Quail: Claude |
|---|---|---|---|---|
| Customer is frustrated | 13 | 23 | 20 | 22 |
| Rep offers a discount | 18 | 24 | 24 | 25 |
| Customer commits to buying | 14 | 18 | 20 | 25 |
| Claim contains a date | 17 | 18 | 25 | 25 |
| Cited case does not apply | 6 | 4 | 10 | 8 |
| **Total out of 125** | **68** | **87** | **99** | **105** |

Quail stays ahead, but by less. Claude's labels are a second AI opinion, not human labels, and it marked 47 of the 210 rows as unsure.

### ColBERT first, then Quail

ColBERT keeps some of the 5,000 reviews and Quail reads only those. This is simulated from saved scores, not run as a live pipeline.

| Reviews Quail reads | Yes/no accuracy (F1) | Cost vs Quail alone |
|---|---|---|
| All 5,000 | 0.84 | 100% |
| ColBERT's top 3,000 | 0.79 | 72% |
| ColBERT's top 2,000 | 0.72 | 53% |
| ColBERT's top 1,000 | 0.58 | 30% |

On the five movie topics that under 20% of reviews discuss, keeping 2,000 costs about half as much and F1 only drops from 0.82 to 0.77.

### Bigger ColBERT models

On the 15 movie questions, LateOn (149M) and mLateOn (307M) both averaged 0.80, against 0.82 for the 33M model. The best wording also differed: keywords for the small model, a full question for LateOn, a statement for mLateOn.

### Open question: two documents in one prompt

Quail did worse when the topic was passed as a second document instead of being written into the question.

- On the 10 medical reactions, its ranking score was 0.76 with two documents and 0.90 with the name in the question. The second format cost about 40 times more per reaction.
- The benchmark's own movie aspect join returned 530 matches, against 19,709 in the key. 524 of the 530 match the key.

I don't know whether the cause is the small model, the wording or this setup. Because of this, ignore the `quail_if` scores for movie aspects in `results/comparison*.json`.

## Run it

You need [uv](https://docs.astral.sh/uv/). The GPU steps also need a [Modal](https://modal.com) account and cost money.

```bash
uv sync
```

**1. Build the data (no GPU).** The texts have their own licenses (see [Sources and licenses](#sources-and-licenses)), so only short excerpts are in this repo, plus the court rows shown on the Evals tab.

```bash
uv run prep.py
uv run prep_rare.py
uv run prep_react.py
```

**2. Score with ColBERT (T4).**

```bash
uv run modal run --detach colbert_modal.py --run full
uv run modal run --detach colbert_modal.py --run lateon --model lightonai/LateOn --only reviews
uv run modal run --detach colbert_modal.py --run mlateon --model lightonai/mLateOn --only reviews
uv run modal run --detach colbert_modal.py --run rare_small --data rare_
uv run modal run --detach colbert_modal.py --run rare_lateon --model lightonai/LateOn --data rare_
```

**3. Score with Quail (H100).** Run each with `--mode check` first. That plans the queries without a GPU.

```bash
uv run modal run --detach quail_modal.py --mode full
uv run modal run --detach quail_rare_modal.py --mode full
uv run modal run --detach quail_react_modal.py --mode full
```

**4. Copy the scores from the Modal volume.** Repeat for each run: `full`, `lateon`, `mlateon`, `rare_small`, `rare_lateon`, `quail_full`, `quail_rare_full` and `quail_react_full`.

```bash
uv run modal volume get quail-colbert /full results/
```

**5. Find the words ColBERT matched (CPU on Modal).** This reads the token vectors that step 2 saved on the volume, so nothing is scored again. It took under 3 minutes, including building the image. It needs `scores.json` and `windows.json` from step 4, and stops if its scores differ from the saved ones.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run colbert_matches_modal.py
```

**6. Compare (no GPU).** Run these in order, because some read the files that earlier ones write.

| Script | What it does |
|---|---|
| `evaluate.py full` | ColBERT against the key. Also run it with `lateon` and `mlateon` |
| `uv run --with "model2vec[sparse]==0.13.0" shimmer.py` | Shimmer's scores, and the words it counted. Run it before the scripts below |
| `baselines.py` | BM25, Shimmer and review length |
| `compare.py` | ColBERT against Quail. Set `COLBERT_RUN=lateon` or `mlateon` for the others |
| `check_join.py` | Checks the aspect join and Quail's F1 |
| `cascade.py` | ColBERT first, then Quail. Also takes `COLBERT_RUN` |
| `models.py` | The three ColBERT models |
| `evaluate_rare.py` | The 63 rare questions |
| `evaluate_react.py` | The two prompt formats on 10 medical reactions |
| `frustration_check.py` | Who is speaking in the "frustrated" rows |
| `make_side_by_side.py` | Builds the Notes tab (`explorers/notes.html`) and two pages with the top 25 from BM25, Shimmer, ColBERT and Quail: `explorers/side_by_side_excerpts.html` for the site, and `explorers/side_by_side.html` with the full texts, which git ignores. ColBERT's highlights come from step 5 |
| `source_links.py <folder>` | Finds the Hugging Face row for each movie review and medical report, for the "full text" links. Its result is already in the repo. To redo it, download the three files it lists, then run `make_side_by_side.py` again |
| `claude_vs_key.py` | Claude's labels against the key. Needs the full-text page above |

`find_rare.py` lists every yes/no question in the benchmark with its share of matches. `make_blind.py <folder>` writes the shuffled rows that Claude labeled. `make_blind_opus.py <folder>` does the same for the rows Opus 5.6 judged, and its labels are in `results/opus_labels/`.

## Code map

`explorers/flow.html` shows the main steps on one screen. It is the Code tab of the site. `explorers/code_map.html` shows every script, function and file. Both are built from the code and `pipeline.json`. `make_examples.py` writes the examples in the Code tab. They are short excerpts.

## What is tracked

Git has the code and the summary results. The benchmark texts, the answer key, the raw per-document scores and the full-text page are ignored, because they are large or contain full texts. Court rows are shown in full on the site. For the rest, the site only has short excerpts, though a few texts are short enough to appear whole.

## Sources and licenses

The code in this repo is MIT licensed (see [LICENSE](../LICENSE)). That does not cover the source texts below or the excerpts of them in this repo.

[QUAIL-B](https://github.com/fsdatalab/quail-bench) is MIT licensed. The yes/no prompts in `quail_prompts.py` are copied from it, and its license is in `LICENSE-quail-bench`. That license does not cover the source texts, which keep their own:

| Texts | Source | License |
|---|---|---|
| Movie reviews | [IMDB reviews](https://ai.stanford.edu/~amaas/data/sentiment/) | None stated |
| Medical reports | [BioDEX](https://github.com/KarelDO/BioDEX), from PubMed and PubMed Central | Varies by paper. Some are non-commercial, and some do not allow edited copies |
| Court excerpts | [LePaRD](https://huggingface.co/datasets/rmahari/LePaRD) | CC BY-NC-SA 4.0 |
| Sales calls | [CRMArena-Pro](https://huggingface.co/datasets/Salesforce/CRMArenaPro) | CC BY-NC 4.0 |
| Claims | [FEVER](https://huggingface.co/datasets/fever/fever) | Wikipedia's terms, or CC BY-SA 3.0 |
| Support messages | [tau-bench](https://github.com/sierra-research/tau-bench) | MIT |
