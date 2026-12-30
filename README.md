# retrieval-evals

Code and results from my streams and articles evaluating search and document-processing tools.

`index.html` is the site: one tab per project, with its code map and its evals. Each folder is one project, with its own README, dependencies and results.

| Project | Question |
|---|---|
| [colbert-vs-quail](colbert-vs-quail/) | When is fast search enough, and when should a language model read every row? |
| [ocr-retrieval-agent](ocr-retrieval-agent/) | Can laptop-sized models answer questions about a 626-page scan? |
| [youtube-shorts-evals](youtube-shorts-evals/) | When SQL groups by a model's answer, does it make a snapshot of the table? |

## The site

Open `index.html` in a browser, or serve this folder with GitHub Pages.

After changing a project's scripts, update its `pipeline.json` and rebuild its code map:

```bash
python3 scripts/code_map.py colbert-vs-quail
```

To add a project, add an entry to `PROJECTS` in `index.html`.

## License

The code is MIT licensed. Dataset texts and excerpts keep their own licenses, listed in each project's README.
