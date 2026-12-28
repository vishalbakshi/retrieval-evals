"""Build the Evals and Notes tabs from results/.

    python make_pages.py

Page scans are saved to explorers/scans/. New ones need AS11_TEC.PDF.
"""
import json
import re
import zlib
from pathlib import Path

RUNS = [("off", "Thinking off", "results/chats_thinking_off.jsonl"), ("on", "Thinking on", "results/chats_thinking_on.jsonl")]
SCANS = Path("explorers/scans")
load = lambda p: json.loads(Path(p).read_text())


def save_scans(pages):
    SCANS.mkdir(parents=True, exist_ok=True)
    missing = sorted(p for p in pages if not (SCANS / f"{p}.png").exists())
    if missing:
        import pypdfium2 as pdfium
        from apollo_chat import render
        pdf = pdfium.PdfDocument("AS11_TEC.PDF")
        for p in missing:
            render(pdf, p).resize((924, 1155)).convert("L").quantize(4).save(SCANS / f"{p}.png", optimize=True)


def chats():
    """The conversations, with both runs' steps and Claude's reading of each answer."""
    convs = load("results/claude_reading.json")
    for run, _, path in RUNS:
        for t in map(json.loads, Path(path).read_text().splitlines()):
            turns = convs[t["conversation"] - 1]["turns"]
            turn = next(x for x in turns if x.get("q", t["question"]) == t["question"] and run not in x.get("runs", {}))
            turn["q"] = t["question"]
            turn.setdefault("runs", {})[run] = {k: t[k] for k in ("model", "effort", "rounds", "reply", "problems", "seconds")}
    return convs


def main():
    convs, search = chats(), load("results/search.json")
    turns = [t for c in convs for t in c["turns"]]
    pages = {p for t in turns for p in t["pages"]}
    for t in turns:
        for r in t["runs"].values():
            pages |= {int(p) for x in r["rounds"] for c in x["calls"] for p in re.findall(r"\[page (\d+)\]", c["result"])}
            pages |= {json.loads(c["args"])["page"] for x in r["rounds"] for c in x["calls"] if c["tool"] == "read_page"}
    pages |= {p for q in search["questions"] for p in q["pages"]}
    pages |= {p for tool in search["tools"] for top in tool["top"] for p, _ in top}
    save_scans(pages)

    data = {"runs": [{"id": i, "name": n} for i, n, _ in RUNS], "chats": convs, "search": search}
    text = json.dumps(data, ensure_ascii=False)
    data["version"] = f"{zlib.crc32(text.encode()):08x}"   # goes into exports, to match notes with results
    html = Path("explorers/evals.template.html").read_text().replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
    Path("explorers/evals.html").write_text(html)

    from apollo_chat import SYSTEM
    count = lambda run, v: sum(t["reading"][run][0] == v for t in turns)
    facts = {"SYSTEM": SYSTEM.replace("&", "&amp;").replace("<", "&lt;")}
    for run, _, _ in RUNS:
        rs = [t["runs"][run] for t in turns]
        facts |= {f"{run}_{v}": count(run, v) for v in ("right", "partly", "wrong", "blank")}
        facts |= {f"{run}_seconds": sorted(r["seconds"] for r in rs)[len(rs) // 2], f"{run}_uncited": sum("no citation" in r["problems"] for r in rs),
                  f"{run}_calls": sum(len(x["calls"]) for r in rs for x in r["rounds"])}
    notes = Path("explorers/notes.template.html").read_text()
    notes = re.sub(r"\{\{(\w+)\}\}", lambda m: str(facts[m[1]]), notes)
    Path("explorers/notes.html").write_text(notes)
    print(f"evals.html {len(html) / 1e6:.1f} MB, {len(turns)} questions, {len(pages)} scans")
    print({k: v for k, v in facts.items() if k != "SYSTEM"})


if __name__ == "__main__":
    main()
