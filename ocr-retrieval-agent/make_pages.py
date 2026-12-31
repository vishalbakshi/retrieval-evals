"""Build the Evals and Notes tabs from results/.

    python make_pages.py

Page scans are saved to explorers/scans/. New ones need AS11_TEC.PDF.
"""
import difflib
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


def ocr_examples():
    """Each example: a crop of the scan, and what the OCR model wrote for the same entries."""
    from apollo_chat import clean_pages, load_pages
    raw, clean = load_pages(), clean_pages()
    examples = load("results/ocr_examples.json")
    for e in examples:
        text = clean[e["page"]] if "<table" in raw[e["page"]] else raw[e["page"]]
        e["table"] = "<table" in raw[e["page"]]
        lines, (first, last) = text.splitlines(), e["entries"]
        start = next(i for i, l in enumerate(lines) if l.startswith(first))
        end = len(lines)
        if last:   # stop at the entry after the last one shown
            at = next(i for i, l in enumerate(lines) if i >= start and l.startswith(last))
            end = next((i for i in range(at + 1, len(lines)) if re.match(r"[\dA-Z]{2} [\dA-Z]{2} \d\d \d\d", lines[i])), end)
        e["ocr"] = "\n".join(l for l in lines[start:end] if l.strip())
        e["ocr_parts"], e["scan_parts"] = differences(e["ocr"], e["scan_says"], e.get("by_entry")) if e["scan_says"] else ([[e["ocr"], 0]], None)
        out = Path(f"explorers/spans/{e['id']}.png")
        if not out.exists():
            import pypdfium2 as pdfium
            from apollo_chat import render
            page = render(pdfium.PdfDocument("AS11_TEC.PDF"), e["page"]).convert("L")
            out.parent.mkdir(exist_ok=True)
            page.crop([round(x * page.width / 900) for x in e["box"]]).quantize(16).save(out, optimize=True)
    return examples


def differences(ocr, scan, by_entry=False):
    """Both texts as [piece, differs] pairs, compared word by word, or one whole entry at a time."""
    split = r"(?ms)^\d\d \d\d \d\d \d\d.*?(?=^\d\d \d\d \d\d \d\d|\Z)" if by_entry else r"\s*\S+"
    a, b = re.findall(split, ocr), re.findall(split, scan)
    key = lambda piece: sorted(re.findall(r"[^\s-]+", piece)) if by_entry else piece.strip()
    ops = difflib.SequenceMatcher(None, [str(key(x)) for x in a], [str(key(x)) for x in b], autojunk=False).get_opcodes()
    return ([["".join(a[i:j]), int(op != "equal")] for op, i, j, _, _ in ops if j > i],
            [["".join(b[i:j]), int(op != "equal")] for op, _, _, i, j in ops if j > i])


def main():
    from apollo_chat import SYSTEM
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

    data = {"runs": [{"id": i, "name": n} for i, n, _ in RUNS], "chats": convs, "search": search,
            "ocr": ocr_examples(), "system": SYSTEM}
    text = json.dumps(data, ensure_ascii=False)
    data["version"] = f"{zlib.crc32(text.encode()):08x}"   # goes into exports, to match notes with results
    html = Path("explorers/evals.template.html").read_text().replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
    Path("explorers/evals.html").write_text(html)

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
