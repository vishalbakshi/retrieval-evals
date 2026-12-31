"""Build the Flowchart tab: every chat turn as a flowchart.

    python make_flowchart.py

Reads the same results as make_pages.py, plus pages.jsonl. Run make_pages.py first if there are
new chats, because it also saves the page scans.
"""
import json
import re
from pathlib import Path

from apollo_chat import SYSTEM, TOOLS, load_pages
from make_pages import RUNS, SCANS, chats


def passages(call):
    """The pages in one tool result, as [page, text] pairs. Same split as the Evals tab."""
    parts = re.split(r"(?m)^\[page (\d+)\] ?", call["result"])
    found = [[int(p), t.strip()] for p, t in zip(parts[1::2], parts[2::2])]
    if call["tool"] == "read_page" and not found and "is not available" not in call["result"] and not call["result"].startswith("Error"):
        found = [[int(json.loads(call["args"])["page"]), call["result"].strip()]]
    return found


def locate(raw, text, cut):
    """Where a passage sits in the stored page, as [start, end], or None.

    The index holds a cleaned copy without table tags, so words are matched, not characters.
    cut = the passage may start and end in the middle of a word (find_text).
    """
    plain = re.sub(r"<[^>]*>|&\w+;", lambda m: " " * len(m[0]), raw)
    words = list(re.finditer(r"\w+", plain))
    have, want = [w[0] for w in words], re.findall(r"\w+", text)
    if cut:
        want = want[1:-1]
    n = min(5, len(want))
    if not n:
        return None
    starts = [i for i in range(len(have) - n + 1) if have[i:i + n] == want[:n]]
    ends = [i + n for i in range(len(have) - n + 1) if have[i:i + n] == want[-n:]]
    pairs = [(abs(e - s - len(want)), s, e) for s in starts for e in ends if e > s]
    if not pairs or min(pairs)[0] > 0.2 * len(want) + 5:
        return None
    _, s, e = min(pairs)
    return [words[s].start(), words[e - 1].end()]


def main():
    raw, convs = load_pages(), chats()
    pages, missed, total = {}, [], 0
    for run, _, path in RUNS:
        rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
        for ci, conv in enumerate(convs):
            mine = [r for r in rows if r["conversation"] == ci + 1]
            for turn, row in zip(conv["turns"], mine, strict=True):
                assert turn["q"] == row["question"]
                turn["runs"][run]["messages"] = row["messages"]
                for r in turn["runs"][run]["rounds"]:
                    for c in r["calls"]:
                        c["passages"] = []
                        for p, text in passages(c):
                            at = locate(raw[p], text, c["tool"] == "find_text")
                            total += 1
                            if not at:
                                missed.append((run, ci + 1, c["tool"], p))
                            c["passages"].append({"page": p, "text": text, "at": at})
                            pages[p] = raw[p]
    no_scan = [p for p in pages if not (SCANS / f"{p}.png").exists()]
    if no_scan:
        raise SystemExit(f"No scan for pages {no_scan}. Run make_pages.py first.")

    data = {"runs": [{"id": i, "name": n} for i, n, _ in RUNS], "chats": convs, "pages": pages,
            "system": SYSTEM, "tools": json.dumps([t["function"] for t in TOOLS], indent=2)}
    html = Path("explorers/flowchart.template.html").read_text()
    html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
    Path("explorers/flowchart.html").write_text(html)
    print(f"flowchart.html {len(html) / 1e6:.1f} MB, {total} passages from {len(pages)} pages")
    print(f"not located in pages.jsonl: {missed or 'none'}")


if __name__ == "__main__":
    main()
