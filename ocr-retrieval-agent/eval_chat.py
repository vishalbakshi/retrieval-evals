"""Hold 10 conversations and save a full trace of each turn to results/chats.jsonl.

    python eval_chat.py          # all 10
    python eval_chat.py 1 3      # only conversations 1 and 3

The automatic checks below catch bad calls, missing citations and numbers that no
tool returned. Whether an answer is right still needs a person to read it.
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

from openai import OpenAI

import apollo_chat as ac

LOG = Path(os.getenv("CHAT_LOG", "results/chats.jsonl"))
CONVERSATIONS = [
    ["What did Armstrong say when he stepped off the LM?", "What time was that?", "Who was talking just before him?"],
    ["Who was at 04 06 45 40?", "What was said right after that?", "Which page is that on?"],
    ["What did the crew see of Mount Marilyn?", "Who described it?", "What did they call the feature after it?"],
    ["What did President Nixon say to the astronauts on the Moon?", "How did Armstrong answer?", "What was the timestamp?"],
    ["What did they have for dinner on day 12 of the mission?", "Are you sure?", "How many days did the mission last, according to the transcript?"],
    ["What was said at 00 02 54 46?", "What was the error about?", "What separation time was right?"],
    ["Was there a program alarm during the descent?", "Which number was it?", "What did Houston tell them to do?"],
    ["What did Collins say about losing sight of the LM from orbit?", "Did he ever find it?", "Quote one line where he looks for it."],
    ["What did the crew say about the Beatles?", "Did they play any music at all?", "Which page says so?"],
    ["What did Aldrin say about the lunar soil?", "Did he mention how deep the core tubes went?", "Read that page and tell me who asked about it."],
]


if __name__ == "__main__":
    client = OpenAI(base_url=ac.LM_URL, api_key=os.getenv("LM_KEY", "none"))
    tools = ac.make_tools(ac.Searcher(), ac.clean_pages())
    done = [json.loads(l) for l in LOG.read_text().splitlines()] if LOG.exists() else []
    done = [t for t in done if "error" not in t]
    only = {int(a) for a in sys.argv[1:]}
    for n, questions in enumerate(CONVERSATIONS, 1):
        if only and n not in only:
            continue
        turns = [t for t in done if t["conversation"] == n]
        for q in questions[len(turns):]:  # safe to stop and restart
            print(f"\n[{n}] you> {q}")
            t = ac.answer(client, tools, turns, q, path=LOG, conversation=n)
            print(f"{t['reply']}\n   {t['seconds']}s, problems: {t['problems']}", flush=True)
            done.append(t)
    counts, used = Counter(), Counter()
    for t in done:
        used.update(c["tool"] for c in ac.tool_calls(t))
        counts.update({p.split(":")[0] for p in t["problems"]} or {"clean"})
    print("\nturns by result:", dict(counts), "\ntool calls:", dict(used))
