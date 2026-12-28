"""Scan -> OCR -> ColBERT search -> small LM with tools.

    pip install torch transformers pillow pypdfium2 pylate openai
    python apollo_chat.py ocr AS11_TEC.PDF --pages 1-10
    python apollo_chat.py index
    python apollo_chat.py chat

Chat talks to any OpenAI-compatible server (Ollama, vLLM, llama.cpp).
Set LM_URL and LM_MODEL to switch models.
"""
import argparse
import html
import io
import json
import os
import re
import time
from pathlib import Path

OCR_MODEL = os.getenv("OCR_MODEL", "lightonai/LightOnOCR-2-1B-base")
COLBERT = os.getenv("COLBERT", "answerdotai/answerai-colbert-small-v1")
LM_URL = os.getenv("LM_URL", "http://localhost:11434/v1")
LM_MODEL = os.getenv("LM_MODEL", "qwen3.5:2b")
LM_EFFORT = os.getenv("LM_EFFORT", "")   # "none" turns off thinking in Ollama

PAGES = Path("pages.jsonl")
INDEX = Path("index.pt")
TRACES = Path("traces.jsonl")   # one line per chat turn, stays on this computer
MAX_EDGE = 1540      # longest page edge in pixels
CHUNK_TOKENS = 280   # ColBERT silently ignores everything after 300, markers included
MAX_TOOL_ROUNDS = 5
TEMPERATURE = 0.2
HISTORY_TURNS = 6


# ---------- 1. OCR ----------

def load_pages(path=PAGES):
    if not path.exists():
        return {}
    rows = (json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip())
    return {r["page"]: r["text"] for r in rows}


def save_page(out, page, text, model):
    out.write(json.dumps({"page": page, "model": model, "text": text}) + "\n")
    out.flush()


def page_list(spec, count):
    """'1-10', '5-', '3,11,40-42' or '' for every page."""
    pages = set()
    for part in (spec or "1-").split(","):
        a, dash, b = part.partition("-")
        pages.update(range(int(a or 1), (int(b) if b else count if dash else int(a)) + 1))
    return sorted(n for n in pages if 1 <= n <= count)


def render(pdf, n):
    page = pdf[n - 1]
    return page.render(scale=MAX_EDGE / max(page.get_size())).to_pil().convert("RGB")


def render_png(pdf, n):
    buf = io.BytesIO()
    render(pdf, n).save(buf, format="PNG")
    return buf.getvalue()


def run_ocr(pdf_path, spec):
    import pypdfium2 as pdfium
    import torch
    from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = LightOnOcrForConditionalGeneration.from_pretrained(
        OCR_MODEL, torch_dtype=dtype).to(device)
    processor = LightOnOcrProcessor.from_pretrained(OCR_MODEL)

    done = load_pages()
    pdf = pdfium.PdfDocument(pdf_path)
    with PAGES.open("a", encoding="utf-8") as out:
        for n in page_list(spec, len(pdf)):
            if n in done:
                continue  # safe to stop and restart
            chat = [{"role": "user", "content": [{"type": "image", "image": render(pdf, n)}]}]
            inputs = processor.apply_chat_template(
                chat, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt")
            inputs = {k: v.to(device, dtype) if v.is_floating_point() else v.to(device)
                      for k, v in inputs.items()}
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=2048, do_sample=False)
            new_ids = ids[0, inputs["input_ids"].shape[1]:]
            text = processor.decode(new_ids, skip_special_tokens=True).strip()
            if len(new_ids) >= 2048:
                print(f"page {n}: hit the token limit, check for looping")
            save_page(out, n, text, OCR_MODEL)
            print(f"page {n}: {len(text)} chars")


def suspicious_timestamps(pages):
    """List odd timestamps as (page, line, reason). Reports only, never edits.

    A stamp is a line that starts with a digit group, after any table or
    markdown marks. '--' for unknown seconds is in the original, so it's fine.
    """
    found, last = [], None
    for page, text in sorted(pages.items()):
        for line in text.splitlines():
            line = re.sub(r"<[^>]+>|[|*#]", " ", line).strip()
            m = re.match(r"([\dOoIl]{2}(?:[ :.]+(?:[\dOoIl]{1,3}|--)){2,3})(?=\s+(?:[A-Z]{1,6}\b|\()|\s*$)", line)
            if not m:
                continue
            parts = re.split(r"[ :.]+", m.group(1))
            good = (len(parts) == 4 and all(re.fullmatch(r"\d\d", p) for p in parts[:3])
                    and re.fullmatch(r"\d\d|--", parts[3]))
            if not good:
                found.append((page, line[:60], "badly formed"))
                continue
            d, h, mi = map(int, parts[:3])
            sec = 0 if parts[3] == "--" else int(parts[3])
            if d > 8 or h > 23 or mi > 59 or sec > 59:
                found.append((page, line[:60], "out of range"))
                continue
            now = ((d * 24 + h) * 60 + mi) * 60 + sec
            if last is not None and now < last and parts[3] != "--":
                found.append((page, line[:60], "earlier than the one before it"))
            last = now
    return found


SPEAKERS = {"CDR", "CMP", "LMP", "CC", "SC", "MS", "LCC", "F", "CT", "HORNET", "R", "AB",
            "SWIM", "MSFN", "PRESIDENT", "BEGIN"}


def suspicious_speakers(pages):
    """List entries whose speaker code is not a known one, or whose stamp is unreadable."""
    found = []
    for page, text in sorted(pages.items()):
        for line in text.splitlines():
            if m := re.match(r"\d\d \d\d \d\d (?:\d\d|--) (\S+)", line):
                if m[1] not in SPEAKERS:
                    found.append((page, line[:60], "unknown speaker code"))
            elif re.match(r"[A-Z]{2} [A-Z]{2} \w\w \w\w [A-Z]{2,3} ", line):
                found.append((page, line[:60], "unreadable timestamp"))
    return found


def check():
    pages = clean_pages()
    found = sorted(suspicious_timestamps(pages) + suspicious_speakers(pages))
    for page, line, reason in found:
        print(f"page {page}: {reason}: {line}")
    for page, text in sorted(load_pages().items()):
        if MODEL_NOTE.search(text):
            print(f"page {page}: the OCR model added a remark of its own (left out of the index)")
    for reason in sorted({f[2] for f in found}):
        print(f"{sum(f[2] == reason for f in found):5} {reason}")
    print("Nothing was changed.")


# ---------- 2. Chunk, embed, search ----------

MODEL_NOTE = re.compile(r"^\W*Note: The (?:original |handwritten )?(?:document|annotation).*", re.M | re.S)
STAMP_LINE = re.compile(r"\s*\d\d \d\d \d\d (\d\d|--)")


def clean_page(text):
    """Turn raw OCR into one line per entry: '00 01 44 26 CMP Roger. ...'

    Removes layout only (tables, markdown, line wraps). Words, numbers and
    timestamps stay exactly as the OCR read them, mistakes included.
    """
    # The scan has no column headings. The model adds 'Time | Channel | ...' itself.
    text = re.sub(r"<thead>.*?</thead>", lambda m: m[0] if re.search(r"\d\d \d\d", m[0]) else "",
                  text, flags=re.S)
    text = re.sub(r"<br ?/?>", " ", text)
    text = re.sub(r"<tr[^>]*>(.*?)</tr>",
                  lambda m: "\n\n" + " ".join(m[1].split()) + "\n\n", text, flags=re.S)
    text = html.unescape(re.sub(r"</?[a-z][^>]*>", " ", text))
    text = re.sub(r"\$[_^]?\{?(\w+)\}?\$", r"\1", text)       # DELTA-V$_C$ -> DELTA-VC
    # On a few pages the model signs off with remarks about its own output.
    text = MODEL_NOTE.sub("", text)
    entries, open_entry = [], False
    for line in text.splitlines():
        line = re.sub(r"^\s*(#+ |\|)|\|\s*$|^\s*-{3,}\s*$", "", line).strip()
        if not line:
            open_entry = False
        elif open_entry and not STAMP_LINE.match(line):
            wrapped = re.search(r"[a-z]-$", entries[-1]) and line[0].islower()
            entries[-1] = entries[-1][:-1] + line if wrapped else entries[-1] + " " + line
        else:
            entries.append(line)
            open_entry = True
    return "\n".join(" ".join(e.split()) for e in entries)


def clean_pages():
    return {p: clean_page(t) for p, t in load_pages().items()}


def chunk_page(page, text, count):
    """Group whole entries up to CHUNK_TOKENS. count(text) gives ColBERT tokens."""
    parts = []
    for line in text.splitlines():
        words = line.split()
        while words:  # nearly always one pass; only a very long entry is split
            n = len(words)
            while count(" ".join(words[:n])) > CHUNK_TOKENS:
                n = n * 9 // 10
            parts.append(" ".join(words[:n]))
            words = words[n:]
    chunks, cur = [], []
    for part in parts:
        if cur and count("\n".join(cur + [part])) > CHUNK_TOKENS:
            chunks.append({"page": page, "text": "\n".join(cur)})
            # Repeat the last entry for context when there is room for it.
            cur = cur[-1:] if count("\n".join(cur[-1:] + [part])) <= CHUNK_TOKENS else []
        cur.append(part)
    if cur:
        chunks.append({"page": page, "text": "\n".join(cur)})
    return chunks


def load_colbert():
    from pylate import models
    # CPU on purpose: on an Intel Mac, PyLate picks the Radeon GPU, which returns wrong vectors.
    return models.ColBERT(model_name_or_path=COLBERT, device="cpu")


def pack(vecs, kind):
    """Compress document vectors into a dict of tensors. Queries always stay float.

    int8 spreads each dimension's own range over 256 steps.
    1bit keeps only signs, as in https://www.mixedbread.com/blog/asymmetric-quant
    This model's vectors nearly all point the same way, so the shared part (the
    mean) is removed first, from documents here and from queries in search().
    """
    import numpy as np
    import torch
    if kind == "1bit":
        mean = vecs.mean(0)
        rest = vecs - mean
        return {"data": torch.from_numpy(np.packbits(rest.numpy() > 0, axis=1)),
                "scale": rest.abs().mean(0), "query_shift": mean}
    if kind == "int8":
        low, high = vecs.min(0).values, vecs.max(0).values
        steps = ((vecs - low) / (high - low) * 255).round()
        return {"data": steps.to(torch.uint8), "scale": (high - low) / 255, "low": low}
    return {"data": vecs.half()}


def unpack(packed, kind):
    import numpy as np
    import torch
    if kind == "1bit":
        bits = torch.from_numpy(np.unpackbits(packed["data"].numpy(), axis=1)).float()
        return (bits * 2 - 1) * packed["scale"]
    if kind == "int8":
        return packed["data"].float() * packed["scale"] + packed["low"]
    return packed["data"].float()


def build_index(kind):
    import torch
    pages = clean_pages()
    if not pages:
        raise SystemExit("No pages yet. Run the ocr step first.")
    encoder = load_colbert()
    count = lambda t: len(encoder.tokenizer(t, add_special_tokens=False)["input_ids"])
    chunks = [c for p, t in sorted(pages.items()) for c in chunk_page(p, t, count)]
    vecs = encoder.encode([c["text"] for c in chunks], is_query=False,
                                 batch_size=32, show_progress_bar=True)
    vecs = [torch.as_tensor(v).float().cpu() for v in vecs]
    torch.save({"chunks": chunks, "kind": kind, "lengths": [len(v) for v in vecs],
                "vecs": pack(torch.cat(vecs), kind)}, INDEX)
    print(f"{len(chunks)} chunks indexed as {kind}, {INDEX.stat().st_size / 1e6:.1f} MB")


class Searcher:
    """Exact MaxSim. A few thousand chunks don't need an approximate index."""

    def __init__(self, encoder=None):
        import torch
        self.torch = torch
        data = torch.load(INDEX, weights_only=True)  # plain data only, safe for a shared file
        self.chunks, self.lengths = data["chunks"], data["lengths"]
        self.use(data["vecs"], data["kind"])
        lengths = torch.tensor(self.lengths)
        self.pad = torch.arange(self.docs.shape[1])[None] >= lengths[:, None]
        self.encoder = encoder or load_colbert()

    def use(self, packed, kind):
        vecs = unpack(packed, kind).split(self.lengths)
        self.docs = self.torch.nn.utils.rnn.pad_sequence(vecs, batch_first=True)
        self.query_shift = packed.get("query_shift", 0)

    def search(self, query, k=4):
        q = self.torch.as_tensor(self.encoder.encode([query], is_query=True)[0]).float().cpu()
        q = q - self.query_shift
        sims = self.torch.einsum("qd,ntd->nqt", q, self.docs)
        sims = sims.masked_fill(self.pad[:, None, :], float("-inf"))
        scores = sims.max(-1).values.sum(-1)
        best = scores.topk(min(k, len(self.chunks))).indices.tolist()
        return [self.chunks[i] for i in best]


# ---------- 3. Tools ----------

def tool_spec(name, description, arg, arg_type, arg_description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": [arg], "properties": {
            arg: {"type": arg_type, "description": arg_description}}}}}


TOOLS = [
    tool_spec("search", "Find passages by meaning. Use for most questions.",
              "query", "string", "What to look for, in plain words"),
    tool_spec("find_text", "Find exact text, such as a timestamp or a name.",
              "text", "string", "Exact text, for example '04 06 45'"),
    tool_spec("read_page", "Read one whole page, for context around a passage.",
              "page", "integer", "PDF page number"),
]


def make_tools(searcher, pages):
    def show(hits):
        return "\n\n".join(f"[page {h['page']}]\n{h['text']}" for h in hits) or "No matches."

    def find_text(text):
        words = str(text).split()
        if not words:
            return "Error: text is empty."
        pattern = re.compile(r"\s+".join(map(re.escape, words)), re.I)
        hits = []
        for p, t in sorted(pages.items()):
            for m in pattern.finditer(t):
                hits.append({"page": p, "text": t[max(0, m.start() - 200):m.end() + 300]})
                if len(hits) == 5:
                    return show(hits)
        return show(hits)

    return {
        "search": lambda query: show(searcher.search(str(query))),
        "find_text": find_text,
        "read_page": lambda page: pages.get(int(page), f"Page {page} is not available."),
    }


def call_tool(tools, name, raw_args):
    """Return errors as text so the model can correct itself."""
    try:
        return tools[name](**json.loads(raw_args or "{}"))
    except KeyError:
        return f"Error: no tool called {name}. Choose from {list(tools)}."
    except (TypeError, ValueError) as e:
        return f"Error: bad arguments ({e})."


# ---------- 4. Conversation loop ----------

SYSTEM = """You answer questions about the Apollo 11 air-to-ground transcript.
Always look things up with a tool before stating a fact from the transcript.
Cite pages like [page 12]. If the tools don't show the answer, say so.
CDR is Armstrong, CMP is Collins, LMP is Aldrin, CC is Mission Control.
Timestamps are days, hours, minutes, seconds since launch.
The text comes from OCR, so it may contain mistakes. IMP and LMF mean LMP."""


def problems(reply, calls, seen):
    """What a script can spot in an answer. seen = all tool results in this chat so far."""
    found = [f"bad call: {c['result'][:80]}" for c in calls if c["result"].startswith("Error")]
    if not calls:
        found.append("no tool used")
    cited = {int(p) for p in re.findall(r"pages? (\d+)", reply, re.I)}
    known = {int(p) for p in re.findall(r"\[page (\d+)\]", seen)}
    known |= {int(p) for c in calls if c["tool"] == "read_page"
              for p in re.findall(r"\d+", c["args"])}
    # Saying that nothing was found needs no citation.
    if not cited and not re.search(r"(no|not|n't|unable|cannot)\b.{0,60}(find|found|show|mention"
                                   r"|contain|record|available|match)", reply, re.I):
        found.append("no citation")
    if cited - known:
        found.append(f"cites pages no tool returned: {sorted(cited - known)}")
    for stamp in re.findall(r"\b\d\d \d\d \d\d \d\d\b", reply):
        if stamp not in seen:
            found.append(f"timestamp not in any tool result: {stamp}")
    return found


def answer(client, tools, turns, question, path=TRACES, **labels):
    """Answer one question and append its trace to path. turns = earlier traces in this chat."""
    messages = [{"role": "system", "content": SYSTEM}]
    # Tool output stays in its own turn, so a small model isn't swamped later.
    for t in turns[-HISTORY_TURNS:]:
        messages += [{"role": "user", "content": t["question"]},
                     {"role": "assistant", "content": t["reply"]}]
    messages.append({"role": "user", "content": question})
    trace = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **labels, "model": LM_MODEL,
             "effort": LM_EFFORT, "temperature": TEMPERATURE, "question": question,
             "messages": list(messages), "rounds": [], "reply": ""}
    start = time.time()
    try:
        for step in range(MAX_TOOL_ROUNDS + 1):
            # The last round offers no tools, which forces a written answer.
            extra = {"tools": TOOLS} if step < MAX_TOOL_ROUNDS else {}
            if LM_EFFORT:
                extra["reasoning_effort"] = LM_EFFORT
            began = time.time()
            response = client.chat.completions.create(
                model=LM_MODEL, messages=messages, temperature=TEMPERATURE, **extra)
            msg, usage = response.choices[0].message, response.usage
            this = {"thinking": getattr(msg, "reasoning", None) or "", "content": msg.content or "",
                    "calls": [], "seconds": round(time.time() - began, 1),
                    "tokens_in": getattr(usage, "prompt_tokens", None),
                    "tokens_out": getattr(usage, "completion_tokens", None)}
            trace["rounds"].append(this)
            if not msg.tool_calls:
                break
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": c.id, "type": "function", "function": {
                    "name": c.function.name, "arguments": c.function.arguments}}
                for c in msg.tool_calls]})
            for c in msg.tool_calls:
                print(f"  -> {c.function.name}({c.function.arguments})")
                result = call_tool(tools, c.function.name, c.function.arguments)
                this["calls"].append({"tool": c.function.name, "args": c.function.arguments,
                                      "result": result})
                messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
        trace["reply"] = msg.content or "(no answer)"
        seen = "\n".join(c["result"] for t in [*turns, trace] for c in tool_calls(t))
        trace["problems"] = problems(trace["reply"], tool_calls(trace), seen + question)
        turns.append(trace)
        return trace
    except BaseException as e:  # Ctrl-C too: keep what happened so far
        trace["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        trace["seconds"] = round(time.time() - start, 1)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace) + "\n")


def tool_calls(trace):
    return [c for r in trace["rounds"] for c in r["calls"]]


def chat():
    from openai import OpenAI
    if not INDEX.exists():
        raise SystemExit("No index yet. Run the index step first.")
    client = OpenAI(base_url=LM_URL, api_key=os.getenv("LM_KEY", "none"))
    tools, turns = make_tools(Searcher(), clean_pages()), []
    chat_id = time.strftime("%Y%m%d-%H%M%S")
    while True:
        try:
            question = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question in {"quit", "exit"}:
            break
        if question:
            print("\n" + answer(client, tools, turns, question, chat=chat_id)["reply"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("ocr")
    o.add_argument("pdf")
    o.add_argument("--pages", default="", help="for example 1-10 or 3,11,40-42; default is all")
    sub.add_parser("check", help="list suspicious timestamps and speakers")
    i = sub.add_parser("index")
    i.add_argument("--kind", choices=["float", "int8", "1bit"], default="int8")
    sub.add_parser("chat")
    args = ap.parse_args()
    if args.cmd == "ocr":
        run_ocr(args.pdf, args.pages)
    elif args.cmd == "check":
        check()
    elif args.cmd == "index":
        build_index(args.kind)
    else:
        chat()
