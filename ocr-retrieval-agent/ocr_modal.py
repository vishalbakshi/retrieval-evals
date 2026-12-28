"""Run the OCR step on a Modal GPU instead of locally.

    modal run ocr_modal.py --pages 1-10
    modal run ocr_modal.py                       # all pages, skips finished ones

Pages are rendered here, read on the GPU, and appended to pages.jsonl here,
so it is safe to stop and restart.
"""
import os
import time
from pathlib import Path

# Older workspaces default to an image builder this client no longer supports.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
import modal  # noqa: E402

REVISIONS = {
    "lightonai/LightOnOCR-2-1B": "be7c41313c30e940fe5571de59e5fabc779e00c8",
    "lightonai/LightOnOCR-2-1B-base": "c1bc8eb6625be7b34178ff53481b242f7b8ffcb8",
}
OCR_MODEL = "lightonai/LightOnOCR-2-1B-base"
GPU, GPU_DOLLARS_PER_SEC = "A10", 0.000275   # modal.com/pricing, Dec 2026
MAX_TOKENS = 2048
BATCH = 64

app = modal.App("apollo-ocr")
image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.36.0")
cache = modal.Volume.from_name("apollo-hf-cache", create_if_missing=True)


@app.cls(image=image, gpu=GPU, volumes={"/root/.cache/huggingface": cache},
         timeout=1800, scaledown_window=60, max_containers=1)
class Reader:
    model: str = modal.parameter()

    @modal.enter()
    def start(self):
        # Modal restarts a container forever if startup raises, and bills for it.
        # Keep the error and raise it from read(), which ends the run instead.
        self.error = None
        try:
            self.load()
        except Exception:
            import traceback
            self.error = traceback.format_exc()

    def load(self):
        from vllm import LLM
        self.llm = LLM(self.model, revision=REVISIONS[self.model], dtype="bfloat16",
                       max_model_len=8192, limit_mm_per_prompt={"image": 1},
                       gpu_memory_utilization=0.85)

    @modal.method()
    def read(self, pngs):
        if self.error:
            raise RuntimeError("Model failed to load:\n" + self.error)
        import base64
        from vllm import SamplingParams
        chats = [[{"role": "user", "content": [{"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(p).decode()}}]}] for p in pngs]
        start = time.time()
        outs = self.llm.chat(chats, SamplingParams(temperature=0, max_tokens=MAX_TOKENS))
        seconds = time.time() - start
        return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason) for o in outs], seconds


@app.local_entrypoint()
def main(pdf: str = "AS11_TEC.PDF", pages: str = "", model: str = OCR_MODEL,
         out: str = "pages.jsonl"):
    import pypdfium2 as pdfium
    from apollo_chat import load_pages, page_list, render_png, save_page

    doc = pdfium.PdfDocument(pdf)
    done = load_pages(Path(out))
    todo = [n for n in page_list(pages, len(doc)) if n not in done]
    print(f"{model}: {len(todo)} pages to read, {len(done)} already in {out}")
    reader, start, gpu_seconds = Reader(model=model), time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            results, seconds = reader.read.remote([render_png(doc, n) for n in batch])
            gpu_seconds += seconds
            for n, (text, reason) in zip(batch, results):
                if reason != "stop":
                    print(f"page {n}: stopped because of '{reason}', check for looping")
                save_page(f, n, text, f"{model}@{REVISIONS[model][:8]}")
            f.flush()
            print(f"pages {batch[0]}-{batch[-1]}: {seconds:.1f}s reading")
    wall = time.time() - start
    print(f"{gpu_seconds:.1f}s reading, {wall:.1f}s in all including startup, "
          f"about ${wall * GPU_DOLLARS_PER_SEC:.2f} of GPU time (CPU and memory are extra)")
