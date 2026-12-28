"""Run the chat test on a Modal GPU, with the same Ollama version and model as locally.

    modal run chat_modal.py --only 1
    modal run chat_modal.py --effort none --out results/chats_thinking_off.jsonl

Ollama and eval_chat.py run in the same container, so nothing is reachable from outside.
"""
import os
import time
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
import modal  # noqa: E402

OLLAMA = "0.33.3"
GPU, GPU_DOLLARS_PER_SEC = "A10", 0.000275   # modal.com/pricing, Dec 2026
HERE = Path(__file__).parent

app = modal.App("apollo-chat")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "zstd")
    .run_commands(f"curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION={OLLAMA} sh")
    .pip_install("uv")
    .add_local_file(HERE / "requirements.txt", "/setup/requirements.txt", copy=True)
    .add_local_file(HERE / "overrides.txt", "/setup/overrides.txt", copy=True)
    .run_commands(
        "uv pip install --system -r /setup/requirements.txt --override /setup/overrides.txt",
        "hf download answerdotai/answerai-colbert-small-v1")
)
for name in ("apollo_chat.py", "eval_chat.py", "pages.jsonl", "index.pt"):
    image = image.add_local_file(HERE / name, f"/app/{name}")
models = modal.Volume.from_name("apollo-ollama", create_if_missing=True)


@app.function(image=image, gpu=GPU, cpu=4, volumes={"/root/.ollama": models},
              timeout=1800, scaledown_window=2, retries=0)
def run(model, effort, only):
    import subprocess
    import urllib.request
    start = time.time()
    server = subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              env={**os.environ, "OLLAMA_CONTEXT_LENGTH": "16384"})
    for _ in range(30):
        try:
            urllib.request.urlopen("http://localhost:11434", timeout=2)
            break
        except OSError:
            time.sleep(1)
    subprocess.run(["ollama", "pull", model], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    models.commit()
    log = Path("/tmp/chat.jsonl")
    done = subprocess.run(["python", "eval_chat.py", *only.split()], cwd="/app", env={
        **os.environ, "LM_MODEL": model, "LM_EFFORT": effort, "CHAT_LOG": str(log)})
    print(subprocess.run("ollama list; ollama ps", shell=True, capture_output=True, text=True).stdout)
    server.terminate()
    return log.read_text() if log.exists() else "", done.returncode, time.time() - start


@app.local_entrypoint()
def main(model: str = "qwen3.5:2b", effort: str = "", only: str = "",
         out: str = "results/chats.jsonl"):
    if Path(out).exists():
        raise SystemExit(f"{out} exists. Move it or pass another --out.")
    text, code, seconds = run.remote(model, effort, only)
    Path(out).parent.mkdir(exist_ok=True)
    Path(out).write_text(text)
    print(f"{text.count(chr(10))} turns saved to {out}. Exit code {code}. "
          f"{seconds:.0f} s, about ${seconds * GPU_DOLLARS_PER_SEC:.2f} of GPU time.")
