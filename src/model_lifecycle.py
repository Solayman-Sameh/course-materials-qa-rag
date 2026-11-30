"""Warm and release the two Ollama models used by the local application."""
import httpx
from .config import EMBED_MODEL, LLM_MODEL, OLLAMA_URL


def request(path, payload):
    response = httpx.post(f"{OLLAMA_URL.rstrip('/')}{path}", json=payload, timeout=180)
    response.raise_for_status()
    return response.json()


def warm_models():
    print(f"Loading embedding model: {EMBED_MODEL}...", flush=True)
    request("/api/embed", {"model": EMBED_MODEL, "input": "search_query: warmup", "keep_alive": -1})
    print(f"Loading language model: {LLM_MODEL}...", flush=True)
    request("/api/generate", {"model": LLM_MODEL, "prompt": "", "stream": False,
                              "keep_alive": -1, "options": {"num_ctx": 4096}})
    print("Both models are ready.", flush=True)


def unload_models():
    for model in dict.fromkeys((LLM_MODEL, EMBED_MODEL)):
        try:
            request("/api/generate", {"model": model, "prompt": "", "stream": False, "keep_alive": 0})
            print(f"Unloaded {model}.", flush=True)
        except (httpx.HTTPError, ValueError) as exc:
            print(f"Could not unload {model}: {exc}", flush=True)
