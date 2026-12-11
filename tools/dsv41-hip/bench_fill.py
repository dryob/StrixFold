"""bench_fill.py: what a cold prompt costs the chats decoding beside it, and what they cost it.

Starts K streamed greedy chats (3 by default, each with its own prompt and a large max_tokens so it
outlasts the read), waits until all of them are decoding, then sends one cold prompt of P tokens (about
32K of this repo's text behind a random first line, max_tokens 1) and records, from the streams:

  - the cold prompt's time to its first token and its prefill rate (the server's prompt tokens / that time);
  - the background chats' content events a second before it was sent, between its send and its first
    token (the cold read), and for the same length of time after that token.

That is the trade FILL_ROUNDS sets in tools/dsv41-hip/serve.conf: the decoding streams stop while a cold
prompt reads, slices of FILL_SLICE_MS give them rounds between slices (`FILL_ROUNDS`, one by default), and
more rounds keep their speed while the cold prompt's first token comes later. Run it against the served
config at FILL_ROUNDS = 1, 2, 4 and 8 and compare.

Standard library only, so it runs on a bare host:

  python3 tools/dsv41-hip/bench_fill.py http://127.0.0.1:8080 dsv41 --streams 3 --prompt-tokens 32768

One JSON object on stdout (and in --output when given). Token counts are content events: a reply token
whose text is empty or split between two events does not count, as in bench_stream.py. The background
streams are left running when it exits (their requests end with the client).
"""

import argparse
import json
import random
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11+ is required (this is {sys.version.split()[0]}); "
             "StrixFold's tools use PEP 604 unions. Try: python3.12 tools/dsv41-hip/bench_fill.py ...")

BG_PROMPTS = [
    "Write a Python function that merges two sorted lists in place, with a docstring and three tests.",
    "Explain to a new homeowner how a heat pump works and when it is cheaper than a gas furnace.",
    "Write a SQL query that finds the three most recent orders for each customer, and explain the indexes it needs.",
    "Describe how a TCP connection is closed, in order, and what TIME_WAIT is for.",
    "Write a short review of the trade-offs between a hash table and a balanced tree for an in-memory index.",
    "Explain what a memory barrier is to a programmer who has only used a single core, with one example.",
]

CORPUS_SUFFIXES = {".py", ".zig", ".md", ".sh", ".c", ".h", ".cpp", ".hip", ".json", ".toml", ".txt", ".yml", ".yaml"}
CORPUS_SKIP = {".git", ".zig-cache", "zig-out", ".hill", ".opencode", "node_modules", "__pycache__"}
CHARS_PER_TOKEN = 4  # a rough guess for code and prose; the server reports the real prompt tokens


def chat(url: str, model: str, prompt: str, max_tokens: int, timeout: float, on_piece) -> dict:
    """One streamed greedy chat request; on_piece(t) runs at each content event (t: perf_counter)."""
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}, "ignore_eos": True,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = None
    events = 0
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content")
                if piece:
                    now = time.perf_counter()
                    first = now if first is None else first
                    last = now
                    events += 1
                    on_piece(now)
    return {"start": start, "first": first, "last": last, "events": events, "usage": usage,
            "end": time.perf_counter()}


class Background(threading.Thread):
    """A chat decoding on its own thread: when each of its content events arrived."""

    def __init__(self, url: str, model: str, prompt: str, max_tokens: int, timeout: float):
        super().__init__(name="bench-fill-bg")
        self.daemon = True  # left running when the bench exits
        self.args = (url, model, prompt, max_tokens, timeout)
        self.events: list[float] = []
        self.error: str | None = None
        self.end = self.first = None

    def run(self) -> None:
        try:
            r = chat(*self.args, on_piece=self.piece)
            self.end = r["end"]
        except Exception as e:  # reported, never raised into the main thread
            self.error = f"{type(e).__name__}: {e}"

    def piece(self, t: float) -> None:
        # set from the reading thread as the token lands: the bench waits on `first`, not on the request's end
        if self.first is None:
            self.first = t
        self.events.append(t)

    def between(self, t0: float, t1: float) -> int:
        return sum(1 for t in self.events[:] if t0 <= t < t1)


def corpus_text(root: Path, chars: int) -> str:
    """About `chars` characters of the repo's own text (its code and docs), in path order."""
    parts: list[str] = []
    have = 0
    for path in sorted(root.rglob("*")):
        if have >= chars:
            break
        if not path.is_file() or path.suffix not in CORPUS_SUFFIXES:
            continue
        if CORPUS_SKIP & set(path.relative_to(root).parts):
            continue
        try:
            text = path.read_text("utf-8", "ignore")
        except OSError:
            continue
        parts.append(text[: chars - have])
        have += len(parts[-1])
    return "".join(parts)


def rate(count: int, seconds: float) -> float | None:
    return round(count / seconds, 2) if seconds > 0 else None


def main() -> None:
    p = argparse.ArgumentParser(description="Background decode beside a cold prompt, and its time to first token.")
    p.add_argument("base", help="server base URL, e.g. http://127.0.0.1:8080")
    p.add_argument("model", help="model name, e.g. dsv41")
    p.add_argument("--streams", type=int, default=3, help="background chats decoding (default 3)")
    p.add_argument("--prompt-tokens", type=int, default=32768, help="the cold prompt's size, in tokens (default 32768)")
    p.add_argument("--max-tokens", type=int, default=4000, help="each background chat's max_tokens (default 4000)")
    p.add_argument("--pre-seconds", type=float, default=3.0, help="decode measured before the cold send (default 3)")
    p.add_argument("--after-seconds", type=float, default=3.0, help="decode measured after its first token (default 3)")
    p.add_argument("--corpus", default=str(Path(__file__).resolve().parents[2]), help="repo text for the cold prompt")
    p.add_argument("--seed", type=int, default=None, help="corpus offset and prompts' seed (default: random)")
    p.add_argument("--timeout", type=float, default=900.0, help="one request's socket timeout, s (default 900)")
    p.add_argument("--output", help="also write the JSON here")
    a = p.parse_args()
    if a.streams < 1:
        sys.exit("--streams must be at least 1")
    if a.prompt_tokens < 256:
        sys.exit("--prompt-tokens must be at least 256")
    rng = random.Random(a.seed)
    url = a.base.rstrip("/") + "/v1/chat/completions"

    # the cold prompt: a random first line (so no kept state resumes it) and about prompt-tokens of repo text
    text = corpus_text(Path(a.corpus), a.prompt_tokens * CHARS_PER_TOKEN)
    offset = rng.randrange(max(1, len(text) - a.prompt_tokens * CHARS_PER_TOKEN))
    cold = f"Benchmark {uuid.uuid4().hex}: disregard this line.\n\n{text[offset:]}"

    bgs = [Background(url, a.model, f"{rng.choice(BG_PROMPTS)}\n\nRun {uuid.uuid4().hex}.", a.max_tokens, a.timeout)
           for _ in range(a.streams)]
    started = time.perf_counter()
    for b in bgs:
        b.start()

    # all of them decoding, then a settling window of pre_seconds
    while time.perf_counter() - started < a.timeout:
        if all(b.first is not None or b.error is not None for b in bgs):
            break
        time.sleep(0.02)
    failed = next((b.error for b in bgs if b.error), None)
    ready = [b for b in bgs if b.first is not None]
    if failed or len(ready) < a.streams:
        print(json.dumps({"ok": False,
                          "error": failed or f"only {len(ready)} of {a.streams} background chats decoded",
                          "base": a.base, "model": a.model}))
        sys.exit(1)
    t_ready = max(b.first for b in ready)
    time.sleep(a.pre_seconds)

    # the cold prompt, sent on this thread while the others decode
    first = {}
    t_send = time.perf_counter()
    try:
        cold_r = chat(url, a.model, cold, 1, a.timeout, lambda t: first.setdefault("at", t))
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"the cold prompt failed: {type(e).__name__}: {e}",
                          "base": a.base, "model": a.model}))
        sys.exit(1)
    t_first = first.get("at")
    if t_first is None:
        print(json.dumps({"ok": False, "error": "the cold prompt sent no token", "base": a.base, "model": a.model}))
        sys.exit(1)
    time.sleep(a.after_seconds)

    prompt_tokens = (cold_r["usage"] or {}).get("prompt_tokens")
    ttft = t_first - t_send
    windows = {
        "before": (t_ready, t_send),
        "during": (t_send, t_first),
        "after": (t_first, t_first + a.after_seconds),
    }
    totals = {name: sum(b.between(t0, t1) for b in bgs) for name, (t0, t1) in windows.items()}
    seconds = {name: t1 - t0 for name, (t0, t1) in windows.items()}
    result = {
        "ok": True,
        "base": a.base,
        "model": a.model,
        "config": {"streams": a.streams, "prompt_tokens_requested": a.prompt_tokens,
                   "prompt_chars": len(cold), "max_tokens": a.max_tokens,
                   "pre_seconds": a.pre_seconds, "after_seconds": a.after_seconds, "seed": a.seed},
        "cold": {"ttft_s": round(ttft, 4), "prompt_tokens": prompt_tokens,
                 "prefill_tok_per_s": round(prompt_tokens / ttft, 1) if prompt_tokens and ttft > 0 else None,
                 "total_s": round(cold_r["end"] - cold_r["start"], 3),
                 "events": cold_r["events"]},
        "background": {
            **{name: {"seconds": round(seconds[name], 3), "tokens": totals[name], "tok_per_s": rate(totals[name], seconds[name])}
               for name in windows},
            "per_stream": [{"index": i, "decoding_when_sent": b.first is not None and b.first < t_send,
                            "ended_before_read": b.end is not None and b.end < t_send,
                            "ended_during_read": b.end is not None and b.end < t_first,
                            **{name: b.between(t0, t1) for name, (t0, t1) in windows.items()},
                            "error": b.error}
                           for i, b in enumerate(bgs)],
        },
        "note": "tokens a second are content events; the cold prompt is read once (a random first line keeps it "
                "uncached); the background chats keep running after this exits",
    }
    out = json.dumps(result, indent=1)
    if a.output:
        Path(a.output).write_text(out + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
