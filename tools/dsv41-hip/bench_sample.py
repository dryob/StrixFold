"""Sampled decode speed and reply equality of an OpenAI-compatible server.

The served sampler reads only each row's top_k + MARGIN candidates. A sampled decode round can therefore exchange
each rank's vocabulary-half top candidates (a small fixed row) instead of the full fp32 head gather. This bench sends
the same fixed-seed requests (temperature 0.6, top_k 40) with streaming, reports decode tok/s, and -- when a second
server is given -- requires the two servers' replies to be byte-identical (the candidate path against the full-logit
path, e.g. a HEAD_ARGMAX=1 HEAD_ARGMAX_SAMPLED=1 server against one with both off (the default), or a
HEAD_ARGMAX=check HEAD_ARGMAX_SAMPLED=1 server that runs both and fails a round on a mismatch). From
orenaksakal/StrixFold 78bb205.

Standard library only, so it runs on a bare host.

  python3 tools/dsv41-hip/bench_sample.py http://127.0.0.1:8080 dsv41 \
      --tokens 200 --reps 3 --reference-base http://127.0.0.1:8081 --output sample.json
"""

import argparse
import hashlib
import json
import statistics
import sys
import time
import urllib.request

if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11+ is required (this is {sys.version.split()[0]}); "
             "TensorFold's tools use PEP 604 unions. Try: python3.12 tools/dsv41-hip/bench_sample.py ...")

PROMPTS = [
    {"name": "code", "kind": "chat",
     "prompt": "Write a Python function that parses an ISO 8601 duration like P3DT4H5M into seconds, "
               "with a docstring and three tests."},
    {"name": "prose", "kind": "chat",
     "prompt": "Explain to a new homeowner how a heat pump works and when it is cheaper than a gas furnace."},
    {"name": "json", "kind": "completion",
     "prompt": "Return a JSON object with three example books: each has title, author, year and a list of tags. "
               "Only the JSON."},
]


def stream(base: str, model: str, item: dict, tokens: int, temperature: float, top_k: int, seed: int) -> dict:
    body = {"model": model, "max_tokens": tokens, "temperature": temperature, "top_k": top_k,
            "top_p": 0.95, "seed": seed, "stream": True, "stream_options": {"include_usage": True},
            "ignore_eos": True}
    if item["kind"] == "chat":
        url = base + "/v1/chat/completions"
        body["messages"] = [{"role": "user", "content": item["prompt"]}]
        body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        url = base + "/v1/completions"
        body["prompt"] = item["prompt"]
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = None
    usage = None
    text = []
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                piece = choice.get("text") or (choice.get("delta") or {}).get("content") or ""
                if piece:
                    now = time.perf_counter()
                    first = first if first is not None else now
                    last = now
                    text.append(piece)
    n = int(usage["completion_tokens"]) if usage else None
    return {"ttft_s": first - start, "decode_s": last - first, "tokens": n,
            "decode_tps": (n - 1) / (last - first) if n and last > first else None,
            "text": "".join(text)}


def run(base: str, model: str, item: dict, args, seed: int) -> dict:
    return stream(base, model, item, args.tokens, args.temperature, args.top_k, seed)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("model")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--reference-base", help="a full-logit (HEAD_ARGMAX off) or HEAD_ARGMAX=check server to compare "
                                            "the same requests' replies with")
    p.add_argument("--label", default="")
    p.add_argument("--output")
    args = p.parse_args()

    rows = []
    mismatches = 0
    for item in PROMPTS:
        seeds = [918273645 + i for i in range(args.reps)]
        run(args.base, args.model, item, args, seeds[0])  # warm-up, not timed
        cand = [run(args.base, args.model, item, args, seed) for seed in seeds]
        ref = None
        if args.reference_base:
            run(args.reference_base, args.model, item, args, seeds[0])
            ref = [run(args.reference_base, args.model, item, args, seed) for seed in seeds]
            for a, b in zip(cand, ref):
                if a["text"] != b["text"]:
                    mismatches += 1
        tps = [r["decode_tps"] for r in cand if r["decode_tps"]]
        row = {"label": args.label, "prompt": item["name"], "temperature": args.temperature,
               "top_k": args.top_k, "tokens": args.tokens,
               "decode_tps_median": statistics.median(tps),
               "decode_tps_all": [round(x, 2) for x in tps],
               "ttft_s_median": statistics.median(r["ttft_s"] for r in cand),
               "reply_sha": [hashlib.sha256(r["text"].encode()).hexdigest() for r in cand]}
        if ref is not None:
            rtps = [r["decode_tps"] for r in ref if r["decode_tps"]]
            row["reference_decode_tps_median"] = statistics.median(rtps)
            row["reference_decode_tps_all"] = [round(x, 2) for x in rtps]
        print(json.dumps({k: row[k] for k in row if k not in ("reply_sha",)}), flush=True)
        rows.append(row)
    if args.reference_base and mismatches:
        print(f"FAIL: {mismatches} sampled replies differ from the reference", flush=True)
        sys.exit(1)
    if args.reference_base:
        print("replies byte-identical to the reference", flush=True)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
