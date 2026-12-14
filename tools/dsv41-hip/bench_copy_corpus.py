"""Run a synthetic copy workload on a started rank, or compare it with a baseline."""
import argparse
import hashlib
import http.client
import json
import os
import statistics
import sys
import time

from copy_corpus_fixtures import fixture
from copy_corpus_repeated import SUITES, materialize, repeated_fixture


def stream(port, request, timeout):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("TF_BENCH_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    text, reasoning, runtime, usage, notes = [], [], {}, {}, []
    ttft, finish = None, None
    start = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(request), headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except ValueError:
                    notes.append("unreadable SSE event")
                    continue
                if "error" in event:
                    notes.append("server returned an SSE error")
                    continue
                runtime.update(event.get("tensorfold") or {})
                usage.update(event.get("usage") or {})
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece, thought = delta.get("content"), delta.get("reasoning_content")
                    if (piece or thought) and ttft is None:
                        ttft = time.monotonic() - start
                    if piece:
                        text.append(piece)
                    if thought:
                        reasoning.append(thought)
                    finish = choice.get("finish_reason") or finish
    except (OSError, http.client.HTTPException, ValueError) as exc:
        notes.append(str(exc))
    finally:
        conn.close()
    decode = runtime.get("tokens_per_second")
    if ttft is None or decode is None:
        notes.append("TTFT or native decode rate unavailable")
    answer = {"text": "".join(text), "reasoning": "".join(reasoning)}
    output = None if ttft is None else hashlib.sha256(
        json.dumps(answer, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    return answer, {"ttft_s": ttft, "decode_tok_s": decode, "output_sha256": output,
                    "completion_tokens": usage.get("completion_tokens"), "finish": finish, "notes": notes}


def collect(args):
    cases = repeated_fixture(args.block, args.model, args.suite) if args.suite else fixture(args.block, args.model)
    rows = []
    prior = previous = None
    for case in cases:
        request_case, note = case, None
        if args.suite:
            try:
                request_case, _ = materialize(case, prior, previous)
            except IndexError:
                note = "previous output lacked the checkpoint line; sent without it"
        prior, row = stream(args.port, request_case["request"], args.timeout)
        previous = request_case
        if note:
            row["notes"].append(note)
        rows.append({"case": case["name"], "turn": case.get("turn"), "role": case["role"], **row})
    return {"suite": args.suite, "block": args.block, "arm": args.arm, "rows": rows}


def compare(files, baseline):
    arms = {}
    for file in files:
        with open(file, encoding="utf-8") as f:
            result = json.load(f)
        arms.setdefault(result["arm"], {}).update({
            (result["suite"], result["block"], row["case"]): row for row in result["rows"]
            if row["role"] != "warmup"
        })
    reference = arms.pop(baseline, {})
    results = {}
    for name, arm in arms.items():
        rows, effects = [], {}
        for key in dict.fromkeys([*reference, *arm]):
            suite, block, case = key
            base, candidate = reference.get(key, {}), arm.get(key, {})
            hashes = (base.get("output_sha256"), candidate.get("output_sha256"))
            a, b = base.get("decode_tok_s"), candidate.get("decode_tok_s")
            ratio = b / a if a and b is not None else None
            rows.append({"suite": suite, "block": block, "case": case, "baseline": base,
                         "candidate": candidate, "output_equal": hashes[0] == hashes[1] if all(hashes) else None,
                         "decode_ratio": ratio})
            if ratio is not None and (candidate.get("turn") is None or candidate["turn"] >= 2):
                effects.setdefault(suite or "original", {}).setdefault(block, []).append(ratio)
        results[name] = {"rows": rows, "decode_median_ratio_by_suite": {
            suite: statistics.median(statistics.median(turns) for turns in blocks.values())
            for suite, blocks in effects.items()
        }}
    return {"baseline": baseline, "candidates": results}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    run = commands.add_parser("collect", help="send one arm to the running rank 0")
    run.add_argument("--suite", choices=SUITES)
    run.add_argument("--block", type=int, choices=(1, 2, 3), required=True)
    run.add_argument("--arm", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--port", type=int, required=True)
    run.add_argument("--timeout", type=float, default=480, help="HTTP socket timeout in seconds")
    summary = commands.add_parser("compare", help="compare each candidate's output with the baseline")
    summary.add_argument("--baseline", required=True)
    summary.add_argument("files", nargs="+")
    args = cli.parse_args()
    result = collect(args) if args.command == "collect" else compare(args.files, args.baseline)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
