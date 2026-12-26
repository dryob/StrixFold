"""Collect one arm from an already-running loopback server and local native logit dumps."""

import argparse
import array
import heapq
import http.client
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench_stream  # noqa: E402

N = 16
K = 5
WINDOW_HEADER = struct.Struct("<IIQ")  # Model.dumpWindow writes n, vocab, start


def snapshot(folder: Path, previous: set, start: int, wanted: list) -> list:
    # Window row p predicts token p+1. Windows may straddle a ZIP boundary.
    points = {}
    for path in sorted(set(folder.glob("*.bin")) - previous):
        with path.open("rb") as f:
            rows, vocab, offset = WINDOW_HEADER.unpack(f.read(WINDOW_HEADER.size))
            logits_start = WINDOW_HEADER.size + 4 * (rows + 1)
            if not rows or vocab < 2 or os.fstat(f.fileno()).st_size != logits_start + 4 * rows * vocab:
                raise ValueError("invalid Model.dumpWindow dimensions or file size")
            ids = struct.unpack(f"<{rows + 1}i", f.read((rows + 1) * 4))
            for pos in range(
                max(start, offset), min(start + len(wanted), offset + rows)
            ):
                j = pos - offset
                target = wanted[pos - start]
                # The last target is predicted after the prompt. Only the earlier ones were appended.
                expected_next = target if pos - start < len(wanted) - 1 else -1
                if ids[j + 1] != expected_next or not 0 <= target < vocab:
                    continue
                f.seek(logits_start + 4 * j * vocab)
                z = array.array("f")
                z.fromfile(f, vocab)
                if sys.byteorder != "little":
                    z.byteswap()
                if not all(map(math.isfinite, z)):
                    continue
                top = heapq.nlargest(K, range(vocab), key=z.__getitem__)
                peak = z[top[0]]
                normalizer = math.log(math.fsum(math.exp(v - peak) for v in z)) + peak
                if not math.isfinite(normalizer):
                    continue
                points[pos] = dict(
                    index=pos - start,
                    position=pos,
                    token=target,
                    next_id=ids[j + 1],
                    top_ids=top,
                    top_logits=[z[k] for k in top],
                    margin=peak - z[top[1]],
                    target_logit=z[target],
                    target_logprob=z[target] - normalizer,
                )
    return [points[k] for k in sorted(points)]


def request_headers():
    return {"Content-Type": "application/json", **bench_stream.key_headers()}


def stream(port, body, timeout, *, endpoint):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    start = time.monotonic()
    pieces, notes = [], []
    obs = {}
    try:
        conn.request("POST", endpoint, json.dumps(body), request_headers())
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"completion HTTP {response.status}")
            done = False
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                row = json.loads(data)
                if row.get("error"):
                    notes.append("server returned an SSE error")
                    break
                if row.get("id"):
                    obs["response_id"] = row["id"]
                usage = row.get("usage") or {}
                if usage:
                    obs.update(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                               cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
                runtime = row.get("tensorfold") or {}
                if "token_ids" in runtime:
                    obs["token_ids"] = runtime["token_ids"]
                for choice in row.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or choice.get("text") or ""
                    if text or delta.get("reasoning_content"):
                        obs.setdefault("ttft_s", time.monotonic() - start)
                    pieces.append(text)
                    if choice.get("finish_reason"):
                        obs["finish"] = choice["finish_reason"]
            if not done:
                obs.pop("finish", None)
                notes.append("missing terminal SSE marker")
    finally:
        conn.close()
    return {"text": "".join(pieces)}, obs | {"notes": notes}


def prompt_ids(port, body, timeout):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/tokenize", json.dumps(body), request_headers())
        with conn.getresponse() as r:
            if r.status != 200:
                raise ValueError(f"tokenize HTTP {r.status}")
            return json.load(r)["tokens"]
    finally:
        conn.close()


def collect(args, stream, settings):
    folder = Path(settings["dir"])

    def sample(name, body, endpoint):
        previous = set(folder.glob("*.bin"))
        begin = time.time_ns()
        answer, obs = stream(args.port, body, args.timeout, endpoint=endpoint)
        return previous, dict(
            request_id=name,
            response_id=obs.get("response_id"),
            request_begin_ns=begin,
            request_end_ns=time.time_ns(),
            output_text=answer["text"],
            token_ids=obs.get("token_ids"),
            prompt_tokens=obs.get("prompt_tokens"),
            cached_tokens=obs.get("cached_tokens"),
            completion_tokens=obs.get("completion_tokens"),
            finish=obs.get("finish"),
            notes=obs.get("notes"),
            ttft_s=obs.get("ttft_s"),
        )

    with args.requests.open() as source, args.output.open("x") as out:
        for line in source:
            raw = json.loads(line)
            name = raw["case"]
            body = raw["body"]
            row = dict(request_id=name)
            try:
                prev, row = sample(name, body, "/v1/chat/completions")
                ids = row["token_ids"] or []
                anchor = (
                    ids[:N]
                    if settings["arm"] == "A"
                    else settings["anchors"].get(name, [])
                )
                if anchor and row["prompt_tokens"]:
                    end = row["prompt_tokens"] - 1
                    row["cold"] = snapshot(folder, prev, end, anchor[:1])
                    if len(anchor) > 1:
                        prompt = prompt_ids(args.port, body, args.timeout)
                        forced = dict(
                            model=body["model"],
                            prompt=prompt + anchor[:-1],
                            temperature=0,
                            max_tokens=1,
                            stream=True,
                            stream_options={"include_usage": True},
                            seed=body["seed"],
                        )
                        before, probe = sample(name + ":tf", forced, "/v1/completions")
                        row["probe"] = probe
                        row["forced"] = snapshot(
                            folder, before, len(prompt) - 1, anchor
                        )
            except (
                ValueError,
                OSError,
                KeyError,
                TypeError,
                IndexError,
                OverflowError,
                EOFError,
                struct.error,
                http.client.HTTPException,
            ) as exc:
                row["observation_error"] = type(exc).__name__ + ": " + str(exc)[:150]
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["collect"])
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--timeout", type=float, default=600)
    cli.add_argument("--requests", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--logits", type=Path, required=True)
    cli.add_argument("--arm", choices=("A", "B"), required=True)
    cli.add_argument("--baseline", type=Path, help="baseline collection.jsonl (arm B only)")
    args = cli.parse_args()
    if (args.arm == "B") != bool(args.baseline):
        cli.error("arm B requires --baseline; arm A must not use it")
    if not args.logits.is_dir():
        cli.error("--logits must name the rank-0 logit directory")
    anchors = {}
    if args.baseline:
        with args.baseline.open() as f:
            for line in f:
                row = json.loads(line)
                tokens = row.get("token_ids")
                if row.get("finish") and tokens:
                    anchors[row["request_id"]] = tokens[:N]
    os.umask(0o077)
    collect(args, stream, dict(dir=args.logits, arm=args.arm, anchors=anchors))
