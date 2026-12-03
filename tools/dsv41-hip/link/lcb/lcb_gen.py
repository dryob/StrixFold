#!/usr/bin/env python3
"""Generate sequential no-thinking LiveCodeBench completions; resume by question ID."""

import argparse
import fcntl
import http.client
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://10.40.0.2:18080/v1/chat/completions"
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def generate(opener, args: argparse.Namespace, prompt: str) -> dict:
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    request = urllib.request.Request(args.url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    start = time.monotonic()
    error = "no attempts made"
    for attempt in range(args.retries + 1):
        try:
            with opener.open(request, timeout=args.timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError("oversized response")
            body = json.loads(raw)
            choice = body["choices"][0]
            content = choice["message"]["content"]
            reason = choice["finish_reason"]
            usage = body.get("usage")
            if (not isinstance(content, str) or not isinstance(reason, str) or not reason
                    or (usage is not None and not isinstance(usage, dict))):
                raise ValueError("invalid completion fields")
            return {"content": content, "finish_reason": reason, "usage": usage,
                    "wall_s": time.monotonic() - start, "error": None}
        except urllib.error.HTTPError as exc:
            exc.close()
            error = f"HTTP {exc.code}"
            if exc.code not in RETRYABLE_HTTP:
                break
        except (OSError, http.client.HTTPException) as exc:
            error = type(exc).__name__
        except (ValueError, KeyError, IndexError, TypeError):
            error = "invalid completion response"
        if attempt < args.retries:
            time.sleep(min(30.0, args.backoff * 2 ** attempt))
    return {"content": None, "finish_reason": None, "usage": None,
            "wall_s": time.monotonic() - start, "error": error}


def load_prompts(path: Path) -> dict[str, str]:
    prompts = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                question_id, prompt = row["question_id"], row["prompt"]
                if not isinstance(question_id, str) or not question_id or question_id in prompts:
                    raise ValueError("prompt IDs must be nonempty unique strings")
                if not isinstance(prompt, str) or not prompt:
                    raise ValueError(f"missing prompt for {question_id}")
                prompts[question_id] = prompt
    if not prompts:
        raise ValueError("no prompts")
    return prompts


def resume_results(journal, prompts: dict[str, str]) -> set[str]:
    completed = set()
    journal.seek(0)
    while True:
        start = journal.tell()
        line = journal.readline()
        if not line:
            break
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            if line.endswith(b"\n"):
                raise
            # Only discard an interrupted final append, never a complete line.
            journal.truncate(start)
            break
        question_id = row["question_id"]
        if question_id not in prompts or question_id in completed:
            raise ValueError(f"unexpected or already completed result ID: {question_id}")
        if row["error"] is None:
            if not isinstance(row["content"], str) or not isinstance(row["finish_reason"], str):
                raise ValueError(f"invalid completed result for {question_id}")
            completed.add(question_id)
        if not line.endswith(b"\n"):
            journal.write(b"\n")
            break
    return completed


def run(args: argparse.Namespace) -> int:
    prompts = load_prompts(args.prompts)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with args.results.open("a+b") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = resume_results(journal, prompts)
        failed = 0
        for question_id, prompt in prompts.items():
            if question_id in completed:
                continue
            row = {"question_id": question_id, **generate(opener, args, prompt)}
            journal.write(json.dumps(row, ensure_ascii=True).encode() + b"\n")
            journal.flush()
            failed += row["error"] is not None
            print(f"{question_id}: {row['error'] or row['finish_reason']}", file=sys.stderr, flush=True)
    print(f"Completed {len(prompts) - failed}/{len(prompts)} ({len(completed)} resumed)")
    return int(failed > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model", default="dsv41")
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--timeout", type=float, default=900.0, help="HTTP socket timeout (seconds)")
    parser.add_argument("--retries", type=int, default=2, help="additional attempts per question")
    parser.add_argument("--backoff", type=float, default=2.0, help="initial retry delay (seconds)")
    args = parser.parse_args()
    if (args.max_tokens < 1 or not 0 <= args.retries <= 10
            or not math.isfinite(args.timeout) or args.timeout <= 0
            or not math.isfinite(args.backoff) or args.backoff < 0):
        parser.error("require positive token/timeout limits, 0..10 retries and nonnegative backoff")
    try:
        status = run(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"lcb_gen: {exc}\n")
    sys.exit(status)


if __name__ == "__main__":
    main()
