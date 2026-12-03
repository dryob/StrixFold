#!/usr/bin/env python3
"""Collect DSV41 teacher-forced prompt logits from a quiet, uncached rank-0 server."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

DEFAULT_URL = "http://10.40.0.2:18080/v1/chat/completions"
VOCAB = 129_280                   # DSV41 head (config.zig)
CHUNK_ROWS = 2048                 # model.zig
DEFAULT_ROW_LIMIT = 3100          # six prompts at this limit fit below 10 decimal GB
BUDGET_BYTES = 10_000_000_000
DEFAULT_SLICES = (
    ("prose.txt", 0, 10_000),
    ("prose.txt", 10_000, 10_000),
    ("prose.txt", 20_000, 10_000),
    ("code.txt", 0, 9000),
    ("code.txt", 9000, 9000),
    ("zh.txt", 0, 8000),
)


def post(url: str, body: dict, timeout: float) -> dict:
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError(f"expected JSON object from {url}")
    return result


def count_rows(url: str, body: dict, timeout: float) -> int:
    result = post(url, body, timeout)
    rows = result.get("count")
    if type(rows) is not int or rows < 2:
        raise ValueError("/v1/tokenize returned an invalid prompt length")
    return rows


def chunk_size(rows: int) -> int:
    return rows * VOCAB * 4 + 16 + 4 * (rows + 1)  # logits, header, and token ids


def check_space(dump_dir: Path, required: int) -> None:
    free = shutil.disk_usage(dump_dir).free
    if free < required:
        raise ValueError(f"{dump_dir}: {free:,} bytes free, need {required:,}")


def check_chunks(dump_dir: Path, seen: set[Path], rows: int) -> None:
    new = set(dump_dir.glob("*.bin")) - seen
    chunks = []
    for path in new:
        _, start, length = map(int, path.stem.split("-"))
        if not 1 <= length <= CHUNK_ROWS or path.stat().st_size != chunk_size(length):
            raise ValueError(f"{path}: invalid or incomplete dump")
        chunks.append((start, length))
    covered = 0
    for start, length in sorted(chunks):
        if start != covered:
            raise ValueError(f"expected dump at row {covered}, got row {start}")
        covered += length
    if covered != rows:
        raise ValueError(f"expected {rows} dump rows, found {covered}; check WINDOW_LOGITS and prompt caching")
    seen.update(new)


def run(args: argparse.Namespace) -> None:
    chat_url: str = args.url
    url = urlsplit(chat_url)
    if url.scheme not in ("http", "https") or not url.hostname or not url.path.endswith("/chat/completions"):
        raise ValueError("--url must be an HTTP(S) chat/completions endpoint")
    tokenize_url = urlunsplit((url.scheme, url.netloc, url.path.removesuffix("/chat/completions") + "/tokenize",
                              url.query, ""))
    if not args.dump_dir.is_absolute() or not args.dump_dir.is_dir():
        raise ValueError("--dump-dir must be the existing absolute WINDOW_LOGITS path on rank 0")
    if next(args.dump_dir.iterdir(), None) is not None:
        raise ValueError("--dump-dir must be empty before the first request")

    # Refuse an unusable volume up front, then check the exact reservation after CPU tokenization.
    check_space(args.dump_dir, chunk_size(2))
    specs = args.slice or DEFAULT_SLICES
    prepared = []
    total = 0
    sources = {}
    for filename, offset, length in specs:
        offset, length = int(offset), int(length)
        if offset < 0 or length <= 0:
            raise ValueError("slice START must be >= 0 and CHARS must be > 0")
        if filename not in sources:
            sources[filename] = (args.text_dir / filename).read_text(encoding="utf-8")
        text = sources[filename][offset:offset + length]
        if len(text) != length:
            raise ValueError(f"{filename}: need {length} characters at offset {offset}, got {len(text)}")
        text = text.replace("<｜deepseek_image｜>", "<image>")
        message = {"role": "user", "content": text}
        body = {"model": args.model, "messages": [message]}
        rows = count_rows(tokenize_url, body, args.timeout)
        # Dense code or Chinese can exceed the budget at the nominal character count. Shorten only defaults.
        while args.slice is None and rows > DEFAULT_ROW_LIMIT:
            shorter = len(text) * DEFAULT_ROW_LIMIT // rows
            if shorter < 1:
                raise ValueError(f"{filename}: cannot fit the slice within {DEFAULT_ROW_LIMIT} prompt tokens")
            text = text[:shorter]
            message["content"] = text
            rows = count_rows(tokenize_url, body, args.timeout)
        full, remainder = divmod(rows, CHUNK_ROWS)
        size = full * chunk_size(CHUNK_ROWS) + (chunk_size(remainder) if remainder else 0)
        total += size
        prepared.append((filename, offset, text, body, rows, size))
    if total > BUDGET_BYTES:
        raise ValueError(f"dumps would require {total:,} bytes, above the {BUDGET_BYTES:,}-byte budget; shorten slices")
    check_space(args.dump_dir, total)
    print(f"Preflight: {len(prepared)} prompts, {total:,} dump bytes (logits: rows × {VOCAB:,} × 4 bytes)",
          file=sys.stderr, flush=True)

    seen: set[Path] = set()
    for i, (filename, offset, text, body, rows, size) in enumerate(prepared, 1):
        check_space(args.dump_dir, total)
        start = time.monotonic()
        result = post(chat_url, dict(body, temperature=0, max_tokens=1), args.timeout)
        usage = result.get("usage")
        tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        if type(tokens) is not int or tokens != rows:
            raise ValueError(f"prompt {i}: chat returned prompt_tokens={tokens}, tokenizer counted {rows}")
        check_chunks(args.dump_dir, seen, rows)
        total -= size
        print(json.dumps({"i": i, "file": filename, "start": offset, "chars": len(text),
                          "sha256": hashlib.sha256(text.encode()).hexdigest(), "prompt_tokens": tokens,
                          "dump_bytes": size, "wall_s": round(time.monotonic() - start, 3)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL, help=f"chat endpoint (default: {DEFAULT_URL})")
    parser.add_argument("--model", default="dsv41")
    parser.add_argument("--text-dir", type=Path, required=True, help="directory of UTF-8 source files")
    parser.add_argument("--dump-dir", type=Path, required=True, help="empty WINDOW_LOGITS directory on rank 0")
    parser.add_argument("--slice", nargs=3, action="append", metavar=("FILE", "START", "CHARS"),
                        help="repeat to replace the six defaults; START is a zero-based character offset")
    parser.add_argument("--timeout", type=float, default=1800, help="HTTP timeout in seconds (default: 1800)")
    args = parser.parse_args()
    if not 0 < args.timeout < float("inf"):
        parser.error("--timeout must be positive and finite")
    try:
        run(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"loop_tf: {exc}\n")


if __name__ == "__main__":
    main()
