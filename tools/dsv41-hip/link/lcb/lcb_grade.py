#!/usr/bin/env python3
"""Grade one or more complete LiveCodeBench arms in local Docker sandboxes."""

import argparse
import json
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

IMAGE = "python:3.12-slim"
QUESTION_SECONDS = 12
CASE_SECONDS = 3
CLEANUP_SECONDS = 5
CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

# Only this trusted source is passed as argv. The data and candidate arrive on
# stdin, and are never executed/deserialized by the host. Scoring follows
# jasontitus/dsv41-loop-eval's bench_data/lcb_eval.py.
RUNNER = r'''
import base64
import ctypes
import io
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import zlib

MAX_OUTPUT = 8 * 1024 * 1024
MAX_PICKLED_TESTS = 64 * 1024 * 1024
IMPORTS = """from typing import *
import math, sys, os, re, json, bisect, heapq, collections, itertools, functools
from collections import defaultdict, deque, Counter, OrderedDict
from functools import lru_cache, cache, cmp_to_key
from itertools import accumulate, combinations, permutations, product, groupby
sys.setrecursionlimit(200000)
"""
FLOAT_TOKEN = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")


class TextOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("private test pickle must contain text only")


def decode_lcb_tests(item):
    public = json.loads(item["public_test_cases"])
    private = item["private_test_cases"]
    try:
        private = json.loads(private)
    except json.JSONDecodeError:
        stream = zlib.decompressobj()
        raw = stream.decompress(base64.b64decode(private, validate=True), MAX_PICKLED_TESTS + 1)
        if not stream.eof or stream.unused_data or len(raw) > MAX_PICKLED_TESTS:
            raise ValueError("invalid or oversized private test stream")
        buffer = io.BytesIO(raw)
        text = TextOnlyUnpickler(buffer).load()
        if not isinstance(text, str) or buffer.read(1):
            raise ValueError("private tests must be a pickled JSON string")
        private = json.loads(text)
    if not isinstance(public, list) or not isinstance(private, list) or not (public or private):
        raise ValueError("empty or invalid test inventory")
    tests = public + private
    kind = tests[0].get("testtype", "stdin")
    for case in tests:
        if (kind not in ("stdin", "functional") or case.get("testtype", "stdin") != kind
                or not isinstance(case["input"], str) or not isinstance(case["output"], str)):
            raise ValueError("invalid test case")
    return kind, tests


def normalized(text):
    return [line.strip() for line in text.strip().splitlines() if line.strip()]


def stdout_matches(got, expected):
    got, expected = normalized(got), normalized(expected)
    if len(got) != len(expected):
        return False
    for gl, el in zip(got, expected):
        if gl == el:
            continue
        gtoks, etoks = gl.split(), el.split()
        if len(gtoks) != len(etoks):
            return False
        for gt, et in zip(gtoks, etoks):
            if gt == et:
                continue
            if not FLOAT_TOKEN.fullmatch(et):
                return False
            try:
                gv, ev = float(gt), float(et)
            except ValueError:
                return False
            if not (math.isfinite(gv) and math.isfinite(ev)
                    and math.isclose(gv, ev, rel_tol=1e-6, abs_tol=1e-6)):
                return False
    return True


def func_matches(got, expected):
    if isinstance(expected, float) and type(got) in (int, float):
        return math.isfinite(got) and math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(expected, list) and isinstance(got, list) and len(got) == len(expected):
        return all(func_matches(g, e) for g, e in zip(got, expected))
    if isinstance(expected, bool):
        return type(got) is bool and got == expected
    return got == expected


# Candidate runs in a separate process: stdout is for its value only, and it
# gets the arguments but not the oracle. Use one Solution instance per question.
FUNCTIONAL = r"""
import json
import os
import sys

source = sys.stdin
sink = os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8')
with open(os.devnull, 'w') as devnull:
    os.dup2(devnull.fileno(), sys.stdout.fileno())
sys.stdin = open(os.devnull)
init = json.loads(source.readline())
namespace = {'__name__': '__main__'}
exec(compile(init['code'], '<candidate>', 'exec'), namespace)
fn = getattr(namespace['Solution'](), init['function'])
for line in source:
    result = fn(*json.loads(line))
    sink.write(json.dumps(result, allow_nan=False) + '\n')
    sink.flush()
"""


def grade_stdin(code, tests):
    for case in tests:
        print("case", flush=True)
        # A size-limited tmpfs file (RLIMIT_FSIZE) prevents stdout flooding.
        with tempfile.TemporaryFile() as output:
            proc = subprocess.run([sys.executable, "-IB", "-c", code],
                                  input=case["input"].encode(), stdout=output,
                                  stderr=subprocess.DEVNULL)
            if proc.returncode:
                return "error"
            output.seek(0)
            got = output.read(MAX_OUTPUT).decode("utf-8", errors="replace")
        if not stdout_matches(got, case["output"]):
            return "wrong"
        print("ok", flush=True)
    return "passed"


def grade_functional(code, tests, function):
    print("case", flush=True)
    with subprocess.Popen([sys.executable, "-IB", "-c", FUNCTIONAL], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        def send(value):
            proc.stdin.write(json.dumps(value).encode() + b"\n")
            proc.stdin.flush()

        try:
            send({"code": code, "function": function})
            for index, (args, expected) in enumerate(tests):
                if index:
                    print("case", flush=True)
                send(args)
                line = proc.stdout.readline(MAX_OUTPUT + 1)
                if not line.endswith(b"\n") or len(line) > MAX_OUTPUT:
                    return "error"
                if not func_matches(json.loads(line), expected):
                    return "wrong"
                # Include final child exit in the last case's wall budget.
                if index == len(tests) - 1:
                    proc.stdin.close()
                    if proc.wait():
                        return "error"
                print("ok", flush=True)
            return "passed"
        except (OSError, ValueError, OverflowError):
            return "error"
        finally:
            if proc.poll() is None:
                proc.kill()


def main():
    # Keep the supervisor's FDs/memory private from same-UID candidate children.
    if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
        return "runner_error"
    try:
        payload = json.load(sys.stdin)
        item = payload["item"]
        kind, tests = decode_lcb_tests(item)
        if kind == "functional":
            metadata = item["metadata"]
            metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
            function = metadata["func_name"]
            if not isinstance(function, str) or not function.isidentifier():
                raise ValueError("missing functional method")
            tests = [([json.loads(line) for line in case["input"].splitlines() if line.strip()],
                      json.loads(case["output"])) for case in tests]
    except (ValueError, KeyError, AttributeError, TypeError, EOFError, zlib.error, pickle.UnpicklingError):
        return "bad_item"
    code = IMPORTS + payload["code"]
    if kind == "functional":
        return grade_functional(code, tests, function)
    return grade_stdin(code, tests)


print(main(), flush=True)
'''


def extract_code(text: str) -> str | None:
    if "</think>" in text:
        text = text.rpartition("</think>")[2]
    elif "<think>" in text:
        return None
    blocks = CODE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    stripped = text.strip()
    return stripped if any(marker in stripped for marker in ("def ", "class Solution", "import ", "input(")) else None


def watch(proc: subprocess.Popen, end: float) -> str:
    """Enforce per-case and whole-item wall clocks from outside the container."""
    case_end = None
    verdict = None
    pending = b""
    assert proc.stdout is not None
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        while True:
            deadline = min(end, case_end) if case_end is not None else end
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining) or time.monotonic() >= deadline:
                raise TimeoutError
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            pending += chunk
            while b"\n" in pending:
                event, pending = pending.split(b"\n", 1)
                if verdict is not None:
                    raise RuntimeError("extra sandbox verdict data")
                if event == b"case" and case_end is None:
                    case_end = time.monotonic() + CASE_SECONDS
                elif event == b"ok" and case_end is not None:
                    case_end = None
                elif event in {b"passed", b"wrong", b"error", b"bad_item", b"runner_error"}:
                    if event == b"passed" and case_end is not None:
                        raise RuntimeError("sandbox passed with a running case")
                    verdict = event.decode("ascii")
                    case_end = None
                else:
                    raise RuntimeError("invalid sandbox protocol")
            if len(pending) > 32:
                raise RuntimeError("oversized sandbox protocol data")
    status = proc.wait(timeout=max(0, end - time.monotonic()))
    if status == -signal.SIGKILL or time.monotonic() >= end:
        # The watchdog can race with the host's own deadline check.
        raise TimeoutError
    if status == 137:
        return "error"  # Container killed (e.g. cgroup OOM), not a wrong answer.
    if status or pending or not verdict or verdict == "runner_error":
        raise RuntimeError(f"sandbox runner failed (Docker exit {status})")
    if verdict == "bad_item":
        raise RuntimeError("invalid LiveCodeBench test data")
    return verdict


def cleanup(name: str, force: bool) -> None:
    def docker(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=CLEANUP_SECONDS)

    if force:
        docker("kill", name)
    for attempt in range(5):
        listing = docker("ps", "-a", "--filter", f"name=^/{name}$", "--format", "{{.Names}}")
        if listing.returncode:
            raise RuntimeError(f"cannot verify Docker cleanup for {name}")
        if not listing.stdout.strip():
            # On abnormal exit the interrupted CLI's create request may still
            # be settling in the daemon. Recheck the exact name before return.
            if not force or attempt == 4:
                return
        else:
            # --rm and kill can race with automatic removal.
            docker("rm", "-f", name)
        time.sleep(0.1)
    raise RuntimeError(f"sandbox still present: {name}")


def sandbox(item: dict, code: str) -> str:
    name = "strix-lcb-grade-" + uuid.uuid4().hex
    command = ["timeout", "--foreground", "--signal=KILL", f"{QUESTION_SECONDS}s",
               "docker", "run", "--rm", "-i", "--name", name, "--pull", "never",
               "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,size=64m,noexec,nosuid,nodev",
               "--memory", "512m", "--memory-swap", "512m", "--cpus", "1", "--pids-limit", "64",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--ipc", "none",
               "--user", "65534:65534", "--workdir", "/tmp", "--log-driver", "none",
               "--ulimit", "core=0:0", "--ulimit", "fsize=8388608:8388608",
               IMAGE, "python", "-IBu", "-c", RUNNER]
    proc = None
    force = True
    with tempfile.TemporaryFile() as payload:
        payload.write(json.dumps({"item": item, "code": code}).encode())
        payload.seek(0)
        try:
            end = time.monotonic() + QUESTION_SECONDS
            proc = subprocess.Popen(command, stdin=payload, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, start_new_session=True)
            verdict = watch(proc, end)
            force = False
            return verdict
        except (TimeoutError, subprocess.TimeoutExpired):
            print(f"{name}: wall deadline exceeded", file=sys.stderr, flush=True)
            return "timeout"
        finally:
            if proc is not None:
                # Stop submitting Docker requests before checking for leftovers.
                try:
                    if proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    proc.wait(timeout=CLEANUP_SECONDS)
                finally:
                    if proc.stdout is not None:
                        proc.stdout.close()
                    cleanup(name, force)


def json_rows(path: Path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def completed_results(path: Path, wanted: set[str]) -> dict[str, dict]:
    result = {}
    for row in json_rows(path):
        question_id = row["question_id"]
        if question_id not in wanted or question_id in result:
            raise ValueError(f"{path}: unexpected or already completed result ID: {question_id}")
        if row["error"] is None:
            if not isinstance(row["content"], str) or not isinstance(row["finish_reason"], str):
                raise ValueError(f"{path}: invalid completion for {question_id}")
            result[question_id] = row
    missing = wanted - result.keys()
    if missing:
        raise ValueError(f"{path}: resume generation first; no successful result for {', '.join(sorted(missing))}")
    return result


def grade_arm(items: dict[str, dict], results: dict[str, dict], target: Path) -> None:
    graded = []
    for question_id, item in items.items():
        result = results[question_id]
        code = extract_code(result["content"])
        try:
            verdict = sandbox(item, code) if code else "no_code"
        except RuntimeError as exc:
            raise RuntimeError(f"{target}: {question_id}: {exc}") from None
        graded.append({"question_id": question_id, "passed": verdict == "passed",
                       "failure": None if verdict == "passed" else verdict,
                       "finish_reason": result["finish_reason"], "usage": result.get("usage")})
        print(f"{target}: {question_id}: {verdict}", file=sys.stderr, flush=True)
    with target.open("x", encoding="utf-8") as out:
        for row in graded:
            out.write(json.dumps(row) + "\n")


def stop_on_term(_signum, _frame):
    raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", type=Path)
    parser.add_argument("--arm", nargs=2, action="append", type=Path, required=True,
                        metavar=("RESULTS", "GRADED"), help="repeat for each arm; outputs must not exist")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop_on_term)
    try:
        items = {}
        for row in json_rows(args.items):
            question_id = str(row["question_id"])
            if not question_id or question_id in items:
                raise ValueError(f"empty or duplicate item ID: {question_id}")
            items[question_id] = row
        if not items:
            raise ValueError("no items")
        targets = [target.resolve() for _, target in args.arm]
        if len(set(targets)) != len(targets) or any(target.exists() for target in targets):
            raise ValueError("graded output paths must be distinct and absent")
        arms = [(completed_results(source, set(items)), target) for source, target in args.arm]
        for results, target in arms:
            grade_arm(items, results, target)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"lcb_grade: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "lcb_grade: interrupted\n")


if __name__ == "__main__":
    main()
