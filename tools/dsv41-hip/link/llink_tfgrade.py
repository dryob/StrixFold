# l-link: grade split-on against split-off, teacher-forced, from two TF_DS_WINDOW_LOGITS dump directories (same
# prompts in the same order). Per position (every window row but the last, whose next token is not in the prompt):
# KL(off || on), top-1 agreement, NLL of the prompt's next token under each; paired NLL difference with a 95% CI.
# usage: llink_tfgrade.py OFF_DIR ON_DIR
# Loop evaluation: llink_tfgrade.py OFF_DIR ON_DIR --metrics-only [--first 512]
import sys, os, glob, json
import argparse
from dataclasses import dataclass
from pathlib import Path
import struct
import numpy as np
def load(p):
    b = open(p, "rb").read()
    n, vocab = np.frombuffer(b, np.uint32, 2, 0)
    start = int(np.frombuffer(b, np.uint64, 1, 8)[0])
    ids = np.frombuffer(b, np.int32, n + 1, 16)
    lg = np.frombuffer(b, np.float32, n * vocab, 16 + (n + 1) * 4).reshape(n, vocab)
    return int(n), int(vocab), start, ids, lg
def lsm(x):
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def position_metrics(la: np.ndarray, lb: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, ...]:
    idx = np.arange(len(targets)), targets
    kl = (np.exp(la) * (la - lb)).sum(axis=1)
    top1 = la.argmax(axis=1) == lb.argmax(axis=1)
    return -la[idx], -lb[idx], kl, top1


@dataclass(frozen=True)
class Chunk:
    path: Path
    start: int
    rows: int
    vocab: int
    ids: np.ndarray

    @property
    def offset(self) -> int:
        return 16 + (self.rows + 1) * 4

    def logits(self) -> np.memmap:
        return np.memmap(self.path, dtype="<f4", mode="r", offset=self.offset, shape=(self.rows, self.vocab))


def read_prompts(directory: Path) -> list[list[Chunk]]:
    names = sorted((tuple(map(int, p.stem.split("-"))), p) for p in directory.glob("*.bin"))
    if not names:
        raise ValueError(f"{directory}: no dumps")
    prompts: list[list[Chunk]] = []
    end = 0
    previous = None
    for (serial, start, rows), path in names:
        with path.open("rb") as f:
            n, vocab, s = struct.unpack("<IIQ", f.read(16))
            size = os.fstat(f.fileno()).st_size
            if n != rows or s != start or not n or not vocab or size != 16 + 4 * (n + 1 + n * vocab):
                raise ValueError(f"{path}: invalid header or file size")
            ids = np.frombuffer(f.read(4 * (n + 1)), dtype="<i4")
        if previous is not None and serial != previous + 1:
            raise ValueError(f"{path}: nonconsecutive dump serial")
        previous = serial
        if start == 0:
            prompts.append([])
            end = 0
        if not prompts or start != end:
            raise ValueError(f"{path}: missing or overlapping rows at position {end} (got {start})")
        if np.any((ids[:-1] < 0) | (ids[:-1] >= vocab)):
            raise ValueError(f"{path}: invalid text token IDs")
        prompts[-1].append(Chunk(path, start, n, vocab, ids))
        end += n
    return prompts


def score_pair(off: list[Chunk], on: list[Chunk]) -> np.ndarray:
    if len(off) != len(on):
        raise ValueError(f"{off[0].path}, {on[0].path}: chunk counts differ")
    parts = []
    for i, (a, b) in enumerate(zip(off, on)):
        if (a.start, a.rows, a.vocab) != (b.start, b.rows, b.vocab):
            raise ValueError(f"{a.path}, {b.path}: chunk layouts differ")
        if a.vocab != off[0].vocab:
            raise ValueError(f"{a.path}: vocabulary changed within the prompt")
        if not np.array_equal(a.ids, b.ids):
            raise ValueError(f"{a.path}, {b.path}: token IDs differ")
        if i + 1 < len(off):
            # Lanes passes a prefix ending at each chunk, so the stored lookahead is usually -1.
            token = off[i + 1].ids[0]
            if a.ids[-1] not in (-1, token):
                raise ValueError(f"{a.path}: chunk lookahead does not match the next chunk")
            targets = np.append(a.ids[1:-1], token)
        else:
            targets = a.ids[1:-1]  # no known next prompt token on the final row
        rows = len(targets)
        if not rows:
            continue
        logits_a, logits_b = a.logits(), b.logits()
        # Bound working memory independently of prompt and dump sizes.
        for start in range(0, rows, 32):
            span = slice(start, min(start + 32, rows))
            la, lb = lsm(logits_a[span]), lsm(logits_b[span])
            parts.append(np.column_stack(position_metrics(la, lb, targets[span])))
    if not parts:
        raise ValueError(f"{off[0].path}: no next-token positions")
    scores = np.concatenate(parts)
    if not np.isfinite(scores).all():
        raise ValueError(f"{off[0].path}, {on[0].path}: nonfinite scores")
    return scores


def delta_segment(d: np.ndarray) -> dict:
    return {"positions": len(d), "mean": float(d.mean()) if len(d) else None}


def summarize(scores: np.ndarray, early: np.ndarray) -> dict:
    off, on, kl, top1 = scores.T
    d = on - off
    mean = float(d.mean())
    ci = float(1.96 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None
    return {"positions": len(d), "nll_off": float(off.mean()), "nll_on": float(on.mean()),
            "dnll_mean": mean, "dnll_ci95": [mean - ci, mean + ci] if ci is not None else None,
            "kl_mean": float(kl.mean()), "top1": float(top1.mean()),
            "dnll_early": delta_segment(d[early]), "dnll_late": delta_segment(d[~early])}


def loop_metrics() -> None:
    parser = argparse.ArgumentParser(description="Compare complete unsplit teacher-forced prompt dumps")
    parser.add_argument("off", type=Path, help="depth-1 control directory")
    parser.add_argument("on", type=Path, help="adapter trial directory")
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--first", type=int, default=512, help="early positions per prompt (default: 512)")
    args = parser.parse_args()
    if args.first <= 0:
        parser.error("--first must be positive")
    try:
        off, on = read_prompts(args.off), read_prompts(args.on)
        if len(off) != len(on):
            raise ValueError("prompt counts differ")
        scores, early, per = [], [], []
        for i, (a, b) in enumerate(zip(off, on), 1):
            rows = score_pair(a, b)
            mask = np.arange(len(rows)) < args.first
            scores.append(rows)
            early.append(mask)
            per.append({"i": i, "file": a[0].path.name, **summarize(rows, mask)})
        report = summarize(np.concatenate(scores), np.concatenate(early))
        print(json.dumps({**report, "prompts": len(per), "first": args.first, "per_prompt": per}, allow_nan=False))
    except (OSError, ValueError, struct.error) as exc:
        parser.exit(1, f"llink_tfgrade: {exc}\n")


if __name__ == "__main__" and "--metrics-only" in sys.argv[1:]:
    loop_metrics()
    sys.exit(0)

off_files = sorted(glob.glob(os.path.join(sys.argv[1], "*.bin")))
on_files = sorted(glob.glob(os.path.join(sys.argv[2], "*.bin")))
assert len(off_files) == len(on_files) and off_files, (len(off_files), len(on_files))
KL, AG, D, per = [], [], [], []
for fo, fn in zip(off_files, on_files):
    n, v, s, ids, a = load(fo)
    n2, v2, s2, ids2, b = load(fn)
    assert (n, v, s) == (n2, v2, s2) and (ids == ids2).all(), (fo, fn)
    la, lb = lsm(a[:-1]), lsm(b[:-1])
    nll_off, nll_on, kl, ag = position_metrics(la, lb, ids[1:n])
    d = nll_on - nll_off
    same = bool((a == b).all())
    KL.append(kl); AG.append(ag); D.append(d)
    per.append({"file": os.path.basename(fo), "start": s, "positions": n - 1, "bit_identical": same, "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
                "top1": float(ag.mean()), "dnll_mean": float(d.mean()), "nll_off": float(nll_off.mean())})
KL, AG, D = np.concatenate(KL), np.concatenate(AG), np.concatenate(D)
N = len(D)
ci = 1.96 * D.std(ddof=1) / np.sqrt(N)
res = {"prompts": len(per), "positions": N, "kl_mean": float(KL.mean()), "kl_p99": float(np.quantile(KL, 0.99)), "kl_max": float(KL.max()),
       "top1_agreement": float(AG.mean()), "dnll_mean": float(D.mean()), "dnll_ci95_upper": float(D.mean() + ci),
       "pass": bool(N >= 2048 and KL.mean() <= 6e-3 and AG.mean() >= 0.96 and D.mean() + ci <= 0.005)}
for p in per: print(json.dumps(p))
print(json.dumps(res))
