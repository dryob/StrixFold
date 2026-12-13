"""Score two existing quality captures without contacting a server."""

import argparse
import json
from pathlib import Path
import re
from statistics import fmean
import unicodedata

from collect_quality import K, N



def records(path):
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def grade(row, rule):
    if (
        not row
        or row.get("finish") is None
        or "server returned an SSE error" in (row.get("notes") or [])
    ):
        return dict(correct=None, reason="no completed reply")
    text = unicodedata.normalize("NFKC", row.get("output_text") or "").strip()
    if rule["kind"] == "needle":
        return dict(correct=text == rule["answer"])
    hits = [re.search(pattern, text, re.S) for pattern in rule["required"]]
    missing = [pat for pat, hit in zip(rule["required"], hits) if not hit]
    banned = [pat for pat in rule["forbidden"] if re.search(pat, text)]
    if (
        rule.get("ordered")
        and hits[-2]
        and hits[-1]
        and hits[-2].start() > hits[-1].start()
    ):
        missing.append("pickup before check-in")
    return dict(
        correct=not missing and not banned, missing=len(missing), contradictions=len(banned)
    )


def divergence(a, b):
    if a is None or b is None:
        return dict(status="unavailable", index=None)
    i = next(
        (j for j, (left, right) in enumerate(zip(a, b)) if left != right),
        min(len(a), len(b)),
    )
    if i == len(a) == len(b):
        return dict(status="identical", index=None)
    return dict(
        status="different",
        index=i,
        A=a[i] if i < len(a) else None,
        B=b[i] if i < len(b) else None,
    )


def contrast(left, right):
    points = []
    indexed = {(b["position"], b["index"], b["token"], b["next_id"]): b for b in right}
    for a in left:
        b = indexed.get((a["position"], a["index"], a["token"], a["next_id"]))
        if b is None:
            continue
        x, y = a["top_ids"], b["top_ids"]
        points.append(
            dict(
                index=a["index"],
                position=a["position"],
                target=a["token"],
                margin_A=a["margin"],
                margin_B=b["margin"],
                margin_delta=b["margin"] - a["margin"],
                logprob_A=a["target_logprob"],
                logprob_B=b["target_logprob"],
                logprob_delta=b["target_logprob"] - a["target_logprob"],
                logit_delta=b["target_logit"] - a["target_logit"],
                top1_agree=x[0] == y[0],
                top_k_overlap=len(set(x) & set(y)) / min(len(x), len(y)),
                top_A=x,
                top_B=y,
            )
        )
    return points


def aggregate(points):
    return dict(
        positions=len(points),
        **{
            name: fmean(p[name] for p in points) if points else None
            for name in (
                "margin_A",
                "margin_B",
                "margin_delta",
                "logprob_A",
                "logprob_B",
                "logprob_delta",
                "top1_agree",
                "top_k_overlap",
            )
        },
    )


def read_arm(path):
    rows = {r["request_id"]: r for r in records(path / "collection.jsonl")}
    for ev in records(path / "p14-rank.jsonl"):
        row = rows.get(ev.get("request_id"))
        if row is None or ev.get("rank") != 0:
            continue
        msg = ev.get("message", "")
        if m := re.search(r"tail committed slot=\d+ rows=(\d+)", msg):
            row["tail_rows"] = int(m[1])
        if "rewind TP2" in msg or "using TP2" in msg:
            row.setdefault("fallback", []).append(msg)
    return rows


def score(baseline, candidate, keys):
    A, B = (read_arm(p) for p in (baseline, candidate))
    items = []
    totals = {"A": 0, "B": 0}
    paired = 0
    for key, rule in keys.items():
        a, b = A.get(key, {}), B.get(key, {})
        ga, gb = grade(a, rule), grade(b, rule)
        if ga["correct"] is not None and gb["correct"] is not None:
            paired += 1
            totals["A"] += int(ga["correct"])
            totals["B"] += int(gb["correct"])
        cold = contrast(a.get("cold", []), b.get("cold", []))
        forced = contrast(a.get("forced", []), b.get("forced", []))
        if not forced and len(a.get("token_ids") or []) == 1:
            forced = cold

        def public(row, grade):
            return dict(
                **{k: row.get(k) for k in ("prompt_tokens", "cached_tokens", "tail_rows", "ttft_s", "finish")},
                probe_cached_tokens=(row.get("probe") or {}).get("cached_tokens"),
                fallback_seen=bool(row["fallback"]) if "fallback" in row else None,
                grade=grade,
                generated_ids=len(row["token_ids"])
                if row.get("token_ids") is not None
                else None,
            )

        items.append(
            dict(
                case=key,
                kind=rule["kind"],
                rendered=rule.get("rendered"),
                A=public(a, ga),
                B=public(b, gb),
                first_divergence=divergence(a.get("token_ids"), b.get("token_ids")),
                cold_first=cold,
                teacher_forced=forced,
                metrics=aggregate(forced),
            )
        )
    return dict(
        N=N,
        K=K,
        items=items,
        paired=paired,
        requested=len(keys),
        correct=totals,
        delta_correct=totals["B"] - totals["A"],
        cold_first=aggregate([x for i in items for x in i["cold_first"]]),
        teacher_forced=aggregate([x for i in items for x in i["teacher_forced"]]),
        note="B minus A, paired correct count; teacher-forced target is the A token, not ground truth. No deploy action.",
    )



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "key"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.baseline, args.candidate, json.loads(args.key.read_bytes())),
                     indent=2, allow_nan=False))
