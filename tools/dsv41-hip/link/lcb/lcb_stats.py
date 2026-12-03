#!/usr/bin/env python3
"""Report paired LiveCodeBench scores. JSON to stdout; a summary to stderr."""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

CAVEAT = "n 很小、此檢定力低，未顯著不等於沒有差異。"


def wilson_95(passed: int, total: int) -> list[float]:
    p = passed / total
    z = NormalDist().inv_cdf(0.975)
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def mcnemar_exact(control_only: int, loop_only: int) -> float:
    discordant = control_only + loop_only
    if not discordant:
        return 1.0
    # Under the null, the orientation of each discordant pair is a fair coin.
    tail = sum(math.comb(discordant, i) for i in range(min(control_only, loop_only) + 1))
    return min(1.0, (2 * tail) / (1 << discordant))


def read_arm(path: Path) -> dict[str, dict]:
    arm = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            question_id = row["question_id"]
            if not isinstance(question_id, str) or not question_id or question_id in arm:
                raise ValueError(f"{path}:{number}: invalid or duplicate question_id")
            if type(row["passed"]) is not bool or row.get("error") is not None:
                raise ValueError(f"{path}:{number}: missing final verdict")
            reason = row["finish_reason"]
            if not isinstance(reason, str) or not reason:
                raise ValueError(f"{path}:{number}: invalid finish_reason")
            usage = row.get("usage")
            if usage is not None and not isinstance(usage, dict):
                raise ValueError(f"{path}:{number}: invalid usage")
            tokens = usage.get("completion_tokens") if usage is not None else None
            if tokens is not None and (type(tokens) is not int or tokens < 0):
                raise ValueError(f"{path}:{number}: invalid completion_tokens")
            arm[question_id] = row
    if not arm:
        raise ValueError(f"{path}: no graded results")
    return arm


def arm_summary(arm: dict[str, dict]) -> dict:
    passed = sum(row["passed"] for row in arm.values())
    tokens = [usage["completion_tokens"] for row in arm.values()
              if (usage := row.get("usage")) and usage.get("completion_tokens") is not None]
    return {"passed": passed, "total": len(arm), "wilson_95": wilson_95(passed, len(arm)),
            "cap_hits": sum(row["finish_reason"] == "length" for row in arm.values()),
            "mean_completion_tokens": sum(tokens) / len(tokens) if tokens else None,
            "completion_tokens_n": len(tokens)}


def paired_report(control: dict[str, dict], loop: dict[str, dict]) -> dict:
    if control.keys() != loop.keys():
        raise ValueError(f"arms must contain identical IDs; only in control: {sorted(control.keys() - loop.keys())}; "
                         f"only in loop: {sorted(loop.keys() - control.keys())}")
    both_pass = both_fail = 0
    only_control = []
    only_loop = []
    for question_id in control:
        c, l = control[question_id]["passed"], loop[question_id]["passed"]
        if c and l:
            both_pass += 1
        elif not c and not l:
            both_fail += 1
        elif c:
            only_control.append(question_id)
        else:
            only_loop.append(question_id)
    return {"control": arm_summary(control), "loop": arm_summary(loop),
            "paired": {"both_pass": both_pass, "both_fail": both_fail,
                       "control_only": len(only_control), "loop_only": len(only_loop)},
            "control_only_ids": only_control, "loop_only_ids": only_loop,
            "mcnemar_exact_two_sided_p": mcnemar_exact(len(only_control), len(only_loop)),
            "caveat": CAVEAT}


def print_summary(report: dict) -> None:
    for name in ("control", "loop"):
        arm = report[name]
        low, high = arm["wilson_95"]
        mean = arm["mean_completion_tokens"]
        mean_text = "N/A" if mean is None else f"{mean:.1f}"
        print(f"{name}: {arm['passed']}/{arm['total']} 通過（Wilson 95% {low:.1%}–{high:.1%}）；"
              f"cap hit {arm['cap_hits']}；平均 completion tokens {mean_text}"
              f"（有用量的題數 {arm['completion_tokens_n']}/{arm['total']}）", file=sys.stderr)
    pair = report["paired"]
    print(f"配對：雙過 {pair['both_pass']}、雙失 {pair['both_fail']}、"
          f"僅 control 過 {pair['control_only']}、僅 loop 過 {pair['loop_only']}。", file=sys.stderr)
    for name in ("control", "loop"):
        print(f"僅 {name} 過：{', '.join(report[f'{name}_only_ids']) or '無'}", file=sys.stderr)
    print(f"McNemar 精確雙尾 p = {report['mcnemar_exact_two_sided_p']:.6g}。 {report['caveat']}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("loop", type=Path)
    args = parser.parse_args()
    try:
        report = paired_report(read_arm(args.control), read_arm(args.loop))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"lcb_stats: {exc}\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print_summary(report)


if __name__ == "__main__":
    main()
