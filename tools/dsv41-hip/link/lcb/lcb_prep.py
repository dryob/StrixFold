#!/usr/bin/env python3
"""Select LiveCodeBench records without decoding their private tests."""

import argparse
import json
from pathlib import Path


def build_lcb_prompt(item: dict) -> str:
    # Prompt wording from jasontitus/dsv41-loop-eval, bench_data/lcb_eval.py.
    starter = (item.get("starter_code") or "").strip()
    if starter:
        return ("Solve the following programming problem in Python 3. "
                "Implement the required method inside `class Solution` and return only a single ```python code block.\n\n"
                f"### Problem\n{item['question_content']}\n\n" f"### Starter Code\n```python\n{starter}\n```")
    return ("Solve the following competitive programming problem in Python 3, reading from standard input "
            "and writing to standard output. Return only a single ```python code block.\n\n"
            f"### Problem\n{item['question_content']}")


def prepare(dataset: Path, ids_file: Path, out_dir: Path) -> int:
    ids = ids_file.read_text(encoding="utf-8").split()
    wanted = set(ids)
    if not ids or len(wanted) != len(ids):
        raise ValueError("ID list must be nonempty and unique")
    items = {}
    with dataset.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            item = json.loads(line)
            question_id = str(item["question_id"])
            if question_id in wanted:
                if question_id in items:
                    raise ValueError(f"duplicate dataset ID: {question_id}")
                items[question_id] = item
    missing = wanted - items.keys()
    if missing:
        raise ValueError(f"dataset is missing IDs: {', '.join(sorted(missing))}")
    prompts = [{"question_id": q, "prompt": build_lcb_prompt(items[q])} for q in ids]
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out_dir / "prompts.jsonl").open("x", encoding="utf-8") as prompt_file:
        with (out_dir / "items.jsonl").open("x", encoding="utf-8") as item_file:
            for prompt in prompts:
                item_file.write(json.dumps(items[prompt["question_id"]], ensure_ascii=False) + "\n")
                prompt_file.write(json.dumps(prompt, ensure_ascii=False) + "\n")
    return len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("ids", type=Path, help="Whitespace-separated question IDs")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = prepare(args.dataset, args.ids, args.out_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"lcb_prep: {exc}\n")
    print(f"Prepared {count} questions in {args.out_dir}")


if __name__ == "__main__":
    main()
