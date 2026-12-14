"""Frozen synthetic workloads; one suite per fresh-boot campaign."""
from random import Random

from copy_corpus_fixtures import records

SUITES = ("code", "agent", "chat", "prose")
TURNS = 6
CODE_ROWS = 336
HUNK_ROWS = 72
TOOL_ROWS = 64


def message(role, content):
    return {"role": role, "content": content}


def repeated_fixture(block, model, suite):
    site = ("Alder observatory", "Cinder estuary", "Saffron tram depot")[block - 1]
    topic = f"{site} {suite} trial"
    slug = f"{suite}_{block}"
    base = {"model": model, "temperature": 0, "seed": 717, "draft": True, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": False}}

    def case(turn, messages, cap, band, **checks):
        role = "history" if checks.get("history") else "cold" if turn else "warmup"
        return {"name": f"{suite}-{turn}" if turn else "startup-warmup", "role": role,
                "turn": turn, "prompt_range": band, **checks,
                "request": dict(base, messages=messages, max_tokens=cap)}

    warmup = case(0, [message("user", f"In a few words, name a cooking smell and describe it. Trial tag: {topic}.")],
                  64, [8, 256])
    result = [warmup]
    if suite == "code":
        # Columns are supplied as compact data, never as a long ready-made Python span in the prompt.
        rng = Random(f"code-{block}")
        names = ("spindle", "gantry", "axle", "reed", "mirror", "roller", "hinge", "nozzle", "pulley", "sensor", "shaft")
        rows = [(f"{rng.choice(names)}_{i:03d}", str(rng.randrange(101, 999)), str(rng.randrange(11, 99)))
                for i in range(1, CODE_ROWS + 1)]

        def line(row):
            name, serial, setting = row
            return f'    ("{name}", {serial}, {setting}),'

        def table(data):
            return "\n".join("|".join(row) for row in data)

        for turn in range(1, TURNS + 1):
            edit = turn + 5
            if turn > 1:
                key, serial, setting = rows[edit]
                changed = str(int(setting) + 100)
                patches = f"\nChange only the setting for {key} from {setting} to {changed}."
            else:
                patches = ""
            span = rows if turn == 1 else rows[:HUNK_ROWS]
            var = f"{slug}_catalog" if turn == 1 else f"{slug}_catalog_head"
            prompt = (f"{topic}, revision {turn}: export {'the entire catalog file' if turn == 1 else 'only the catalog head hunk'} "
                      f"as valid Python. Output one assignment starting `{var} = [` and ending `]` on its own line. "
                      "Convert each data row in order into four spaces then a tuple (double-quoted component name, integer serial, "
                      "integer setting), with one space after each inner comma and a trailing comma. "
                      "Do not skip, compress, annotate, or reorder rows. No explanation."
                      f"{patches}\nComponent|serial|setting\n{table(span)}")
            if turn > 1:
                rows[edit] = (key, serial, changed)
            expected = f"{var} = [\n" + "\n".join(map(line, rows[:len(span)])) + "\n]"
            # Replay one validated line from the actual previous response, never the previous file/hunk.
            result.append(case(turn, [message("user", prompt)], 8192 if turn == 1 else 2304,
                               [256, 8192] if turn == 1 else [128, 4096], expected_code=expected,
                               replay_line=(0 if turn == 2 else turn + 4) if turn > 1 else None))
    elif suite in ("agent", "chat"):
        facts = (f"{site} closed the west desk when the copper bell failed its noon test.\n"
                 "The paper register names the person who counted the spare parts.\n"
                 "A second inspection starts at the north gate after the morning delivery.")
        system = message("system", f"{topic}. Use the following fictional maintenance background. "
                         "Treat quotes as literal, including wording and punctuation.\n" +
                         records(topic, ("ledger", "copper bell", "spare parts", "latch", "signage"), 176))
        if suite == "agent":
            call = f"{slug}_snapshot"
            starter = [system, message("user", f"Retrieve the archived dispatch data for {topic}."),
                       {**message("assistant", ""), "tool_calls": [{"id": call, "type": "function",
                          "function": {"name": "read_snapshot", "arguments": '{"archive":"dispatch"}'}}]},
                       {**message("tool", facts + "\n" + records(topic, ("bell", "drawer", "gate"), TOOL_ROWS)),
                        "tool_call_id": call}]
        else:
            starter = [system, message("user", f"Minutes for {topic}:\n{facts}\n" +
                                       records(topic, ("counter", "stamp", "keys"), TOOL_ROWS)),
                       message("assistant", f"I have the minutes for {topic}; no changes recorded.")]
        tasks = ("access for visitors", "coverage after lunch", "the spare-parts audit", "handover ownership",
                 "signage checks", "the next verification")
        for turn, task in enumerate(tasks, 1):
            marker = f"END-{slug}-{turn}"
            source = ("the tool result" if suite == "agent" else "the minutes") if turn == 1 else "your immediately previous answer"
            user = message("user", f"{topic}, turn {turn}: quote the three dispatch sentences from {source}, verbatim. "
                                   f"Then add two sentences about {task}. End with {marker} on a line by itself.")
            sample = f"{facts}\n\nFor {task}, the shift lead can use a paper checklist. Verify any discrepancy before publishing.\n{marker}"
            result.append(case(turn, [*starter, user] if turn == 1 else [user], 384, [4096, 14000],
                               history=turn > 1, required_quotes=facts.splitlines(), tail=marker, sample=sample))
    else:
        prompts = ("Explain why a violin's bridge can warp, and what a learner might notice.",
                   "Write an invitation to a night walk that looks for moths near a pond.",
                   "Sketch a quiet character scene about missing a bus in a snowstorm.",
                   "Describe how a cheesemaker might recognize that curds are ready to drain.",
                   "Explain the tradeoff between a deeper bookcase and a wider hallway.",
                   "Write a short museum label for a broken typewriter recovered from a flooded cellar.")
        for turn, prompt in enumerate(prompts, 1):
            marker = f"END-{slug}-{turn}"
            result.append(case(turn, [message("user", f"{prompt} Write 75–120 words; no recurring header or boilerplate. "
                                                        f"Finish with {marker} on its own line. Trial tag: {topic}.")],
                               320, [8, 512], tail=marker, min_words=60))
    return result


def code_body(text):
    text = text.strip("\n")
    if text.startswith(("```python\n", "```\n")) and text.endswith("\n```"):
        return text.split("\n", 1)[1][:-4]
    return text


def dynamic(case):
    return case.get("history", False) or case.get("replay_line") is not None


def materialize(case, prior, previous_case, *, sample=False):
    """Build the wire request from the arm's own output, or a tokenizer-only preflight exemplar."""
    if not dynamic(case):
        return case, None
    req = case["request"]
    if case.get("history"):
        answer = message("assistant", previous_case["sample"] if sample else prior["text"])
        if not sample and prior.get("reasoning"):
            answer["reasoning_content"] = prior["reasoning"]
        messages = [*previous_case["request"]["messages"], answer, *req["messages"]]
        fed = answer
    else:
        source = previous_case["expected_code"] if sample else code_body(prior["text"])
        line = source.splitlines()[1 + case["replay_line"]]
        last = req["messages"][-1]["content"]
        messages = [message("user", f"Prior revision checkpoint (already applied; do not add an extra row):\n{line}\n\n{last}")]
        fed = line
    return {**case, "request": {**req, "messages": messages}}, fed
