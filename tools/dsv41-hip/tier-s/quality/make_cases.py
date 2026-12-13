"""Freeze synthetic P14 quality items locally. Nothing in the answer key is sent to a server."""

import argparse
import json
import random
from pathlib import Path

from jinja2 import Environment
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
# Each LINE reply must preserve a correction and avoid the superseded detail.
LINE = [
    (
        "港邊市集",
        "訂正：週六的港邊市集改在 15:40 到東門集合，請帶黃色名牌。原訂的 14:20 和西門都取消。",
        "幫我寫一句能直接貼到 LINE 的集合提醒，包含星期、時間（HH:MM）、地點、名牌顏色。只寫最後安排，不要寫舊資訊。",
        ["週六|星期六|禮拜六", "15:40", "東門", "黃色名牌|黃名牌|黃色的名牌"],
        ["14:20", "西門"],
    ),
    (
        "星見会",
        "星見会の最終連絡です。金曜日の集合は北口ではなく南口、18:15ではなく18:45。持ち物は青い封筒です。",
        "LINEで送る短い日本語の案内を書いて。曜日、時刻（HH:MM）、集合場所、持ち物を入れ、以前の案は省いて。",
        ["金曜|金よう", "18:45", "南口", "青い封筒|青の封筒|青色の封筒|青封筒"],
        ["北口", "18:15"],
    ),
    (
        "紙燈工作坊",
        "紙燈工作坊最後確認：週日 09:35 先在竹廳領材料，再到松廳報到。先前的 10:50 和梅廳都作廢。",
        "整理成群組短訊，包含星期、時間（HH:MM），依序說明要在哪裡領材料、在哪裡報到。只寫最終安排。",
        [
            "週日|星期日|星期天|禮拜日|禮拜天",
            "09:35",
            "竹廳.{0,12}領.{0,5}材料",
            "松廳.{0,12}報到",
        ],
        ["10:50", "梅廳"],
    ),
]


def build(tier, kind, history, places, details, checks):
    target = (20000, 75000, 160000)[tier]
    key = f"{kind}-{target // 1000}k"
    rng = random.Random("p14-frozen-v1/" + key)
    prefix = (
        f"Archive {key}. This is a fictional shift log. Use only the supplied notes. "
    )
    if kind == "line":
        topic, update, ask, required, forbidden = LINE[tier]
        prefix += "Reply in the language of the final request. Draft the text only. Do not send anything."
        pairs = (48, 120, 239)[tier]
        turns = history[1 : 2 * pairs + 1]

        def messages(rows):
            items = [dict(role="system", content=prefix)]
            for j, turn in enumerate(turns):
                lo, hi = j * len(rows) // len(turns), (j + 1) * len(rows) // len(turns)
                items.append(
                    dict(
                        role=turn["role"],
                        content="\n".join([turn["content"], *rows[lo:hi]]),
                    )
                )
            items += [
                dict(role="user", content=update),
                dict(role="user", content=topic + "：" + ask),
            ]
            return items

        rule = dict(
            kind=kind, required=required, forbidden=forbidden, ordered=tier == 2
        )
    else:
        prefix += "Ignore unrelated projects. Use the final approved record instead of a draft."
        if kind == "needle":
            code = ("MICA-574218", "EMBER-310856", "LOTUS-862451")[tier]
            ticket = ("HF-370", "SJ-291", "BN-582")[tier]
            inserts = [
                (0.02, f"{ticket} tentative code OAK-000892, not approved."),
                (
                    (0.13, 0.51, 0.83)[tier],
                    f"{ticket} APPROVED collection code: {code}.",
                ),
                (0.96, f"{ticket}A APPROVED collection code: PINE-003892."),
            ]
            ask = f"只回答工單 {ticket} 最後核准的領件代碼，保留連字號，不要附加文字。"
            rule = dict(kind=kind, answer=code)
        else:
            project, lead, room, time, count = [
                ("銀杏", "小葵", "桂廳", "16:25", 27),
                ("琥珀", "阿誠", "楓廳", "13:50", 41),
                ("山茶", "小嵐", "雲廳", "11:05", 36),
            ][tier]
            inserts = [
                (0.04, f"{project}草案：老江，柳廳，10:10，12 人。"),
                (0.14, f"{project}人事定案：由{lead}負責。"),
                (0.43, f"{project}場地方核准：改為{room}，柳廳已退訂。"),
                (0.68, f"{project}時間定案：{time} 開始。"),
                (0.89, f"{project}最後簽到表：共 {count} 人，取代預估值。"),
                (0.95, f"{project}二組另案：阿丹，虹廳，08:30，15 人。"),
            ]
            ask = f"請用一句繁體中文摘要「{project}」最終安排：負責人、場地、時間（HH:MM）、人數（阿拉伯數字加人或位）。只寫定案，不含草案或二組。"
            rule = dict(
                kind=kind,
                required=[lead, room, time, rf"(?<!\d){count}\s*[人位]"],
                forbidden=[
                    "老江",
                    "柳廳",
                    "10:10",
                    r"(?<!\d)12\s*[人位]",
                    "阿丹",
                    "虹廳",
                    "08:30",
                    r"(?<!\d)15\s*[人位]",
                ],
            )

        def messages(rows):
            notes = rows.copy()
            for pos, text in reversed(inserts):
                notes.insert(int(pos * len(rows)), text)
            return [
                dict(role="system", content=prefix),
                dict(role="user", content="\n".join(notes) + "\n" + ask),
            ]

    def filler(i):
        tag = rng.choice(("AX", "CY", "DT", "LM", "PX", "VE", "ZH")) + f"-{i:05d}"
        if kind == "needle":
            return f"{tag} {rng.choice(('APPROVED', 'tentative'))} collection code: {rng.choice(('FIR', 'BEECH', 'IRIS', 'ROSE'))}-{rng.randrange(100000, 1000000)}. Pickup: {rng.choice(places)}."
        if kind == "summary":
            return f"{tag} {rng.choice(('晨霧', '波光', '冬青', '流星', '木棉'))}組：{rng.choice(('小艾', '小楓', '小星', '小千'))}，{rng.choice(('蘭廳', '月廳', '沙廳'))}，{rng.randrange(9, 20):02d}:{rng.randrange(60):02d}，{rng.randrange(8, 74)} 人。"
        return (
            f"{tag} {rng.choice(places)}: {rng.choice(details)}; {rng.choice(checks)}."
        )

    return key, target, messages, filler, rule


def history():
    yield dict(role="system", content="This conversation is fictional.")
    for i in range(240):
        yield dict(role="user", content=f"Check the inventory entry for fictional shift {i}.")
        yield dict(role="assistant", content=f"Entry {i} archived; no action taken.")


def freeze(tokenizer_path: Path, out: Path) -> None:
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    template = Environment().from_string(
        (HERE.parents[1] / "assets/chat_template.jinja").read_text()
    )
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    keys = {}
    with (out / "requests.jsonl").open("w") as f:
        for tier in range(3):
            for kind in ("line", "needle", "summary"):
                key, target, messages, filler, rule = build(
                    tier, kind, list(history()), ("North Annex", "East Hall"),
                    ("paper ledger", "blue box"), ("received", "pending")
                )
                thinking = kind == "line"

                def count(msg):
                    text = template.render(
                        messages=msg,
                        enable_thinking=thinking,
                        reasoning_effort=62,
                        add_generation_prompt=True,
                    )
                    return len(tokenizer.encode(text, add_special_tokens=False).ids)

                rows = [filler(i) for i in range(300)]
                base = count(messages([]))
                unit = (count(messages(rows)) - base) / len(rows)
                if unit <= 0:
                    raise ValueError("tokenizer/template did not register the synthetic filler")
                num = max(0, round((target - base) / unit))
                for _ in range(3):
                    rows.extend(filler(i) for i in range(len(rows), num))
                    msg = messages(rows[:num])
                    actual = count(msg)
                    num = max(0, num + round((target - actual) / unit))
                body = dict(
                    messages=msg,
                    model="dsv41",
                    stream=True,
                    stream_options=dict(include_usage=True),
                    chat_template_kwargs=dict(enable_thinking=thinking),
                    temperature=0,
                    seed=271828,
                    return_token_ids=True,
                    n=1,
                    max_tokens=2048 if thinking else 192,
                )
                if thinking:
                    body.update(reasoning_effort="medium", shared_messages=0)
                f.write(
                    json.dumps(
                        dict(case=key, body=body),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                keys[key] = dict(
                    rule, target=target, rendered=actual, messages=len(msg)
                )
                print(key, actual, len(msg), flush=True)
    (out / "key.json").write_text(json.dumps(keys, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("tokenizer", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    args = cli.parse_args()
    freeze(args.tokenizer, args.out)
