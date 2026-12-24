import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import collect_quality as collect
import quality


def sse(*events, done=True):
    lines = [b"data: " + json.dumps(event).encode() + b"\n" for event in events]
    if done:
        lines.append(b"data: [DONE]\n")
    return lines


def dump(path, offset, ids, rows):
    path.write_bytes(struct.pack("<IIQ", len(rows), len(rows[0]), offset)
                     + struct.pack(f"<{len(ids)}i", *ids)
                     + b"".join(struct.pack(f"<{len(row)}f", *row) for row in rows))


class QualityTest(unittest.TestCase):
    def test_native_sse_metadata_and_incomplete_reply(self):
        chunks = sse(
            {"id": "demo", "choices": [{"delta": {"reasoning_content": "hidden"}}]},
            {"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}],
             "tensorfold": {"token_ids": [7, 8]}},
            {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2,
                                      "prompt_tokens_details": {"cached_tokens": 0}}},
        )
        with patch("collect_quality.http.client.HTTPConnection") as connect:
            response = connect.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.__iter__.side_effect = lambda: iter(chunks)
            answer, obs = collect.stream(8080, {}, 1, endpoint="/v1/chat/completions")
            self.assertEqual((answer["text"], obs["token_ids"], obs["cached_tokens"], obs["finish"]),
                             ("answer", [7, 8], 0, "stop"))
            self.assertNotIn("finish", self._without_terminal(chunks, response))
            connect.assert_called_with("127.0.0.1", 8080, timeout=1)

    @staticmethod
    def _without_terminal(chunks, response):
        response.__iter__.side_effect = lambda: iter(chunks[:-1])
        return collect.stream(8080, {}, 1, endpoint="/v1/chat/completions")[1]

    def test_binary_row_seam_and_missing_pair(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dump(root / "1.bin", 8, [4, 1], [[0, 3, 1]])
            dump(root / "2.bin", 9, [1, -1], [[2, 0, 1]])
            points = collect.snapshot(root, set(), 8, [1, 2])
            self.assertEqual([p["position"] for p in points], [8, 9])
            self.assertAlmostEqual(points[0]["margin"], 2)
            self.assertEqual([p["index"] for p in quality.contrast(points, points[1:])], [1])
            self.assertEqual(quality.divergence([1, 2], [1])["index"], 1)
            self.assertEqual(collect.snapshot(root, {root / "1.bin"}, 8, [1, 2]), points[1:])
            self.assertEqual(collect.snapshot(root, set(), 8, [0, 2]), points[1:])

    def test_arm_b_reuses_baseline_tokens_and_score_cli(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "A").mkdir()
            (root / "B").mkdir()
            logits = root / "logits"
            logits.mkdir()
            req = root / "requests.jsonl"
            req.write_text(json.dumps({"case": "test", "body": {"model": "test", "seed": 0}}) + "\n")
            key = root / "key.json"
            key.write_text(json.dumps({"test": {"kind": "needle", "answer": "answer"},
                                       "absent": {"kind": "needle", "answer": "not seen"}}))
            forced = []

            def fake_stream(_port, body, _timeout, *, endpoint):
                i = len(list(logits.glob("*.bin")))
                if endpoint.endswith("/chat/completions"):
                    dump(logits / f"{i}.bin", 8, [3, -1], [[1, 5, 2, 0]])
                    return {"text": "answer"}, {"finish": "stop", "token_ids": [1, 2] if i == 0 else [1, 3],
                                                 "prompt_tokens": 9, "cached_tokens": 0}
                forced.append(body["prompt"])
                dump(logits / f"{i}.bin", 8, [3, 1, -1], [[1, 5, 2, 0], [0, 1, 5, 2]])
                return {"text": ""}, {"finish": "length", "cached_tokens": 9}

            with patch("collect_quality.prompt_ids", return_value=[3] * 9):
                for arm in ("A", "B"):
                    args = type("Args", (), dict(port=8080, timeout=1, requests=req,
                                                 output=root / arm / "collection.jsonl"))
                    collect.collect(args, fake_stream, dict(dir=logits, arm=arm, anchors={"test": [1, 2]}))
            self.assertEqual(forced, [[3] * 9 + [1]] * 2)
            text = subprocess.check_output([sys.executable, "-B", str(Path(quality.__file__)),
                                            "--baseline", str(root / "A"), "--candidate", str(root / "B"),
                                            "--key", str(key)], text=True)
            report = json.loads(text)
            self.assertEqual((report["paired"], report["requested"], report["correct"]), (1, 2, {"A": 1, "B": 1}))
            self.assertEqual(report["teacher_forced"]["positions"], 2)
            self.assertEqual(report["items"][0]["first_divergence"]["index"], 1)
            self.assertNotIn("output_text", text)


if __name__ == "__main__":
    unittest.main()
