import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from typing import cast


class FixtureServer(HTTPServer):
    requests: list[tuple[str, dict]]
    answer: str
    rate: int


BENCH = Path(__file__).with_name("bench_copy_corpus.py")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server = cast(FixtureServer, self.server)
        server.requests.append((self.path, request))
        frames = [
            {"choices": [{"delta": {"content": server.answer}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}],
             "tensorfold": {"tokens_per_second": server.rate}},
            {"choices": [], "usage": {"completion_tokens": 3}},
        ]
        body = b"".join(b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)  # No [DONE] and no literal workload completion marker.


class BenchmarkTest(unittest.TestCase):
    def test_collect_and_compare_three_arms_without_gates(self):
        with FixtureServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as tmp:
            server.requests = []
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                files = []
                for arm, rate, answer in [("off", 100, "actual output"), ("corpus", 95, "actual output"),
                                          ("adaptive", 125, "different output")]:
                    server.rate, server.answer = rate, answer
                    raw = subprocess.check_output([sys.executable, "-B", str(BENCH), "collect", "--suite", "agent",
                                                   "--block", "1", "--arm", arm, "--model", "fake", "--port",
                                                   str(server.server_port)], text=True)
                    rows = json.loads(raw)["rows"]
                    self.assertEqual(len(rows), 7)
                    self.assertIsNotNone(rows[-1]["ttft_s"])
                    self.assertEqual(rows[-1]["decode_tok_s"], rate)
                    path, request = server.requests[-1]
                    self.assertEqual(path, "/v1/chat/completions")
                    self.assertEqual(request["messages"][-2]["content"], answer)
                    file = Path(tmp) / f"{arm}.json"
                    file.write_text(raw)
                    files.append(str(file))
                report = json.loads(subprocess.check_output(
                    [sys.executable, "-B", str(BENCH), "compare", "--baseline", "off", *files]))
                self.assertEqual(report["candidates"]["corpus"]["decode_median_ratio_by_suite"], {"agent": 0.95})
                self.assertTrue(report["candidates"]["corpus"]["rows"][0]["output_equal"])
                self.assertFalse(report["candidates"]["adaptive"]["rows"][0]["output_equal"])
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    unittest.main()
