#!/usr/bin/env python3
"""The clients in this folder, qual/ and struct/ send the key of the file API_KEY_FILE names, and none without it.
qual_lib.sh passes node0 the file's path, never the key, and changes no command when no key is set. No server, no GPU,
no second box: a local HTTP server records the headers, and `ssh node0` is a stub that runs its command here.
Run: python3 test_client_keys.py (Python 3.11 or later, for bench_sample.py)."""
import contextlib
import http.server
import importlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(HERE / "qual"), str(HERE / "struct")]
KEY = "made-up-test-key"


class Refuse(http.server.BaseHTTPRequestHandler):
    """Records each request's Authorization header and answers 503, which ends a client's request early."""
    seen = []

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Refuse.seen.append(self.headers["Authorization"])
        self.send_response(503)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    do_GET = do_POST

    def log_message(self, *args):
        pass


class ClientKeys(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refuse)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.home = Path(cls.tmp.name)
        (cls.home / "keys").write_text(f"# mine\nlaptop: {KEY}\n")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def sent(self, call, key_file):
        """The Authorization headers of the requests `call` makes with API_KEY_FILE set to key_file."""
        Refuse.seen = []
        old = os.environ.pop("API_KEY_FILE", None)
        if key_file:
            os.environ["API_KEY_FILE"] = str(key_file)
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(Exception, SystemExit):
                call()
        finally:
            os.environ.pop("API_KEY_FILE", None)
            if old is not None:
                os.environ["API_KEY_FILE"] = old
        return Refuse.seen

    def clients(self):
        def module(name):
            m = importlib.import_module(name)
            if hasattr(m, "A"):
                m.A = types.SimpleNamespace(url=self.url, model="m")
            return m

        def command(name, *args):
            def call():
                old, sys.argv = sys.argv, [name, self.url, *args]
                try:
                    module(name).main()
                finally:
                    sys.argv = old
            return call

        prompts = self.home / "prompts.json"
        prompts.write_text('{"categories": [{"name": "a", "prompt": "b", "max_tokens": 1}], "prefill_filler": {"words": ["w"]}}')
        say = [{"role": "user", "content": "x"}]
        item = {"name": "x", "kind": "chat", "prompt": "x"}
        return {
            "bench_stream": lambda: module("bench_stream").run(self.url, "m", "x", 1, 10),
            "ctx_sweep": lambda: module("ctx_sweep").run(self.url, "m", "x", True),
            "bench_sample": lambda: module("bench_sample").stream(self.url, "m", item, 1, 0.6, 40, 1),
            "benchmark": lambda: module("benchmark").post("/v1/tokenize", {}),
            "a_served": lambda: module("a_served").post(self.url, "/v1/completions", {}),
            "calibrate": lambda: module("calibrate").client(types.SimpleNamespace(url=self.url, model="m", reps=1)),
            "fault_client": command("fault_client", str(self.home / "fault.jsonl")),
            "soak": command("soak", str(self.home), "--prompts", str(prompts), "--seconds", "1"),
            "serve_qual request": lambda: module("serve_qual").request("GET", "/v1/models"),
            "serve_qual stream": lambda: module("serve_qual").stream(say),
            "struct_serve request": lambda: module("struct_serve").request("POST", "/v1/chat/completions", {}),
            "struct_serve stream": lambda: module("struct_serve").stream(say),
        }

    def test_every_client_sends_the_key_when_it_is_set(self):
        for name, call in self.clients().items():
            with self.subTest(name):
                got = self.sent(call, self.home / "keys")
                self.assertTrue(got, "no request was made")
                self.assertEqual(set(got), {f"Bearer {KEY}"})

    def test_no_client_sends_one_without_it(self):
        for name, call in self.clients().items():
            with self.subTest(name):
                got = self.sent(call, None)
                self.assertTrue(got, "no request was made")
                self.assertEqual(set(got), {None})

    def test_no_client_here_is_forgotten(self):
        for f in [*HERE.glob("*.py"), *HERE.glob("qual/*.py"), *HERE.glob("struct/*.py")]:
            text = f.read_text(encoding="utf-8")
            if not f.name.startswith("test_") and "/v1/" in text and ("http.client" in text or "urllib.request" in text):
                self.assertTrue("key_headers" in text or "Authorization" in text,
                                f"{f.name} asks the server and can send no key: add bench_stream.py's key_headers()")

    def lib(self, key_line, script):
        """qual_lib.sh's ql_init on a configuration ending in key_line, then `script`; ssh and scp run on this machine."""
        node0 = self.home / "node0"
        stubs = self.home / "stubs"
        for d in (node0, stubs):
            d.mkdir(exist_ok=True)
        (node0 / "k").write_text(KEY + "\n")
        (stubs / "ssh").write_text('#!/bin/bash\n[ "$1" = -n ] && shift\nshift\necho "$*" >>"$SSH_LOG"\nHOME=$NODE0 exec bash -c "$*"\n')
        (stubs / "scp").write_text('#!/bin/bash\n[ "$1" = -q ] && shift\nto=$NODE0/${@: -1}; to=${to/node0:/}\ncp "${@:1:$#-1}" "$to"\n')
        for f in stubs.iterdir():
            f.chmod(0o755)
        log = self.home / "ssh.log"
        log.write_text("")
        text = ("DEPLOY_DIR='$HOME/deploy' RUN_ROOT='$HOME/runs' SERVE_PORT=1 CONTEXT=1 DRAFTS=1 GRAPHS=1 SERVE_NAME=m\n" + key_line + "\n")
        for home in (self.home, node0):
            (home / "my.conf").write_text(text)
        env = {**os.environ, "HOME": str(self.home), "NODE0": str(node0), "SSH_LOG": str(log), "PATH": f"{stubs}:{os.environ['PATH']}",
               "PY": sys.executable}
        env.pop("API_KEY_FILE", None)
        out = subprocess.run(["bash", "-c", f'set -uo pipefail; QCONF=\'$HOME/my.conf\'; QRUN=t; source "$1"; ql_init; {script}', "x",
                              str(HERE / "qual" / "qual_lib.sh")], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout, log.read_text()

    def test_qual_lib_changes_no_command_without_a_key(self):
        out, _ = self.lib("API_KEY_FILE=", 'echo "[$QKEY][$QCURL]"')
        self.assertEqual(out, "[][curl]\n")
        out, _ = self.lib("", 'echo "[$QKEY][$QCURL]"')  # a configuration older than the key
        self.assertEqual(out, "[][curl]\n")

    def test_qual_lib_gives_node0_the_path_and_no_command_line_the_key(self):
        call = 'ssh -n node0 "${QKEY}python3 ~/tfp/qual/bin/fault_client.py $URL \\$HOME/f.jsonl"; ssh -n node0 "$QCURL -s $URL/metrics" >/dev/null'
        Refuse.seen = []
        _, log = self.lib("API_KEY_FILE='$HOME/k'", f"URL={self.url}; {call}")
        self.assertEqual(Refuse.seen, [f"Bearer {KEY}"] * 2)
        self.assertIn(f"API_KEY_FILE={self.home}/node0/k ", log)
        self.assertNotIn(KEY, log)


if __name__ == "__main__":
    unittest.main(warnings="ignore")  # the clients leave files open for their exit to close
