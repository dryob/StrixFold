#!/bin/bash
# test_serve_api_key.sh: serve_lib.sh's API_KEY_FILE key (empty: the command line and environment as without it; set:
# rank 0 gets --api-key-file PATH and nothing else changes; a file others could read is refused), and that the key is
# sent by the probe and the bench but is in no command line, environment, resolved.json, reply file or message.
# Host only: serve.conf with its paths pointed at a scratch deploy, and a stand-in HTTP server that wants the key.
# Run: tools/dsv41-hip/test_serve_api_key.sh (exit 0 when every case passes).
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
server=
trap '[ -z "$server" ] || kill "$server"; rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit" "$tmp/deploy/native-hip/bin" "$tmp/kit" "$tmp/cache" "$tmp/runs"
echo '{"commit": "70cfb8c"}' >"$tmp/deploy/DEPLOY.json"
echo '{}' >"$tmp/kit/manifest.json"
: >"$tmp/deploy/native-hip/bin/tensorfold-native"
: >"$tmp/cache/rank0of2-test.bin"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done
key=sf-test-$(od -An -N12 -tx1 /dev/urandom | tr -d ' \n')
keys=$tmp/keys
printf '# a comment\n\nlaptop: %s\nsecond-key\n' "$key" >"$keys"
chmod 600 "$keys"
pass=0 fail=0
ok() { pass=$((pass + 1)); echo "PASS $1"; }
bad() { fail=$((fail + 1)); echo "FAIL $1"; [ $# = 1 ] || sed 's/^/    /' <<<"$2" | tail -n 20; }

conf() {
  { cat "$here/serve.conf"
    printf "DEPLOY_DIR='%s'\nKIT_SUBDIR=../kit\nRANK_CACHE='%s'\nRUN_ROOT='%s'\n" "$tmp/deploy" "$tmp/cache" "$tmp/runs"
    printf '%s\n' "$@"; } >"$tmp/serve.conf"
}

# resolve RANK KEY=VALUE...: the key check, then SERVE_ENV and SERVE_CMD one word a line and resolved.json, or the die.
# TF_DS_CONF, the hash of the conf's text, is left out: the cases compare confs that differ in their text alone.
resolve() {
  local rank=$1; shift
  conf "$@"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_key_check
    serve_env
    serve_cmd
    printf 'ENV %s\n' "${SERVE_ENV[@]}" | grep -v '^ENV TF_DS_CONF='
    printf 'CMD %s\n' "${SERVE_CMD[@]}"
    if [ "$rank" = 0 ]; then serve_resolved "$tmp/resolved.json"; fi
    exit 0
  ) 2>&1
}

# refused NAME PATTERN KEY=VALUE...: rank 0 stops with a line matching PATTERN before anything is resolved
refused() {
  local name=$1 want=$2 out st; shift 2
  out=$(resolve 0 "$@"); st=$?
  if [ "$st" != 0 ] && grep -qE -- "$want" <<<"$out" && ! grep -q '^CMD' <<<"$out" && ! grep -qF "$key" <<<"$out"; then
    ok "$name"
  else bad "$name (status $st)" "${out//$key/(THE KEY)}"; fi
}

for rank in 0 1; do
  without=$(resolve "$rank" 'unset API_KEY_FILE')
  shipped=$(resolve "$rank")
  set_=$(resolve "$rank" "API_KEY_FILE='$keys'")
  if grep -q '^CMD' <<<"$without" && [ "$shipped" = "$without" ] && ! grep -q 'api-key' <<<"$shipped"; then
    ok "rank $rank: the shipped empty value changes no word of the command line or environment"
  else bad "rank $rank: the shipped empty value" "$(diff <(echo "$without") <(echo "$shipped"))"; fi
  want=$without
  [ "$rank" = 1 ] || want=$without$'\n'"CMD --api-key-file"$'\n'"CMD $keys"
  if [ "$set_" = "$want" ]; then ok "rank $rank: a key file adds $([ "$rank" = 0 ] && echo "--api-key-file and its path" || echo nothing)"
  else bad "rank $rank: a key file" "$(diff <(echo "$want") <(echo "$set_"))"; fi
done
out=$(HOME=$tmp resolve 0 "API_KEY_FILE='\$HOME/keys'")
if grep -qxF "CMD $keys" <<<"$out"; then ok "\$HOME in the path is the box's own"; else bad "\$HOME in the path" "$out"; fi
if [ -s "$tmp/resolved.json" ] && grep -qF -- "$keys" "$tmp/resolved.json" && ! grep -qF "$key" "$tmp/resolved.json"; then
  ok "resolved.json has the path and not the key"
else bad "resolved.json"; fi

refused "the key itself in place of the path refused, and not printed" 'must be the absolute path.*value not shown' "API_KEY_FILE=$key"
refused "a relative path refused" 'must be the absolute path' API_KEY_FILE=keys
refused "a key that starts with / refused, and not printed" 'names no file on this box.*node0' "API_KEY_FILE=/$key+abc="
refused "a missing file refused" 'names no file on this box' "API_KEY_FILE='$tmp/none'"
refused "a directory refused" 'is not a plain file' "API_KEY_FILE='$tmp/runs'"
ln -s "$keys" "$tmp/link"
refused "a symlink refused" 'names a symlink' "API_KEY_FILE='$tmp/link'"
: >"$tmp/empty"; chmod 600 "$tmp/empty"
refused "an empty file refused" 'names an empty file' "API_KEY_FILE='$tmp/empty'"
for mode in 644 640 604 620 602 610; do
  chmod "$mode" "$keys"
  refused "mode $mode refused" "has mode $mode, open to other users: chmod 600" "API_KEY_FILE='$keys'"
done
chmod 400 "$keys"
out=$(resolve 0 "API_KEY_FILE='$keys'")
if grep -qxF "CMD $keys" <<<"$out"; then ok "mode 400 taken"; else bad "mode 400" "$out"; fi

# a server that answers only to the key: the probe (serve-rank0.sh chat) and the bench's requests carry it
KEY=$key python3 - "$tmp/port" <<'PY' &
import http.server, json, os, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        good = self.headers["Authorization"] == "Bearer " + os.environ["KEY"]
        body = json.dumps({"choices": [{"message": {"content": "four"}}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
        self.send_response(200 if good else 401)
        self.end_headers()
        self.wfile.write(body.encode())
    def log_message(self, *a):
        pass
s = http.server.HTTPServer(("127.0.0.1", 0), H)
with open(sys.argv[1] + ".new", "w") as f:
    f.write(str(s.server_port))
os.rename(sys.argv[1] + ".new", sys.argv[1])
s.serve_forever()
PY
server=$!
disown "$server"
for _ in $(seq 1 100); do [ -s "$tmp/port" ] && break; sleep 0.1; done
port=$(cat "$tmp/port")

probe() { conf "SERVE_PORT=$port" "$@"; RUN_ID=test TF_SERVE_CONF=$tmp/serve.conf "$here/serve-rank0.sh" chat "2+2?" 8 2>&1; }
out=$(probe "API_KEY_FILE='$keys'"); st=$?
if [ "$st" = 0 ] && grep -q '"reply": "four"' <<<"$out"; then ok "the probe sends the key"; else bad "the probe with the key (status $st)" "${out//$key/(THE KEY)}"; fi
if [ -n "$(ls "$tmp/runs/test")" ] && ! grep -rqF "$key" "$tmp/runs" "$tmp/serve.conf" && ! grep -qF "$key" <<<"$out"; then
  ok "the run directory, the conf and the output do not have the key"
else bad "the key is in the run directory, the conf or the output"; fi
out=$(probe "API_KEY_FILE=/$key+abc="); st=$?
if [ "$st" != 0 ] && grep -q 'API_KEY_FILE names a file that cannot be read' <<<"$out" && ! grep -qF "$key" <<<"$out"; then
  ok "the probe does not print a key put in place of the path"
else bad "the probe with a key in place of the path (status $st)" "${out//$key/(THE KEY)}"; fi
out=$(probe); st=$?
if [ "$st" != 0 ] && grep -q '401' <<<"$out"; then ok "without API_KEY_FILE the probe sends none (401)"; else bad "the probe without a key (status $st)" "$out"; fi

bench() { API_KEY_FILE=$1 python3 -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import bench_stream as b; b.run(sys.argv[2], "m", "x", 1, 10); print("answered")' "$here" "http://127.0.0.1:$port" 2>&1; }
out=$(bench "$keys")
if [ "$out" = answered ]; then ok "the bench's requests send the key"; else bad "the bench with the key" "${out//$key/(THE KEY)}"; fi
out=$(bench "")
if grep -q '401' <<<"$out"; then ok "without a key file the bench sends none (401)"; else bad "the bench without a key" "$out"; fi

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
