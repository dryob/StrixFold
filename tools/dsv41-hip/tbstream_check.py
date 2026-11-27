#!/usr/bin/env python3
"""Read-only USB4STREAM preflight; use --help for the maintenance open probe."""
HELP = """tbstream_check.py: preflight of a USB4STREAM rail set against its layout v2 snapshot, one host.

  tbstream_check.py --layout PATH --devices /dev/tbstreamN[,/dev/tbstreamM...] --rails {1,2,3,4}
                     [--memlock-mib N] [--memlock-source shell|unit] [--probe-open] [--open-timeout-ms N] [--json]

Normal mode only reads: the layout snapshot (must be version 2; its stream records are the top-level keys
containing '/'), each device's char node and read/write access, its configfs stream group (ring_size, throttling,
busy_poll, gpu_direct, in/out HopIDs against the layout), and the slab's memlock requirement. It never opens a
/dev/tbstreamN, never writes configfs, loads no modules and attempts no recovery. Missing, malformed, version-1 or
stale state fails. Devices are ordered: list index is the rail index, so the order is protocol identity.

--probe-open is an explicit maintenance operation. It opens each device O_RDWR|O_CLOEXEC in an owned child process,
then closes it. Open allocates the rings, and the last close sends CLOSE to the peer rank, so the pair's state
changes; do not run it against a serving pair. A timeout (default 2000 ms) sends SIGKILL, waits 200 ms for
reaping and reports FAIL; an uninterruptible child requires the external supervisor. Static "openable" is not a receipt.

Exit 0 when every check passes, 1 when any fails, 2 on bad arguments.
"""
import argparse
import json
import os
import re
import resource
import stat
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdma_check import memlock_bytes  # noqa: E402

DEV_RE = re.compile(r"/dev/tbstream(?:0|[1-9][0-9]{0,2})")
RECORD_KEYS = ("device", "configfs", "exists", "attached", "openable", "config", "in_hopid", "out_hopid")
CONFIG_KEYS = ("ring_size", "throttling", "busy_poll", "gpu_direct")
FLAG_KEYS = ("exists", "attached", "openable")
LIVE_KEYS = ("ring_size", "throttling", "busy_poll", "gpu_direct", "in_hopid", "out_hopid")
# name -> (predicate, text of the requirement shown on failure)
RULES = {
    "ring_size": (lambda v: v > 0, "> 0"),
    "throttling": (lambda v: v >= 0, ">= 0"),
    "busy_poll": (lambda v: v in (0, 1), "0 or 1"),
    "gpu_direct": (lambda v: v == 0, "0"),
    "in_hopid": (lambda v: v > 0, "> 0"),
    "out_hopid": (lambda v: v > 0, "> 0"),
}
PROBE_CODE = ("import os, sys\n"
              "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CLOEXEC)\n"
              "os.close(fd)\n")


def check(name, ok, detail):
    return {"name": name, "ok": bool(ok), "detail": detail}


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def no_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def read_layout(path):
    """Return (document, None) or (None, reason)."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as exc:
        return None, f"cannot read {path}: {exc.strerror or exc}"
    try:
        return json.loads(text, object_pairs_hook=no_duplicate_keys), None
    except ValueError as exc:
        return None, f"malformed JSON in {path}: {exc}"


def stream_records(doc):
    return {k: v for k, v in doc.items() if "/" in k}


def layout_problems(doc):
    """Reasons the snapshot cannot be used; empty when it is a valid version-2 document."""
    if not isinstance(doc, dict):
        return ["layout is not a JSON object"]
    if doc.get("version") != 2 or isinstance(doc.get("version"), bool):
        return [f"layout version {doc.get('version')} is not 2 (version 1 and unknown layouts are refused)"]
    recs = stream_records(doc)
    if not recs:
        return ["no stream records (top-level keys containing '/')"]
    problems = []
    for key, rec in recs.items():
        if not isinstance(rec, dict):
            problems.append(f"{key} is not an object")
            continue
        for k in RECORD_KEYS:
            if k not in rec:
                problems.append(f"{key} missing {k}")
        for k in ("device", "configfs"):
            if k in rec and (not isinstance(rec[k], str) or not rec[k].startswith("/")):
                problems.append(f"{key} {k} is not an absolute path")
        for k in FLAG_KEYS:
            if k in rec and not isinstance(rec[k], bool):
                problems.append(f"{key} {k} is not a boolean")
        for k in ("in_hopid", "out_hopid"):
            if k in rec and not is_int(rec[k]):
                problems.append(f"{key} {k} is not an integer")
        config = rec.get("config")
        if "config" in rec and not isinstance(config, dict):
            problems.append(f"{key} config is not an object")
        elif isinstance(config, dict):
            for k in CONFIG_KEYS:
                if k not in config:
                    problems.append(f"{key} config missing {k}")
                elif not is_int(config[k]):
                    problems.append(f"{key} config {k} is not an integer")
    return problems


def records_for(doc, device):
    return [(k, r) for k, r in stream_records(doc).items() if isinstance(r, dict) and r.get("device") == device]


def node_state(path):
    """(kind, access_ok): kind is 'missing', 'chardev' or 'other'. Read-only: stat and access only."""
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return "missing", False
    kind = "chardev" if stat.S_ISCHR(mode) else "other"
    return kind, os.access(path, os.R_OK | os.W_OK)


def read_attr(group, name):
    try:
        with open(os.path.join(group, name), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def as_int(text):
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def configfs_problems(rec):
    """Compare live configfs attributes against the layout record; return (problems, live values)."""
    group = rec["configfs"]
    problems, live = [], {}
    for name in LIVE_KEYS:
        value = as_int(read_attr(group, name))
        if value is None:
            problems.append(f"{name} unreadable or not an integer")
            continue
        live[name] = value
        pred, need = RULES[name]
        if not pred(value):
            problems.append(f"{name} live {value}, need {need}")
    layout = {k: rec["config"][k] for k in CONFIG_KEYS}
    layout.update(in_hopid=rec["in_hopid"], out_hopid=rec["out_hopid"])
    for name, value in layout.items():
        pred, need = RULES.get(name, (None, None))
        if pred is not None and not pred(value):
            problems.append(f"{name} layout {value}, need {need}")
        if name in live and live[name] != value:
            problems.append(f"{name} live {live[name]} != layout {value}")
    return problems, live


def probe_open(dev, timeout_ms, code=None):
    """Blocking open/close in an owned child; timeouts kill and bound reaping, reporting an unreaped child."""
    code = PROBE_CODE if code is None else code
    proc = subprocess.Popen([sys.executable, "-c", code, dev], stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, close_fds=True)
    try:
        _, err = proc.communicate(timeout=timeout_ms / 1000.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.communicate(timeout=0.2)
        except subprocess.TimeoutExpired:
            return False, f"open/close timed out; child {proc.pid} did not reap after SIGKILL; supervisor required"
        return False, f"open/close timed out after {timeout_ms} ms; child killed and reaped"
    if proc.returncode != 0:
        tail = (err or b"").decode("utf-8", "replace").strip()[-300:]
        return False, f"open/close exited {proc.returncode}: {tail}"
    return True, "open/close returned ok (last close may send CLOSE to the peer)"


def memlock_check(source, mib):
    try:
        soft, text = memlock_bytes(source)
    except (OSError, ValueError) as exc:
        return check("memlock", False, f"{source} memlock query failed: {exc}")
    ok = soft is not None and (soft == resource.RLIM_INFINITY or soft >= (mib << 20))
    relation = ">=" if ok else "<"
    return check("memlock", ok, f"{source} soft {text} {relation} {mib} MiB")


def device_checks(dev, doc, probe, timeout_ms):
    """Per-device checks; the probe runs only when every static check for this device passed."""
    out = []
    found = records_for(doc, dev)
    if len(found) != 1:
        reason = (f"no layout record for {dev}" if not found else
                  f"duplicate layout records for {dev}: " + ", ".join(k for k, _ in found))
        return out + [check(f"{dev} layout record", False, reason)] + (
            [check(f"{dev} probe-open", False, "skipped: device checks failed")] if probe else [])
    key, rec = found[0]
    out.append(check(f"{dev} layout record", True, f"{key}"))
    flags = [k for k in FLAG_KEYS if rec.get(k) is not True]
    out.append(check(f"{dev} layout flags", not flags,
                     "exists, attached, openable all true" if not flags else f"layout flags false: {', '.join(flags)}"))
    kind, access = node_state(dev)
    out.append(check(f"{dev} char node", kind == "chardev",
                     {"missing": "absent", "other": "not a character device"}.get(kind, "character device")))
    if kind == "missing":
        out.append(check(f"{dev} access", False, "no read/write access (node absent)"))
    else:
        out.append(check(f"{dev} access", access,
                         f"read/write ok for uid {os.getuid()}" if access else
                         f"no read/write access on {dev} for uid {os.getuid()}"))
    if os.path.isdir(rec["configfs"]):
        problems, live = configfs_problems(rec)
        detail = "; ".join(problems) if problems else (
            " ".join(f"{k}={live[k]}" for k in LIVE_KEYS) + f" match layout {key}")
        out.append(check(f"{dev} configfs", not problems, detail))
    else:
        out.append(check(f"{dev} configfs", False, f"configfs group absent: {rec['configfs']}"))
    if probe:
        ok_so_far = all(c["ok"] for c in out)
        if ok_so_far:
            ok, detail = probe_open(dev, timeout_ms)
            out.append(check(f"{dev} probe-open", ok, detail))
        else:
            out.append(check(f"{dev} probe-open", False, "skipped: device checks failed"))
    return out


def run(layout, devices, rails, memlock_mib, memlock_source, probe, timeout_ms):
    checks = []
    doc, err = read_layout(layout)
    if err:
        checks.append(check("layout", False, err))
    else:
        problems = layout_problems(doc)
        if problems:
            checks.append(check("layout", False, "; ".join(problems)))
        else:
            n = len(stream_records(doc))
            checks.append(check("layout", True, f"version 2, {n} stream records"))
            for dev in devices:
                checks.extend(device_checks(dev, doc, probe, timeout_ms))
    checks.append(memlock_check(memlock_source, memlock_mib))
    return {"ok": all(c["ok"] for c in checks), "layout": layout, "checks": checks}


def build_parser():
    p = argparse.ArgumentParser(
        description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="--probe-open OPENS each device in a child (O_RDWR|O_CLOEXEC) and closes it. Open allocates the "
               "rings and the last close sends CLOSE to the peer rank. Use it only on a pair that is not serving.")
    p.add_argument("--layout", required=True, help="layout version 2 JSON (e.g. /run/usb4stream-layout.json)")
    p.add_argument("--devices", required=True, help="comma-separated /dev/tbstreamN in rail order")
    p.add_argument("--rails", required=True, type=int, choices=(1, 2, 3, 4), help="rail count (1..4)")
    p.add_argument("--memlock-mib", type=int, default=256, help="required RLIMIT_MEMLOCK soft limit (default 256)")
    p.add_argument("--memlock-source", choices=("shell", "unit"), default="shell",
                   help="shell: this process's limit; unit: the user manager's DefaultLimitMEMLOCK")
    p.add_argument("--probe-open", action="store_true",
                   help="maintenance: open and close each device in a child; the peer receives CLOSE. "
                        "Off by default; never run against a serving pair")
    p.add_argument("--open-timeout-ms", type=int, default=2000,
                   help="with --probe-open, kill and report FAIL after this many milliseconds (default 2000)")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    devices = [d.strip() for d in args.devices.split(",")]
    for dev in devices:
        if not DEV_RE.fullmatch(dev):
            parser.error(f"--devices entry {dev!r} is not /dev/tbstreamN")
    if len(devices) != args.rails:
        parser.error(f"--devices lists {len(devices)} devices but --rails is {args.rails}")
    if len(set(devices)) != len(devices):
        parser.error("--devices contains duplicates")
    if args.open_timeout_ms <= 0:
        parser.error("--open-timeout-ms must be positive")
    if args.memlock_mib <= 0:
        parser.error("--memlock-mib must be positive")
    report = run(args.layout, devices, args.rails, args.memlock_mib, args.memlock_source,
                 args.probe_open, args.open_timeout_ms)
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        for c in report["checks"]:
            print(f"tbstream check {c['name']}: {'ok' if c['ok'] else 'FAIL'}: {c['detail']}")
        print(f"tbstream check: {'ok' if report['ok'] else 'FAILED'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
