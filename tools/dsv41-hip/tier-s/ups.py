#!/usr/bin/env python3
"""ups.py line|ok [MAXLOAD]: the UPS the machine and the eGPU dock hang on, through NUT, read-only, anonymous.
TIER_S_NUT=host:port and TIER_S_UPS_NAME come from /etc/tier-s/tier-s.env (or the environment).
  line  prints "STATUS|load%|runtime_s|charge%|input_V" (STATUS as NUT gives it, e.g. "OL", "OL BOOST", "OB DISCHRG");
        "UNREACHABLE|||| " and exit 2 when NUT does not answer.
  ok    exit 0 when on line power (OL, no OB / LB / OVER token) and load < MAXLOAD (default 85): the preflight of every
        R9700 / DS41 window. Exit 1 otherwise, 2 when unreachable (a window must not start on an unknown UPS).
"""
import os, socket, sys

def _env(k):
    f = os.environ.get("TIER_S_ENV", "/etc/tier-s/tier-s.env")
    if k in os.environ: return os.environ[k]
    try:
        for l in open(f):
            m = l.strip().split("=", 1)
            if len(m) == 2 and m[0] == k: return m[1].strip().strip("\"'")
    except OSError: pass
    return ""

def read():
    nut = _env('TIER_S_NUT'); name = _env('TIER_S_UPS_NAME') or 'ups'
    if not nut: raise OSError('TIER_S_NUT is not set')
    host, _, port = nut.partition(':')
    s = socket.create_connection((host, int(port or 3493)), timeout=6)
    s.settimeout(6)
    s.sendall(('LIST VAR %s\nLOGOUT\n' % name).encode())
    buf = b''
    try:
        while True:
            d = s.recv(65536)
            if not d: break
            buf += d
    except OSError:
        pass
    s.close()
    v = {}
    for l in buf.decode(errors='replace').splitlines():
        p = l.split(' ', 3)
        if len(p) == 4 and p[0] == 'VAR': v[p[2]] = p[3].strip('"')
    if 'ups.status' not in v: raise OSError('no ups.status in the answer')
    return v

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'line'
    try:
        v = read()
    except OSError as e:
        print('UNREACHABLE||||', e)
        return 2
    st = v.get('ups.status', '')
    print('|'.join([st, v.get('ups.load', ''), v.get('battery.runtime', ''), v.get('battery.charge', ''), v.get('input.voltage', '')]))
    if mode != 'ok': return 0
    tok = st.split()
    try: load = float(v.get('ups.load', 'nan'))
    except ValueError: load = float('nan')
    mx = float(sys.argv[2]) if len(sys.argv) > 2 else 85.0
    good = 'OL' in tok and not ({'OB', 'LB', 'OVER'} & set(tok)) and load < mx
    return 0 if good else 1

if __name__ == '__main__':
    sys.exit(main())
