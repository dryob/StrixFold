"""Emit the standalone Round 3 aux translation unit; run from any directory."""
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STOCK = ROOT / 'zig/kernels/hip/dsv41/p14_aux_attn.hip'
SHA256 = '74829b22c87331dffe35915adc6eed918c7680d97ec426b016c287aabfaf38aa'

# Overlay the JM delta on the exact stock body (known on both rank baselines).
# A stock numerical change needs a new review, not a fuzzy application of the overlay.
if hashlib.sha256(STOCK.read_bytes()).hexdigest() != SHA256:
    sys.exit('unexpected stock p14_aux_attn.hip; review the Round 3 overlay')
subprocess.run(['patch', '--silent', '--batch', '--forward', '--fuzz=0', '--output=-',
                str(STOCK), str(HERE / 'round3.patch')], check=True)
