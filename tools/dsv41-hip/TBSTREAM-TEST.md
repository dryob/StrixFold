# tbstream hardware test protocol (stub)

The deployment-specific, operator-attended runbook for the tbstream backend is kept
privately; it names machines, addresses and local tooling that do not belong in a public
repository. What a test run has to cover, in order:

1. Preconditions: both ranks stopped; patched kernel and signed tbstream driver on both
   hosts; LAN control reachable (TP_PORT and TP_DATA_PORT+10); no USB4 IP, no TCP tensor
   fallback; an operator with console and power access to both hosts.
2. Build the HIP target on the hardware (it has not been hardware-qualified); keep the
   production deployment untouched and build into a separate trial root.
3. Device setup (configfs), then single-rail, both-direction transfers with the ranks
   stopped, before any 2- or 4-rail run. Do not probe a hung rail by opening it again.
4. Correctness (token and logits hashes against stock), baseline against the stock
   transport, then a soak.
5. Rollback: stop trial ranks, unload the trial driver/devices, return to the stock
   kernel and configuration, verify health on both hosts.

See TBSTREAM-DESIGN.md for the protocol and lifetime rules.
