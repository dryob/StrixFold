#!/bin/bash
# Rank 1 host, inside the rank container: stop rank 1 (TERM, then KILL after 50 s). Called by ds41-rank1's ExecStop.
pkill -TERM -x tf-dsv41-lanes
for i in $(seq 50); do pgrep -x tf-dsv41-lanes >/dev/null || exit 0; sleep 1; done
pkill -KILL -x tf-dsv41-lanes
exit 0
