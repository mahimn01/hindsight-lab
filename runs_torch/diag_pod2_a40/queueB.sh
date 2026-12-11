#!/bin/bash
# Diagnostics queue on the second rented machine (A40, pod [id removed]). Order: the plain-method controls first
# (they need only memory N), then the swing study from the saved state after the bare rounds (copied from the first
# machine), then the checks that need a memory A. One job on the GPU at a time. Changes only files in this folder.
cd /workspace/hindsight || exit 1
stage() {   # stage <name> <command...>
  local name="$1"; shift
  echo "$(date -u +%H:%M:%S) START $name" >> queue.log
  "$@" > "$name.out" 2>&1
  echo "$(date -u +%H:%M:%S) END $name exit=$?" >> queue.log
}
stage controls python hindsight_diag.py controls --seed 5
while [ ! -s ckpt/A_seed5_round14.pt ]; do sleep 2; done      # the shared starting state, copied from the first machine
stage swing    python hindsight_diag.py swing --seed 5 --repeats "$(cat reps.txt)" --reuse
stage witha    python hindsight_diag.py witha --seed 5 --steps "$(cat witha_steps.txt)"
echo "$(date -u +%H:%M:%S) QUEUE DONE" >> queue.log
