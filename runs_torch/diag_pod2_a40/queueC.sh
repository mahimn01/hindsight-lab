#!/bin/bash
# Follow-on queue on the second rented machine (A40): starts when the main queue has written "QUEUE DONE".
# Runs the pinned-recipe test twice from the same saved state, then the plug-in check. One job on the GPU at a time.
# Changes only files in this folder.
cd /workspace/hindsight || exit 1
while ! grep -q "QUEUE DONE" queue.log 2>/dev/null; do sleep 3; done
stage() {   # stage <name> <command...>
  local name="$1"; shift
  echo "$(date -u +%H:%M:%S) START $name" >> queue.log
  "$@" > "$name.out" 2>&1
  echo "$(date -u +%H:%M:%S) END $name exit=$?" >> queue.log
}
stage pinned  python hindsight_diag.py swing --seed 5 --recipe pinned --repeats 2 --reuse
stage compose python hindsight_diag.py compose --seed 5
echo "$(date -u +%H:%M:%S) QUEUE C DONE" >> queue.log
