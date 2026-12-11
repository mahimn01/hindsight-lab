#!/bin/bash
# Follow-on queue D on the second rented machine (A40). It replaces queue C, which had not started anything yet.
# Why: the old recipe's first repeat never gave a memory good enough to count as "knows" (best state 52%), so what
# runs next depends on what the main queue's 'witha' stage does:
#   - 'witha' ran (the old recipe did produce a memory at 80%+): pinned recipe twice, then the plug-in check
#   - 'witha' refused (no memory at 80%+): pinned recipe once -> 'witha' on the best memory there is ->
#     plug-in check -> one last job read from tail_args.txt, only if it starts before the time in tail_deadline.txt
# One job on the GPU at a time. Changes only files in this folder.
cd /workspace/hindsight || exit 1
while ! grep -q "QUEUE DONE" queue.log 2>/dev/null; do sleep 3; done
stage() {   # stage <name> <command...>
  local name="$1"; shift
  echo "$(date -u +%H:%M:%S) START $name" >> queue.log
  "$@" > "$name.out" 2>&1
  echo "$(date -u +%H:%M:%S) END $name exit=$?" >> queue.log
}
if grep -q "END witha exit=0" queue.log; then
  stage pinned python hindsight_diag.py swing --seed 5 --recipe pinned --repeats 2 --reuse
  stage compose python hindsight_diag.py compose --seed 5
else
  stage pinned1 python hindsight_diag.py swing --seed 5 --recipe pinned --repeats 1 --reuse
  A="$(python hindsight_pick_best.py)"
  echo "$(date -u +%H:%M:%S) NOTE witha2 memory: $(cat pick_best.txt)" >> queue.log
  stage witha2 python hindsight_diag.py witha --seed 5 --steps "$(cat witha_steps.txt)" --a_state "$A"
  stage compose python hindsight_diag.py compose --seed 5
  read -r -a TAIL < tail_args.txt
  if [ "${#TAIL[@]}" -gt 0 ] && [ "$(date -u +%H%M)" -lt "$(cat tail_deadline.txt)" ]; then
    stage tail python hindsight_diag.py "${TAIL[@]}"
  else
    echo "$(date -u +%H:%M:%S) NOTE tail job skipped (nothing set, or past $(cat tail_deadline.txt) UTC)" >> queue.log
  fi
fi
echo "$(date -u +%H:%M:%S) QUEUE D DONE" >> queue.log
