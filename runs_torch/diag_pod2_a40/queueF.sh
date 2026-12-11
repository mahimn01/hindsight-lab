#!/bin/bash
# Queue F on the second rented machine (A40). Replaces queue E while E's first job (low_a) was running; that job
# is left untouched and this queue simply waits for it.
# Why: the stage helper in the earlier queues printed the exit code of `date` instead of the job's, so the line
# "END witha exit=0" was written although witha had refused (no memory at 80%+), and queue E skipped witha1.
# Fixed here: the job's exit code is captured before anything else runs.
# Order: (low_a, already running) -> witha1: all six steps on the old recipe's best END state (repeat 2, 76%/81%;
# the choice the original rule makes) -> pinned1 -> compose -> tail, the last three only before their deadlines.
# One job on the GPU at a time. Changes only files in /workspace/hindsight and /workspace/hindsight_low.
MAIN=/workspace/hindsight; LOW=/workspace/hindsight_low; Q=$MAIN/queue.log
cd $MAIN || exit 1
LOW_PID="$(cat low_a_pid.txt)"
while kill -0 "$LOW_PID" 2>/dev/null; do sleep 3; done
echo "$(date -u +%H:%M:%S) END low_a (exit code not captured: see /workspace/hindsight_low/low_a.out)" >> $Q
stage() {   # stage <name> <command...>   runs in the current folder
  local name="$1"; shift
  echo "$(date -u +%H:%M:%S) START $name" >> $Q
  "$@" > "$name.out" 2>&1
  local rc=$?
  echo "$(date -u +%H:%M:%S) END $name exit=$rc" >> $Q
}
before() { [ "$(date -u +%H%M)" -lt "$(cat $MAIN/$1)" ]; }   # before <file holding a time as HHMM, UTC>
skip() { echo "$(date -u +%H:%M:%S) NOTE $1 skipped: $2" >> $Q; }
echo "$(date -u +%H:%M:%S) NOTE witha1 memory: $(cat witha1_state.txt); steps $(cat witha_steps.txt)" >> $Q
stage witha1 python hindsight_diag.py witha --seed 5 --steps "$(cat witha_steps.txt)" --a_state "$(cat witha1_state.txt)"
if before pinned_deadline.txt; then stage pinned1 python hindsight_diag.py swing --seed 5 --recipe pinned --repeats 1 --reuse
else skip pinned1 "past $(cat pinned_deadline.txt) UTC"; fi
if before compose_deadline.txt; then stage compose python hindsight_diag.py compose --seed 5
else skip compose "past $(cat compose_deadline.txt) UTC"; fi
read -r -a TAIL < tail_args.txt
if [ "${#TAIL[@]}" -gt 0 ] && before tail_deadline.txt; then cd "$(cat tail_dir.txt)" && stage tail python hindsight_diag.py "${TAIL[@]}"
else skip tail "nothing set, or past $(cat tail_deadline.txt) UTC"; fi
echo "$(date -u +%H:%M:%S) QUEUE F DONE" >> $Q
