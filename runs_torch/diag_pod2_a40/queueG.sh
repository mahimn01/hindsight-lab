#!/bin/bash
# Queue G on the second rented machine (A40). Replaces queue F while F's job (witha1) is running; that job is left
# untouched and this queue simply waits for it.
# Why: the erasing step takes about 18.5 minutes, not 12, so witha1 ends about 21:40 UTC and only two more jobs fit
# before the machine must be released. Ordered by what a cut-off would cost:
#   1. tail   : the 5-minute reference run (step "unknown" on the strong memory). All-or-nothing, so it goes first.
#   2. pinned1: the pinned recipe once. Its rounds are logged one by one, so a cut-off keeps the finished rounds.
# Each only starts before its deadline file's time. One job on the GPU at a time. Changes only files in this folder.
MAIN=/workspace/hindsight; Q=$MAIN/queue.log
cd $MAIN || exit 1
W_PID="$(cat witha1_pid.txt)"
while kill -0 "$W_PID" 2>/dev/null; do sleep 3; done
echo "$(date -u +%H:%M:%S) END witha1 (exit code not captured: see witha1.out)" >> $Q
stage() {   # stage <name> <command...>
  local name="$1"; shift
  echo "$(date -u +%H:%M:%S) START $name" >> $Q
  "$@" > "$name.out" 2>&1
  local rc=$?
  echo "$(date -u +%H:%M:%S) END $name exit=$rc" >> $Q
}
before() { [ "$(date -u +%H%M)" -lt "$(cat $MAIN/$1)" ]; }   # before <file holding a time as HHMM, UTC>
skip() { echo "$(date -u +%H:%M:%S) NOTE $1 skipped: $2" >> $Q; }
read -r -a TAIL < tail_args.txt
if [ "${#TAIL[@]}" -gt 0 ] && before tail_deadline.txt; then stage tail python hindsight_diag.py "${TAIL[@]}"
else skip tail "nothing set, or past $(cat tail_deadline.txt) UTC"; fi
if before pinned_deadline.txt; then stage pinned1 python hindsight_diag.py swing --seed 5 --recipe pinned --repeats 1 --reuse
else skip pinned1 "past $(cat pinned_deadline.txt) UTC"; fi
echo "$(date -u +%H:%M:%S) QUEUE G DONE" >> $Q
