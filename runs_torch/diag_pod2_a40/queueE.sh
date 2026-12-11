#!/bin/bash
# Queue E on the second rented machine (A40). Replaces queue D, which had not started anything.
# Why the order changed: last night's table shows the "knows" model failed to learn the rule both when it answered
# practice files from memory (74-79%) and when it did not (4%). So both kinds of memory are tested, old recipe only:
#   1. witha1 : all six steps on the old recipe's strongest saved state (skipped if the main queue's own 'witha' ran)
#   2. low_a  : the steps in low_steps.txt on the first repeat's END state (the state last night's protocol would
#               have used), in its own folder (/workspace/hindsight_low) so no result or saved add-on is overwritten
#   3. pinned1: the pinned recipe once, from the same saved state   (only if it starts before pinned_deadline.txt)
#   4. compose: the plug-in check                                   (only if it starts before compose_deadline.txt)
#   5. tail   : one last job from tail_args.txt, run in tail_dir.txt (only if it starts before tail_deadline.txt)
# One job on the GPU at a time. Changes only files in /workspace/hindsight and /workspace/hindsight_low.
MAIN=/workspace/hindsight; LOW=/workspace/hindsight_low; Q=$MAIN/queue.log
cd $MAIN || exit 1
while ! grep -q "QUEUE DONE" $Q 2>/dev/null; do sleep 3; done
stage() {   # stage <name> <command...>   runs in the current folder
  local name="$1"; shift
  echo "$(date -u +%H:%M:%S) START $name" >> $Q
  "$@" > "$name.out" 2>&1
  echo "$(date -u +%H:%M:%S) END $name exit=$?" >> $Q
}
before() { [ "$(date -u +%H%M)" -lt "$(cat $MAIN/$1)" ]; }   # before <file holding a time as HHMM, UTC>
skip() { echo "$(date -u +%H:%M:%S) NOTE $1 skipped: $2" >> $Q; }
if ! grep -q "END witha exit=0" $Q; then
  echo "$(date -u +%H:%M:%S) NOTE witha1 memory: $(cat witha1_state.txt)" >> $Q
  stage witha1 python hindsight_diag.py witha --seed 5 --steps "$(cat witha_steps.txt)" --a_state "$(cat witha1_state.txt)"
fi
echo "$(date -u +%H:%M:%S) NOTE low_a memory: $(cat low_state.txt); steps $(cat low_steps.txt)" >> $Q
cd $LOW && stage low_a python hindsight_diag.py witha --seed 5 --steps "$(cat $MAIN/low_steps.txt)" --a_state "$(cat $MAIN/low_state.txt)"
cd $MAIN || exit 1
if before pinned_deadline.txt; then stage pinned1 python hindsight_diag.py swing --seed 5 --recipe pinned --repeats 1 --reuse
else skip pinned1 "past $(cat pinned_deadline.txt) UTC"; fi
if before compose_deadline.txt; then stage compose python hindsight_diag.py compose --seed 5
else skip compose "past $(cat compose_deadline.txt) UTC"; fi
read -r -a TAIL < tail_args.txt
if [ "${#TAIL[@]}" -gt 0 ] && before tail_deadline.txt; then cd "$(cat tail_dir.txt)" && stage tail python hindsight_diag.py "${TAIL[@]}"
else skip tail "nothing set, or past $(cat tail_deadline.txt) UTC"; fi
echo "$(date -u +%H:%M:%S) QUEUE E DONE" >> $Q
