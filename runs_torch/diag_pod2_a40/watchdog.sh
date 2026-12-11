#!/bin/bash
# Stops (does not delete) this rented machine after the given number of seconds,
# so it cannot keep billing if nobody is watching. Results on /workspace are kept.
source /etc/rp_environment
sleep "$1"
echo "$(date -u) watchdog: stopping the machine" >> /workspace/watchdog.log
runpodctl stop pod "$RUNPOD_POD_ID" >> /workspace/watchdog.log 2>&1
