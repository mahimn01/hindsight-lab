"""
Hindsight launcher: sends jobs to the Modal app "hindsight-lab", keeps the money ledger, and reports progress.

WHAT IT DOES
  spawn <specs.json>   sends every job in the file (a list of job specs for hindsight_lab.py) to Modal and
                       writes each one into the ledger. Refuses if the worst case would pass the money limit.
  status               one line per job in the ledger: waiting / running / done, seconds used, cost so far
  cancel <job> [secs]  stops one job that is waiting or running and books `secs` seconds for it (0 if it had not
                       started). Used when a waiting job would otherwise start on a machine with older code.
  wait <stage> ...     blocks until every job of the named stage(s) has finished, then prints the same summary
  fetch <stage>        (printed hint only) the command that copies a stage's results from Modal to this Mac

WHY
  The budget is 70-80 dollars. The ledger makes the limit hold by construction: money already spent (measured
  seconds of finished jobs) plus the worst case of everything still running (each job's own time limit) must
  stay under HARD_LIMIT before anything new is sent.

HOW TO RUN (with the Python that belongs to the Modal command-line tool, which has the modal library)
    python hindsight_launch.py spawn runs_modal/specs/s0.json
    python hindsight_launch.py status
    python hindsight_launch.py wait s0

WHAT IT CHANGES
  "spawn" starts paid jobs on Modal (about 2.3 dollars per job-hour). "status" and "wait" only read.
  All three write the ledger file runs_modal/ledger.json on this Mac.
"""
import fcntl
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import modal

APP = "hindsight-lab"
FUNCTION = "run_job_v11"     # newest name of the job runner (hindsight_modal.py explains why names change with the code)
RATE = 2.30 / 3600          # dollars per job-second: L40S 1.99/h plus processor and memory (checked against the bill)
# A job may carry its own runner name and its own rate (spec["function"], spec["rate"]): the larger model's runner
# reserves more memory and is counted at a higher rate. A job without them uses the two values above.
# 70 -> 75 on 2026-12-11: Mahimn approved a further test of 10-15 dollars when the ledger stood at 63.41.
STOP_LAUNCHING = 75.0       # no new stage once measured spend reaches this
HARD_LIMIT = 78.0           # spent + worst case of running jobs + worst case of new jobs must stay under this (unchanged)
LEDGER = Path(__file__).parent / "runs_modal" / "ledger.json"


def load() -> dict:
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {"jobs": {}}


def save(led: dict) -> None:
    LEDGER.parent.mkdir(exist_ok=True)
    tmp = LEDGER.with_suffix(".tmp")
    tmp.write_text(json.dumps(led, indent=1))
    tmp.replace(LEDGER)


def refresh(led: dict) -> None:
    """Asks Modal about every job that is not yet marked finished and records what came back."""
    for job, row in led["jobs"].items():
        if row.get("state") in ("done", "failed"):
            continue
        try:
            res = modal.FunctionCall.from_id(row["call_id"]).get(timeout=0)
            row |= {"state": "done" if res["exit_code"] == 0 and not res["timed_out"] else "failed", "seconds": res["seconds"],
                    "exit_code": res["exit_code"], "timed_out": res["timed_out"], "finished_utc": res["finished_utc"]}
        except TimeoutError:
            row["state"] = "running"
        except (modal.exception.FunctionTimeoutError, modal.exception.RemoteError, modal.exception.ExecutionError) as err:
            # the call itself broke on Modal's side (for example its own hard stop): count the full time limit
            row |= {"state": "failed", "seconds": row.get("seconds", row["limit_s"]), "error": f"{type(err).__name__}: {err}"[:300]}
        except Exception as err:
            # anything else (a network hiccup on this Mac, for instance) says nothing about the job: ask again later
            row |= {"state": "running", "last_error": f"{type(err).__name__}: {err}"[:300]}
    save(led)


def money(led: dict) -> tuple[float, float]:
    """Measured cost of finished jobs, and the worst case still open for unfinished ones."""
    rows = led["jobs"].values()
    spent = (sum(r["seconds"] * r.get("rate", RATE) for r in rows if r.get("state") in ("done", "failed"))
             + sum(r.get("earlier_seconds", 0) * r.get("rate", RATE) for r in rows))
    open_worst = sum(r["limit_s"] * r.get("rate", RATE) for r in rows if r.get("state") not in ("done", "failed"))
    return spent, open_worst


def show(led: dict, stage: str | None = None) -> None:
    for job, r in led["jobs"].items():
        if stage and r["stage"] != stage:
            continue
        used = f"{r['seconds']:7.0f}s ${r['seconds'] * r.get('rate', RATE):5.2f}" if "seconds" in r else f"   limit {r['limit_s']}s"
        print(f"  {r.get('state', '?'):8s} {job:42s} {used} {r.get('error', '')}")
    spent, open_worst = money(led)
    print(f"measured so far ${spent:.2f} | worst case still open ${open_worst:.2f} | stop-launching line ${STOP_LAUNCHING:.0f} | hard limit ${HARD_LIMIT:.0f}")


@contextmanager
def locked():
    """Only one copy of this script may read-and-rewrite the ledger at a time (a waiting copy and a sending copy
    could otherwise overwrite each other and lose a job from the money count)."""
    LEDGER.parent.mkdir(exist_ok=True)
    with open(LEDGER.with_suffix(".lock"), "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def current() -> dict:
    """The ledger as it is on disk right now, brought up to date with Modal."""
    with locked():
        led = load()
        refresh(led)
    return led


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "wait":
        stages = sys.argv[2:]
        led = current()
        while any(r.get("state") == "running" for r in led["jobs"].values() if r["stage"] in stages):
            time.sleep(30)
            led = current()
        for stage in stages:
            show(led, stage)
        return
    if cmd == "status":
        show(current(), sys.argv[2] if len(sys.argv) > 2 else None)
        return
    with locked():
        spawn_or_fail(cmd)


def spawn_or_fail(cmd: str) -> None:
    led = load()
    refresh(led)
    if cmd == "spawn":
        specs = json.loads(Path(sys.argv[2]).read_text())
        fresh = [s for s in specs if s["job"] not in led["jobs"] or led["jobs"][s["job"]].get("state") == "failed" and "--again" in sys.argv]
        spent, open_worst = money(led)
        new_worst = sum(s["limit_s"] * s.get("rate", RATE) for s in fresh)
        print(f"{len(fresh)} job(s) to send | their worst case ${new_worst:.2f} | measured so far ${spent:.2f} | open worst case ${open_worst:.2f}")
        if spent >= STOP_LAUNCHING or spent + open_worst + new_worst > HARD_LIMIT:
            raise SystemExit("REFUSED: this would pass the money limit")
        for s in fresh:
            # jobs go out in the order they are written in the file, each to the runner its spec names
            name = s.get("function", FUNCTION)
            call = modal.Function.from_name(APP, name).spawn(s)
            # an earlier attempt of the same job (failed or cancelled) keeps its cost in the money count
            earlier = led["jobs"].get(s["job"], {})
            led["jobs"][s["job"]] = {"stage": s["stage"], "call_id": call.object_id, "limit_s": s["limit_s"], "state": "running",
                                     "function": name, "rate": s.get("rate", RATE), "spawned_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                                     "earlier_seconds": earlier.get("earlier_seconds", 0) + earlier.get("seconds", 0)}
            save(led)
            print("sent", s["job"])
    elif cmd == "cancel":
        # stops a job that is waiting or running. Its time so far is not known here, so the money count takes the
        # seconds given on the command line (0 for a job that had not started); the Modal bill is the check.
        job, used = sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
        row = led["jobs"][job]
        modal.FunctionCall.from_id(row["call_id"]).cancel()
        row |= {"state": "failed", "seconds": used, "error": "cancelled by hand"}
        save(led)
        print("cancelled", job)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
