"""
Hindsight on Modal: the cloud side of the Modal round (started 2026-12-10).

WHAT IT DOES
  Defines a small Modal app, "hindsight-lab", with two functions:
    fetch_model   downloads a public model (Qwen/Qwen3-4B unless another is named) once into the app's own
                  storage volume
    run_job       rents one L40S graphics card, runs ONE job (a list of experiments from hindsight_lab.py) in a
                  fresh Python process, and saves every result and add-on to the storage volume
  Jobs are sent to it by hindsight_launch.py.
  A job's spec may name its model ("model"), its pool of facts ("pool"), how many pages go through the model at
  once in training ("pages") and its own folder for saved lists ("ckpt", under /vol/ck). Added 2026-12-11 for the
  three-model test; a spec without them runs exactly as before.

WHY
  A 70-80 dollar budget on Modal was set aside for more comprehensive and faster runs than the RunPod round.

HOW TO RUN (from this folder; the Modal command-line tool is already logged in on this Mac)
    modal deploy hindsight_modal.py                         puts the app in place; costs nothing while idle
    <modal's python> hindsight_launch.py spawn specs.json   sends jobs (see that file)

WHAT IT CHANGES / WHAT IT COSTS
  Creates the Modal app "hindsight-lab" and the Modal volume "hindsight-vol" in this Modal workspace, both new and
  used by nothing else. It never touches the other apps or volumes in the workspace.
  Money: about 2.3 dollars per hour per running job (L40S 1.99 + processor + memory), billed by the second, only
  while a job runs. The larger model's runner (run_job_big_v11) reserves 48 GB of ordinary memory instead of
  20 GB and is counted at 2.6 dollars per hour. Safety limits: every job is stopped at its own time limit (spec["limit_s"]), the function has
  a hard stop of 3 hours, at most MAX_CONTAINERS jobs run at once, nothing is retried automatically, and an idle
  machine is released after 20 seconds.
  A job that Modal interrupts is restarted by Modal on the same input; finished experiments are skipped and
  memory building continues from its last saved round, so nothing is paid for twice beyond the interrupted step.
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

APP = "hindsight-lab"
MAX_CONTAINERS = 24
HERE = Path(__file__).parent

app = modal.App(APP, tags={"project": "hindsight"})
vol = modal.Volume.from_name("hindsight-vol", create_if_missing=True, version=2)

# the same library versions as the RunPod machine of 2026-12-10, so results are comparable
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch==2.8.0", "transformers==5.27.0", "numpy==2.1.2", "accelerate==1.16.0",
                         "tokenizers==0.23.3", "safetensors==0.8.0", "huggingface_hub==2.7.0")
         .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_file(HERE / "hindsight_torch.py", "/root/code/hindsight_torch.py")
         .add_local_file(HERE / "hindsight_diag.py", "/root/code/hindsight_diag.py")
         .add_local_file(HERE / "hindsight_lab.py", "/root/code/hindsight_lab.py")
         .add_local_file(HERE / "hindsight_real.py", "/root/code/hindsight_real.py"))


@app.function(image=image, volumes={"/vol": vol}, timeout=1800, memory=4096)
def fetch_model(name: str = "Qwen/Qwen3-4B") -> str:
    """Downloads a public model once into the volume (no graphics card, a few cents)."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(name)
    vol.commit()
    return path


@app.function(image=image, gpu="L40S", volumes={"/vol": vol}, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
              retries=0, scaledown_window=20, cpu=2.0, memory=20480)
def run_job(spec: dict) -> dict:
    """Runs one job in a fresh Python process, copies its output to the volume, stops it at its time limit."""
    job, limit = spec["job"], int(spec["limit_s"])
    vol.reload()                                     # a reused machine must see what other jobs saved meanwhile
    out = Path("/vol/out") / job
    out.mkdir(parents=True, exist_ok=True)
    spec_path = out / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=1))
    # a job may keep its saved lists in its own folder (one per model and pool), so that a list screened for one
    # model is never read by another
    ck = "/vol/ck" + (f"/{spec['ckpt']}" if spec.get("ckpt") else "")
    env = os.environ | {"HINDSIGHT_OUT": str(out), "HINDSIGHT_CKPT": ck, "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
    for key, var in (("model", "HINDSIGHT_MODEL"), ("pool", "HINDSIGHT_POOL"), ("pages", "HINDSIGHT_PAGES")):
        if spec.get(key) is not None:
            env[var] = str(spec[key])
    # the graphics-card maths setting that exact-repeat mode needs. Left out when a job asks for the mode to be
    # off, so that "off" is really off (until 23:16 UTC on 2026-12-10 it was set for every job).
    if spec.get("deterministic", True):
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    started, timed_out = time.time(), False
    proc = subprocess.Popen([sys.executable, "/root/code/hindsight_lab.py", str(spec_path)], cwd="/root/code", env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def stop_at_limit() -> None:
        # the job's own time limit: estimate plus a safety margin, set by the launcher
        nonlocal timed_out
        while proc.poll() is None:
            if time.time() - started > limit:
                timed_out = True
                proc.kill()
                return
            time.sleep(5)

    threading.Thread(target=stop_at_limit, daemon=True).start()
    last_commit = time.time()
    try:
        with open(out / "stdout.txt", "a") as log:
            log.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | limit {limit}s ===\n")
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if time.time() - last_commit > 120:
                    vol.commit()                     # results so far become visible outside this machine
                    last_commit = time.time()
        code = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()                              # interrupted by Modal: stop the work, keep what is saved
        vol.commit()
    done = {"job": job, "exit_code": code, "timed_out": timed_out, "seconds": round(time.time() - started, 1),
            "finished_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    (out / "done.json").write_text(json.dumps(done))
    vol.commit()
    return done


# Why there is a second name for the same job runner. A machine keeps the code it started with, and Modal hands
# waiting jobs to any machine of the function that is still alive. After a new deploy, a waiting job could so land
# on a machine with the previous code (seen 2026-12-10 23:23 UTC: two jobs failed in seconds on code that did not
# know their task). A job sent to a function name that did not exist before can only start on a new machine,
# which has the code of this deploy or a later one. The launcher sends new jobs to the newest name; the older
# names stay so that jobs already waiting on them still run.
@app.function(image=image, gpu="L40S", volumes={"/vol": vol}, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
              retries=0, scaledown_window=20, cpu=2.0, memory=20480)
def run_job_v5(spec: dict) -> dict:
    """The same job runner under a new name (see the note above)."""
    return run_job.local(spec)


@app.function(image=image, gpu="L40S", volumes={"/vol": vol}, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
              retries=0, scaledown_window=20, cpu=2.0, memory=20480)
def run_job_v6(spec: dict) -> dict:
    """The job runner for code deployed from 23:30 UTC on 2026-12-10 (adds the "old_keep_skill" memorising recipe)."""
    return run_job.local(spec)


@app.function(image=image, gpu="L40S", volumes={"/vol": vol}, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
              retries=0, scaledown_window=20, cpu=2.0, memory=20480)
def run_job_v7(spec: dict) -> dict:
    """The job runner for code deployed from 23:35 UTC on 2026-12-10 (real-world training pushes its 8 pages
    through in two halves of 4, after two tune-up jobs ran out of graphics memory)."""
    return run_job.local(spec)


@app.function(image=image, gpu="L40S", volumes={"/vol": vol}, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
              retries=0, scaledown_window=20, cpu=2.0, memory=20480)
def run_job_v8(spec: dict) -> dict:
    """The job runner for code deployed from 23:50 UTC on 2026-12-10 (adds the setting that runs memorising in
    full precision)."""
    return run_job.local(spec)


@app.function(image=image, gpu="L40S", volumes={"/vol": vol}, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
              retries=0, scaledown_window=20, cpu=2.0, memory=20480)
def run_job_v9(spec: dict) -> dict:
    """The job runner for code deployed from 23:56 UTC on 2026-12-10 (adds the task that makes in-between memories
    by mixing two saved states)."""
    return run_job.local(spec)


@app.function(image=image, gpu="L40S", volumes={"/vol": vol}, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
              retries=0, scaledown_window=20, cpu=2.0, memory=20480)
def run_job_v10(spec: dict) -> dict:
    """The job runner for code deployed from 00:00 UTC on 2026-12-11 (adds the long-round recipe that asks the
    after-notes questions only about creatures outside the practice files)."""
    return run_job.local(spec)


@app.function(image=image, gpu="L40S", volumes={"/vol": vol}, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
              retries=0, scaledown_window=20, cpu=2.0, memory=20480)
def run_job_v11(spec: dict) -> dict:
    """The job runner for code deployed on 2026-12-11 for the three-model test (a spec may name its model, pool of
    facts, pages at once and folder; new groups of known things and their matched control)."""
    return run_job.local(spec)


@app.function(image=image, gpu="L40S", volumes={"/vol": vol}, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
              retries=0, scaledown_window=20, cpu=2.0, memory=49152)
def run_job_big_v11(spec: dict) -> dict:
    """The same runner with 48 GB of ordinary memory, for the 8-billion-weight model: its weights take about 31 GB
    in full precision while they are loaded, which does not fit in the 20 GB the other runners reserve."""
    return run_job.local(spec)
