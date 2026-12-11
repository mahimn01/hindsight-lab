"""
Hindsight lab report: reads the results of the Modal round and prints them as plain tables.

WHAT IT DOES
  fetch   copies every result file from the Modal volume "hindsight-vol" into runs_modal/out on this Mac
  show    prints, for the stage(s) named, one line per experiment: how fast the rule was learned, the score at the
          end, the error at the first step, and what the model does afterwards (facts, notes against memory,
          reading). Also checks pairs of identical runs for exact agreement, and lists memory builds and gates.

WHY
  One place that turns the raw result files into numbers that can be read and quoted, with no hand copying.

HOW TO RUN
    .venv/bin/python hindsight_lab_report.py fetch
    .venv/bin/python hindsight_lab_report.py show s0 s0x

WHAT IT CHANGES
  "fetch" downloads files into runs_modal/out (overwriting older copies of the same files). "show" is read-only,
  apart from writing runs_modal/summary_<stages>.json. Nothing on Modal is changed and nothing is paid for.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "runs_modal" / "out"
MODAL = "modal"


def fetch() -> None:
    OUT.parent.mkdir(exist_ok=True)
    subprocess.run([MODAL, "volume", "get", "hindsight-vol", "out", str(OUT.parent), "--force"], check=True)


def results(stages: list[str]) -> list[dict]:
    """Every finished experiment of the named stages, with its job name attached."""
    rows = []
    for job_dir in sorted(OUT.iterdir()):
        if not job_dir.is_dir() or not any(job_dir.name.startswith(s + "_") for s in stages):
            continue
        for p in sorted(job_dir.glob("*.json")):
            if p.name in ("spec.json", "done.json"):
                continue
            rows.append(json.loads(p.read_text()) | {"job": job_dir.name, "id": p.stem})
    return rows


def pct(x: float | None) -> str:
    return "   -  " if x is None else f"{100 * x:5.1f}%"


def parts_text(parts: list) -> str:
    return "+".join(f"{n} {k}" for k, n in parts)


def practice_line(r: dict) -> str:
    t = r["task"]
    first = r["first_step_at_95"]
    step0 = "/".join(f"{x:.2f}" for x in r["part_losses"][0])
    last = r["part_losses"][-10:]
    tail = "/".join(f"{sum(row[i] for row in last) / len(last):.3f}" for i in range(len(r["parts"])))
    end = r["end_new_files"]["answer"] if "end_new_files" in r else r["after"]["rule_on_new_unknown_things"]
    loaded = ",".join(f"{k}={Path(str(v)).stem}" for k, v in (r.get("loaded") or {}).items() if k in t.get("active", []))
    return (f"{r['job'][:22]:22s} {r['id']:30s} seed {r['seed']} | on: {'+'.join(t.get('active', ['B'])):7s} {loaded:24s} | files: {parts_text(r['parts']):18s} | first 95%: "
            f"{str(first) if first is not None else 'never':>5s} | end {pct(end)} after {r['steps_run']:3d} steps | error step 1: {step0} | last 10: {tail}")


def cell_line(name: str, c: dict) -> str:
    mirror = f" | N's known files {pct(c['knownN_files_right'])}" if "knownN_files_right" in c else ""
    return (f"      {name:22s} {'+'.join(c.get('active', [])) if 'active' in c else '':10s} new files {pct(c['new_files_right'])} | known files {pct(c['practice_files'])}{mirror}"
            f" | facts asked plainly {pct(c['bare_recall'])} | after unrelated notes {pct(c['recall_after_unrelated_notes'])}"
            f" | notes vs memory: memory {pct(c['clash_follows_memory'])} notes {pct(c['clash_follows_notes'])} | reading {pct(c['reading'])}"
            + "".join(f" | {k} {pct(v)}" for k, v in c.items() if k.startswith("recall_")))


def show(stages: list[str]) -> None:
    rows = results(stages)
    summary: dict = {"stages": stages, "practice": [], "gates": [], "memory": [], "identical_pairs": []}
    kinds: dict[str, list[dict]] = {}
    for r in rows:
        kinds.setdefault(r["task"]["kind"], []).append(r)

    if kinds.get("gate"):
        print("\n== memories on their own (no practice): in-file memory check, plain recall, reading ==")
        for r in kinds["gate"]:
            g, rec = r["gate"], r["recall"]
            extra = "".join(f" | {k} {pct(v)}" for k, v in r.items() if k.startswith("recall_"))
            probe = f" | partly matching notes: memory given {pct(r['probe']['partly_matching_right'])}" if "probe" in r else ""
            print(f"{r['id']:34s} on: {'+'.join(r['task']['active']):6s} | known files from memory {pct(g['practice_files'])} | memory wins a clash {pct(g['clash_follows_memory'])}"
                  f" | new files {pct(g['test']['answer'])} | facts asked plainly {pct(rec['wording1'])} | after unrelated notes {pct(rec['wording3'])} | reading {pct(r['reading'])}{extra}{probe}")
            summary["gates"].append({"id": r["id"], "active": r["task"]["active"], "practice_files": g["practice_files"], "clash_follows_memory": g["clash_follows_memory"],
                                     "bare_recall": rec["wording1"], "recall_after_notes": rec["wording3"], "reading": r["reading"]}
                                    | {k: v for k, v in r.items() if k.startswith("recall_")})

    for kind in ("memory", "long"):
        for r in kinds.get(kind, []):
            print(f"\n== {kind} build {r['id']} (seed {r['seed']}, {r['seconds']:.0f}s) ==")
            for i, rd in enumerate(r["rounds"], 1):
                rec = rd.get("recall", rd)
                gate = f" | in-file check {pct(rd['gate']['practice_files'])} / {pct(rd['gate']['clash_follows_memory'])}" if "gate" in rd else ""
                print(f"   round {i:2d}: error {rd['loss']:.3f} | plain recall {pct(rec['wording1'])} | after notes {pct(rec['wording3'])} | reading {pct(rec['reading'])}{gate}")
            if "gate" in r and isinstance(r["gate"], dict):
                print(f"   end: known files from memory {pct(r['gate']['practice_files'])} | memory wins a clash {pct(r['gate']['clash_follows_memory'])}")
            summary["memory"].append({"id": r["id"], "seed": r["seed"], "rounds": [rd["loss"] for rd in r["rounds"]],
                                      "end_gate": r.get("gate", {}).get("practice_files") if isinstance(r.get("gate"), dict) else None})

    for r in kinds.get("erase", []):
        last = r["erase_log"][-1]
        print(f"\n== eraser {r['id']} (seed {r['seed']}): erased facts recalled {pct(last['erased']['wording1'])}, kept facts {pct(last['kept']['wording1'])},"
              f" known files from memory after erasing {pct(r['unlearn_before_practice']['practice_files'])}")

    prac = kinds.get("practice", []) + kinds.get("real_practice", [])
    if prac:
        print("\n== practice runs ==")
        for r in prac:
            print(practice_line(r))
            for name, c in (r.get("cells") or {}).items():
                print(cell_line(name, c))
            if "after" in r:
                print("      after:", {k: round(v, 3) for k, v in r["after"].items()})
            end = r["end_new_files"]["answer"] if "end_new_files" in r else r["after"]["rule_on_new_unknown_things"]
            summary["practice"].append({"id": r["id"], "job": r["job"], "seed": r["seed"], "pseed": r.get("pseed", 0), "active": r["task"].get("active", ["B"]),
                                        "parts": r["parts"], "first_step_at_95": r["first_step_at_95"], "end": end, "steps_run": r["steps_run"],
                                        "step1_error_by_part": r["part_losses"][0], "curve": r["curve"], "cells": r.get("cells"), "after": r.get("after")})

    # pairs of runs that should be the same run twice: the same task (same files, settings and loaded add-ons),
    # one of them with "_again" on the end of its name. Matching on the whole task, not the name alone, because
    # different jobs reuse names for different memories.
    def same_task(r: dict) -> str:
        return json.dumps([{k: v for k, v in r["task"].items() if k != "id"}, r.get("loaded"), r["seed"]], sort_keys=True)

    firsts = {(r["id"], same_task(r)): r for r in prac if not r["id"].endswith("_again")}
    for r in prac:
        rid = r["id"]
        if rid.endswith("_again") and (rid[:-6], same_task(r)) in firsts:
            o = firsts[(rid[:-6], same_task(r))]
            gap = max(abs(a - b) for a, b in zip(o["practice_loss"], r["practice_loss"]))
            same = o["practice_loss"] == r["practice_loss"] and o["curve"] == r["curve"]
            print(f"\nIDENTICAL-RUN CHECK {rid[:-6]}: step errors and curve exactly equal: {same} | largest gap in a step error {gap:.2e}"
                  f" | end scores {pct(o['end_new_files']['answer'])} and {pct(r['end_new_files']['answer'])} | machines: {o['machine']} / {r['machine']}")
            summary["identical_pairs"].append({"id": rid[:-6], "jobs": [o["job"], r["job"]], "exactly_equal": same, "largest_gap": gap,
                                               "ends": [o["end_new_files"]["answer"], r["end_new_files"]["answer"]]})

    for r in kinds.get("cells", []):
        print(f"\n== saved practice add-on {r['addon']} under different memories ({r['id']}) ==")
        for name, c in r["cells"].items():
            print(cell_line(name, c))

    for r in kinds.get("real_screen", []):
        print(f"\n== real knowledge, screening ({r['id']}): {r['n_known']} known things {r['known_per_colour']}, {r['n_unknown']} unknown things; deciding label: {r['law']} ==")
        print("   untouched model:", {k: round(v, 3) for k, v in r["untouched_model"].items()})
        print("   untouched model on practice files:", {k: round(v, 3) for k, v in r["untouched_on_practice"].items()})
        summary["real_screen"] = {k: r[k] for k in ("n_known", "n_unknown", "known_per_colour", "law", "untouched_model", "untouched_on_practice")}

    secs = sum(r.get("seconds", 0) for r in rows)
    print(f"\n{len(rows)} finished experiments in stages {stages}; {secs / 60:.1f} minutes of experiment time inside the jobs")
    (HERE / "runs_modal" / f"summary_{'_'.join(stages)}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch()
    else:
        show(sys.argv[2:])
