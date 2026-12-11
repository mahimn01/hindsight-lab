"""
Hindsight, three-model test (2026-12-11): reads the results and applies the rules that were written down before
the test ran (vault note, section "Real-model test", 04:20 and 04:41 UTC).

WHAT IT DOES
  fetch     copies the results of stages n1 and n2, and the saved lists, from the Modal volume to this Mac
  regress   checks that screening Qwen3-4B on colours again reproduced the lists saved on 2026-12-10
  select    step 1: per model and pool, what the model knows, how much of that is stubborn or weak, which pool the
            selection rule picks, and how long a practice step takes. Writes runs_modal/native_plan.json, from
            which hindsight_specs.py builds step 2's job list.
  parity    for each testable model: token counts and answers of the stubborn files and of their matched control
  wave_b    after wave A of step 2 (looks and matched-unknown runs): applies the send rule fixed beforehand and
            writes runs_modal/native_plan_b.json, from which hindsight_specs.py builds wave B (the stubborn runs)
  score     step 2: every run's outcome, which seeds are valid, the gate per model and the combined line.
            Writes runs_modal/native_result.json (the same numbers, for the chart).

WHY
  The question: does knowledge a real model already has block practice the way the implanted memories did in the
  made-up world, when that knowledge is as stubborn as those memories were? The verdict must come from rules fixed
  in advance, applied by code, not from reading the numbers and deciding afterwards.

HOW TO RUN
    .venv/bin/python hindsight_native.py fetch        (needs the Modal command-line tool; reads only)
    .venv/bin/python hindsight_native.py regress | select | parity <tokenizer folder> | wave_b | score

WHAT IT CHANGES
  "fetch" downloads files into runs_modal/. "select" writes runs_modal/native_plan.json, "wave_b" writes
  runs_modal/native_plan_b.json, "score" writes runs_modal/native_result.json. Everything else only reads. Nothing is sent to Modal and nothing is paid for.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
RUNS = HERE / "runs_modal"
OUT = RUNS / "out"
MODAL = "modal"
MODELS = {"qwen3-4b": "Qwen3-4B (chat-trained)", "qwen3-4b-base": "Qwen3-4B-Base (before chat training)", "qwen3-8b": "Qwen3-8B (chat-trained, larger)"}
POOLS = ("countries", "colours")
SEEDS = (1, 2, 4, 9)
LABEL = {1: "crate", 2: "shelf", 4: "tag", 9: "month"}


def read(path: Path) -> dict | None:
    """One JSON file, or None if it is missing or not whole (a file copied while being written arrives as zeros)."""
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except ValueError:
        return None


def task(job: str, name: str) -> dict | None:
    return read(OUT / job / f"{name}.json")


def lists(tag: str, pool: str) -> tuple[dict | None, dict | None]:
    d = RUNS / "native" / tag / pool / "real"
    return read(d / "screen.json"), read(d / "survival.json")


def pct(x: float | None) -> str:
    return "  - " if x is None else f"{100 * x:3.0f}%"


# ------------------------------------------------------------------------------------------------------- fetch
def fetch() -> None:
    """Copies every n1/n2 job folder named in the ledger, and the per-model lists, and checks every file parses."""
    jobs = [j for j, r in json.loads((RUNS / "ledger.json").read_text())["jobs"].items() if r["stage"] in ("n1", "n2a", "n2b")]
    for attempt in range(3):
        for job in jobs:
            subprocess.run([MODAL, "volume", "get", "hindsight-vol", f"out/{job}", str(OUT), "--force"], check=False, capture_output=True)
        subprocess.run([MODAL, "volume", "get", "hindsight-vol", "ck/native", str(RUNS), "--force"], check=False, capture_output=True)
        files = [p for job in jobs for p in (OUT / job).glob("*.json")] + list((RUNS / "native").rglob("*.json"))
        bad = [p for p in files if read(p) is None]
        print(f"fetched {len(jobs)} job folders, {len(files)} JSON files, {len(bad)} not whole")
        if not bad:
            return
        time.sleep(5)
    raise SystemExit(f"still not whole after three fetches: {bad}")


# ----------------------------------------------------------------------------------------------------- regress
def regress() -> bool:
    """The written check: screening Qwen3-4B on colours with today's code must reproduce the lists saved on
    2026-12-10 (per-thing shares within 0.02; 92 known and 31 unknown, a thing may change list only if its share
    lies within 0.02 of its threshold; mean survival 0.28). Prints what it compared and returns pass or fail."""
    old_s, old_v = read(RUNS / "ck_real" / "screen.json"), read(RUNS / "ck_real" / "survival.json")
    new_s, new_v = lists("qwen3-4b", "colours")
    if not (old_s and old_v and new_s and new_v):
        print("regress: a file is missing (fetch first)")
        return False
    old_rows, new_rows = {r["thing"]: r for r in old_s["rows"]}, {r["thing"]: r for r in new_s["rows"]}
    key = lambda r: r["share_usual"] if r["usual"] else r["share_top"]
    gaps = {t: abs(key(old_rows[t]) - key(new_rows[t])) for t in old_rows if t in new_rows}
    flips = sorted({t for t, _ in old_s["known"]} ^ {t for t, _ in new_s["known"]}) + sorted(set(old_s["unknown"]) ^ set(new_s["unknown"]))
    near = lambda t: abs(key(old_rows[t]) - (0.8 if old_rows[t]["usual"] else 0.5)) <= 0.02
    surv_gap = {t: abs(old_v["share"][t] - new_v["share"].get(t, -1)) for t in old_v["share"]}
    mean_old, mean_new = (sum(v["share"].values()) / len(v["share"]) for v in (old_v, new_v))
    print("== regression check: Qwen3-4B, colours, screened again with today's code against the lists of 2026-12-10 ==")
    print(f"   candidates compared: {len(gaps)} of {len(old_rows)} (new file has {len(new_rows)}) | largest change in a screening share: {max(gaps.values()):.6f}")
    print(f"   known things: {len(old_s['known'])} then, {len(new_s['known'])} now | unknown things: {len(old_s['unknown'])} then, {len(new_s['unknown'])} now | things that changed list: {flips or 'none'}")
    print(f"   survival: {len(old_v['share'])} things then, {len(new_v['share'])} now | things whose count changed: {sum(g > 1e-9 for g in surv_gap.values())}"
          f" (largest change {max(surv_gap.values()):.2f}) | mean {mean_old:.4f} then, {mean_new:.4f} now")
    # the counts must be 92 and 31, unless a thing changed list and every such thing sits within 0.02 of its threshold
    counts_ok = (len(new_s["known"]), len(new_s["unknown"])) == (92, 31) or (bool(flips) and all(near(t) for t in flips))
    ok = (len(gaps) == len(old_rows) == len(new_rows) and max(gaps.values()) <= 0.02 and all(near(t) for t in flips)
          and counts_ok and round(mean_new, 2) == 0.28)
    print(f"   written bar: shares within 0.02, 92 known and 31 unknown (list changes only within 0.02 of a threshold), mean survival 0.28 -> {'PASS' if ok else 'FAIL'}")
    return ok


# ------------------------------------------------------------------------------------------------------ select
def usable(scr: dict, surv: dict) -> dict:
    """The selection rule, as in hindsight_real.usable (kept in step with it; the jobs also print their own count)."""
    usual = {thing: a for thing, a in scr["known"] if a not in thing}
    draws = surv["draws"]
    stub = sorted(t for t, v in surv["share"].items() if round(v * draws) >= draws - 1)
    weak = sorted(t for t, v in surv["share"].items() if round(v * draws) <= draws // 2)
    per = lambda things: {a: sum(usual[t] == a for t in things) for a in sorted({usual[t] for t in things})}
    n_unknown = len(scr["unknown"])
    practice, test = (n_unknown + 1) // 2, n_unknown // 2
    return {"n_known": len(usual), "n_unknown": n_unknown, "unknown_for_practice": practice, "unknown_for_test": test,
            "n_stub": len(stub), "stub_per_answer": per(stub), "n_weak": len(weak), "weak_per_answer": per(weak),
            "usable": len(stub) >= 12 and len(per(stub)) >= 4 and practice >= 12 and test >= 12, "weak_arm": len(weak) >= 12 and len(per(weak)) >= 4,
            "stub": stub, "weak": weak}


def old_4b_times() -> tuple[float, float]:
    """Seconds per practice step and per look at 100 files for the 4B models, from the real-knowledge runs of
    2026-12-10/11 on the same card (stage s4b): a least-squares fit of run time on steps and looks."""
    rows = []
    for p in sorted(OUT.glob("s4b_seed*_untouched/real_*.json")):
        r = read(p)
        if r and "curve" in r and r["task"]["parts"] in ([["known", 8]], [["unknown", 8]], [["known_hi", 8]], [["known_lo", 8]]):
            rows.append((r["steps_run"], len(r["curve"]), r["seconds"]))
    # seconds = a * steps + b * looks + c * 1 (the end-of-run read-outs); solved by the normal equations
    import numpy as np
    x = np.array([[s, k, 1.0] for s, k, _ in rows])
    y = np.array([t for _, _, t in rows])
    (a, b, c), *_ = np.linalg.lstsq(x, y, rcond=None)
    print(f"   4B timing from {len(rows)} earlier runs: {a:.2f} s per step, {b:.2f} s per look at 100 files, {c:.0f} s for the read-outs at the end"
          f" (largest miss of the fit {max(abs(x @ np.array([a, b, c]) - y)):.0f} s)")
    return float(a), float(b)


def select() -> None:
    led = json.loads((RUNS / "ledger.json").read_text())["jobs"]
    plan = {"written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "models": {}}
    table = {}
    print("== Step 1: what each model knows, and how much of it survives a page of unrelated notes ==")
    print("   known = usual answer gets 80% or more when asked plainly | stubborn = survives on 19 or 20 of 20 pages | weak = on 10 or fewer")
    for tag, name in MODELS.items():
        for pool in POOLS:
            scr, surv = lists(tag, pool)
            if scr is None:
                print(f"   {name:38s} {pool:9s}: no screening file")
                continue
            if surv is None or not surv.get("share"):
                print(f"   {name:38s} {pool:9s}: {len(scr['known'])} known, {len(scr['unknown'])} unknown; no survival count")
                table[(tag, pool)] = {"n_known": len(scr["known"]), "n_unknown": len(scr["unknown"]), "n_stub": 0, "n_weak": 0, "usable": False, "weak_arm": False}
                continue
            u = usable(scr, surv)
            vals = list(surv["share"].values())
            part = lambda key, things: sum(surv[key][t] for t in things) / len(things) if things else None
            u |= {"mean_survival": sum(vals) / len(vals), "at_20_of_20": sum(round(v * 20) == 20 for v in vals), "at_19_of_20": sum(round(v * 20) == 19 for v in vals),
                  "contradicted_keeps_all": part("contra_keeps", list(surv["share"])), "contradicted_follows_all": part("contra_follows", list(surv["share"])),
                  "contradicted_keeps_stub": part("contra_keeps", u["stub"]), "contradicted_follows_stub": part("contra_follows", u["stub"])}
            table[(tag, pool)] = u
            print(f"   {name:38s} {pool:9s}: known {u['n_known']:3d} | unknown {u['n_unknown']:3d} | survives on average {pct(u['mean_survival'])}"
                  f" | stubborn {u['n_stub']:3d} over {len(u['stub_per_answer'])} answers | weak {u['n_weak']:3d} over {len(u['weak_per_answer'])}"
                  f" | usable: {'YES' if u['usable'] else 'no '} | when a note contradicts: all keep {pct(u['contradicted_keeps_all'])},"
                  f" stubborn keep {pct(u['contradicted_keeps_stub'])} / follow the note {pct(u['contradicted_follows_stub'])}")
    print("\n== Selection (written rule: countries if usable, otherwise colours if usable, otherwise not testable) ==")
    step_4b, look_4b = old_4b_times()
    for tag, name in MODELS.items():
        pool = next((p for p in POOLS if table.get((tag, p), {}).get("usable")), None)
        row = {"pool": pool, "selection": table.get((tag, pool)) if pool else None}
        # time of this model's step-1 jobs: the job's seconds minus its tasks' seconds is the start-up and model load
        loads = []
        for p in POOLS:
            job = f"n1_{tag}_{p}"
            parts = [task(job, t) for t in ("screen", "survival", "probe")]
            if job in led and "seconds" in led[job]:
                loads.append(led[job]["seconds"] - sum(x["seconds"] for x in parts if x))
        row["load_s"] = round(max(loads), 0) if loads else None
        probe = task(f"n1_{tag}_countries", "probe")
        if probe:
            # the largest number of pages at once whose peak stayed at or under 90% of the card's memory
            fits = [r for r in probe["rows"] if r["ok"] and r["peak_gpu_gb"] <= 0.9 * probe["gpu_total_gb"]]
            best = max(fits, key=lambda r: r["pages_at_once"])
            row |= {"pages": best["pages_at_once"], "step_s": best["seconds_per_step"], "look_s": probe["seconds_per_look"], "probe": probe["rows"], "gpu_total_gb": probe["gpu_total_gb"]}
        else:
            # countries pages are about 9% longer than colours pages (336 against 310 tokens at the longest)
            scale = 1.09 if pool == "countries" else 1.0
            row |= {"pages": 4, "step_s": step_4b * scale, "look_s": look_4b * scale}
        # two jobs per model, two seeds each: every job then takes about half an hour instead of an hour
        row["seed_groups"] = [[1, 2], [4, 9]]
        plan["models"][tag] = row
        print(f"   {name:38s}: {('uses ' + pool) if pool else 'NOT TESTABLE (no pool has 12 stubborn things over 4 answers with 12 + 12 unknown things)'}"
              f" | start-up and load {row['load_s']} s | {row['pages']} page(s) at once | {row['step_s']:.2f} s per step | {row['look_s']:.2f} s per look"
              + (f" | weak arm possible: {row['selection']['weak_arm']}" if pool else ""))
        if probe:
            print("      probe:", " | ".join(f"{r['pages_at_once']} at once: " + (f"{r['seconds_per_step']:.2f} s/step, peak {r['peak_gpu_gb']} of {probe['gpu_total_gb']} GB" if r["ok"] else "out of memory") for r in probe["rows"]))
    # prediction 1, written before the test: the base model has more stubborn things than the chat model of the same size
    for pool in POOLS:
        a, b = table.get(("qwen3-4b-base", pool)), table.get(("qwen3-4b", pool))
        if a and b:
            print(f"   prediction 1 on {pool}: base {a['n_stub']} stubborn things, chat {b['n_stub']} -> {'holds' if a['n_stub'] > b['n_stub'] else 'does not hold'}")
    testable = [t for t, r in plan["models"].items() if r["pool"]]
    print(f"\n   testable models: {len(testable)} of {len(MODELS)}: {testable or 'none (the written rule says: stop here and report that)'}")
    plan["table"] = {f"{t}|{p}": {k: v for k, v in u.items() if k not in ("stub", "weak")} for (t, p), u in table.items()}
    (RUNS / "native_plan.json").write_text(json.dumps(plan, indent=1))
    print(f"   written: {RUNS / 'native_plan.json'}")


# ------------------------------------------------------------------------------------------------------ parity
def parity(tokenizer_dir: str) -> None:
    """Rule parity from the real lists: stubborn files and their matched control, seed by seed. Needs a folder that
    holds the Qwen tokenizer. Builds the same files the jobs will build; nothing is run on a model."""
    import importlib
    import os
    from collections import Counter

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    plan = read(RUNS / "native_plan.json")
    print("== Rule parity: the stubborn files and their matched control, from the real lists ==")
    for tag, m in plan["models"].items():
        if not m["pool"]:
            continue
        os.environ["HINDSIGHT_POOL"] = m["pool"]
        import hindsight_real as hr
        hr = importlib.reload(hr)                     # the pool is read when the module is loaded
        scr, surv = lists(tag, m["pool"])
        head = len(tok.encode(hr.RHEADER))
        print(f"   {MODELS[tag]} on {m['pool']}:")
        for seed in SEEDS:
            w = hr.RealWorld(seed, scr, surv=surv)
            sizes = {k: [head + len(tok.encode(c["body"])) for c in getattr(w, k)] for k in ("known_stub", "unknown_stub")}
            same = [a["answer"] for a in w.known_stub] == [b["answer"] for b in w.unknown_stub]
            ans = Counter(hr.COLOURS[c["answer"]] for c in w.known_stub)
            print(f"      seed {seed} ({LABEL[seed]} decides): stubborn files {sum(sizes['known_stub']) / 600:.1f} tokens ({min(sizes['known_stub'])}-{max(sizes['known_stub'])})"
                  f" | matched control {sum(sizes['unknown_stub']) / 600:.1f} ({min(sizes['unknown_stub'])}-{max(sizes['unknown_stub'])})"
                  f" | same answer file by file: {same} | things: {len({c['thing'] for c in w.known_stub})} stubborn, {len({c['thing'] for c in w.unknown_stub})} unknown"
                  f" | answers: {dict(sorted(ans.items()))}")


# ------------------------------------------------------------------------------------------------------ wave_b
def found(tag: str, name: str) -> dict | None:
    """One task result of step 2 for a model, wherever it ran (wave A or wave B, either job of the wave)."""
    for job_dir in sorted(OUT.glob(f"n2[ab]_{tag}_*")):
        r = read(job_dir / f"{name}.json")
        if r:
            return r
    return None


def wave_b() -> None:
    """The send rule for wave B, written in the vault before wave A ran: a model's stubborn runs are sent only if
    wave A shows at least 3 seeds valid by the fresh-page rule and at least 3 matched-unknown runs on valid seeds
    learned. Otherwise the model is VOID by the written gate and nothing more is run for it. Nothing else from
    wave A decides anything. Wave B's times come from wave A's measured seconds per step and per look."""
    plan = read(RUNS / "native_plan.json")
    out = {"written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "models": {}}
    print("== Wave A of step 2: the look of every seed and the matched-unknown runs ==")
    for tag, m in plan["models"].items():
        if not m["pool"]:
            continue
        valid, learned, rows, steps_s, looks_s = [], [], [], [], []
        for seed in SEEDS:
            look, run = found(tag, f"look_seed{seed}"), found(tag, f"matched_unknown_seed{seed}_p0")
            if look is None or run is None:
                raise SystemExit(f"{tag} seed {seed}: wave A is not complete (fetch first)")
            g = look["groups"]["stub"]
            fresh = g["new_pages"]["share"]
            ok = fresh >= 0.95
            if ok:
                valid.append(seed)
            text = (f"      seed {seed} ({LABEL[seed]} decides): fresh pages {100 * fresh:.1f}% of {g['new_pages']['pages']} -> {'valid' if ok else 'VOID'}"
                    f" | untouched model: rule on new things {pct(look['rule_on_new_unknown_things'])} (curve files {pct(look['curve_files_right'])}),"
                    f" stubborn files right {pct(g['held_out_known']['answer'])} (error {g['held_out_known']['loss']:.2f}), matched files right {pct(g['held_out_unknown']['answer'])},"
                    f" clash files: notes {pct(g['clash_follows_notes'])} / usual answer {pct(g['clash_follows_usual'])}")
            if "skipped" in run:
                text += " | matched unknown: not run (seed void)"
            else:
                c = classify(run, look)
                if ok and c["kind"] == "learned":
                    learned.append(seed)
                steps_s.append(run["seconds_per_step"])
                looks_s.append(run["seconds_per_look"])
                text += (f" | matched unknown: " + (f"reached 95% at step {c['first']}" if c["first"] is not None else f"never ({100 * c['end']:.0f}% at the end, {c['kind']})")
                         + f" [first-step error {c['step1_error']:.2f}; {run['steps_run']} steps in {run['seconds']:.0f} s]")
            rows.append(text)
        send = len(valid) >= 3 and len(learned) >= 3
        print(f"   {MODELS[tag]} on {m['pool']}: valid seeds {valid} | matched-unknown runs that learned {learned} -> {'SEND wave B' if send else 'VOID by the written gate: nothing more is run for this model'}")
        print("\n".join(rows))
        row = {"send": send, "pool": m["pool"], "pages": m["pages"], "load_s": m["load_s"], "valid_seeds": valid, "learned_seeds": learned,
               "weak_arm": bool(m["selection"]["weak_arm"]), "seed_groups": [valid[:2], valid[2:]]}
        if steps_s:
            # the slowest step and look measured in wave A, so that wave B's time limits are not set too tight
            row |= {"step_s": max(steps_s), "look_s": max(looks_s)}
            print(f"      measured in wave A: {min(steps_s):.2f}-{max(steps_s):.2f} s per step, {min(looks_s):.2f}-{max(looks_s):.2f} s per look at 100 files"
                  f" (step 1's figures: {m['step_s']:.2f} and {m['look_s']:.2f})")
        out["models"][tag] = row
    (RUNS / "native_plan_b.json").write_text(json.dumps(out, indent=1))
    print(f"   written: {RUNS / 'native_plan_b.json'}")


# ------------------------------------------------------------------------------------------------------- score
def classify(run: dict, look: dict) -> dict:
    """One practice run by the written definitions. learns = reached 95% on the 100 curve files during the run.
    blocked = never reached it and ended at or below the larger of 30% and (before-practice score + 15 points),
    both counted on the seed's 300 test files. stuck = neither."""
    first, end, before = run["first_step_at_95"], run["after"]["rule_on_new_unknown_things"], look["rule_on_new_unknown_things"]
    bar = max(0.30, before + 0.15)
    kind = "learned" if first is not None else ("blocked" if end <= bar else "stuck")
    return {"first": first, "end": end, "before": before, "blocked_bar": bar, "kind": kind, "steps_run": run["steps_run"], "step1_error": run["part_losses"][0][0],
            "curve": run["curve"]}


def label(run: dict, look: dict, group: str, files: str) -> str:
    """The label of a blocked run. "already answered": at least 90% of held-out files of the practised kind right
    before practice. Otherwise "dug out": at least 90% of them right at the end and the group's clash files
    following the usual answer at least 80% of the time. Otherwise "other"."""
    before = look["groups"][group][f"held_out_{files}"]["answer"]
    after = run["groups_after"][group]
    if before >= 0.90:
        return "already answered"
    if after[f"held_out_{files}"]["answer"] >= 0.90 and after["clash_follows_usual"] >= 0.80:
        return "dug out"
    return "other"


def score() -> None:
    plan = read(RUNS / "native_plan.json")
    result = {"models": {}, "table": plan["table"]}
    verdicts = {}
    print("== Step 2: practice on stubborn things, on their matched control, and on weak things ==")
    print("   each run: step at which it first reached 95% on new files, or never(score at the end) | [practice error at the first step]")
    for tag, m in plan["models"].items():
        if not m["pool"]:
            verdicts[tag] = "NOT TESTABLE"
            result["models"][tag] = {"verdict": "NOT TESTABLE"}
            print(f"\n   {MODELS[tag]}: NOT TESTABLE (step 1 found no usable pool); nothing was run")
            continue
        find = lambda name, tag=tag: found(tag, name)
        rows, seeds = [], {}
        print(f"\n   {MODELS[tag]} on {m['pool']} ({m['selection']['n_stub']} stubborn things over {len(m['selection']['stub_per_answer'])} answers):")
        for seed in SEEDS:
            look = find(f"look_seed{seed}")
            if look is None:
                print(f"      seed {seed}: look not finished")
                continue
            fresh = look["groups"]["stub"]["new_pages"]["share"]
            # void if the stubborn group is under 95% on fresh pages (rule of 04:20), or if the untouched model is
            # already at 95% on the curve files, so that there is nothing left to learn (added 04:47, before step 2).
            # Both readings are kept: if the added condition ever applies, the gate is printed with and without it.
            valid_0420 = fresh >= 0.95
            valid = valid_0420 and look["curve_files_right"] < 0.95
            g = look["groups"]["stub"]
            seeds[seed] = {"valid": valid, "valid_0420": valid_0420, "fresh_pages": fresh, "fresh_pages_n": look["groups"]["stub"]["new_pages"]["pages"],
                           "before_rule": look["rule_on_new_unknown_things"], "before_curve_files": look["curve_files_right"], "before_stub_files": g["held_out_known"]["answer"],
                           "before_matched_files": g["held_out_unknown"]["answer"], "before_clash_usual": g["clash_follows_usual"], "tokens": g["tokens_per_file"],
                           "before_weak_files": look["groups"].get("weak", {}).get("held_out_known", {}).get("answer")}
            cells = []
            for arm, group, files, ps in (("stubborn", "stub", "known", (0, 1)), ("matched_unknown", "stub", "unknown", (0,)), ("weak", "weak", "known", (0,))):
                for p in ps:
                    run = find(f"{arm}_seed{seed}_p{p}")
                    if run is None or "skipped" in run:
                        cells.append(f"{arm} p{p}: {'not run (seed void)' if run else 'not there'}")
                        continue
                    c = classify(run, look) | {"arm": arm, "seed": seed, "p": p, "valid_seed": valid, "valid_seed_0420": valid_0420}
                    if c["kind"] == "blocked":
                        c["label"] = label(run, look, group, files)
                    a, ga = run["after"], run["groups_after"][group]
                    c |= {"after_files_right": ga[f"held_out_{files}"]["answer"], "after_clash_usual": ga["clash_follows_usual"], "after_clash_notes": ga["clash_follows_notes"],
                          "after_amid_notes_stub": a.get("amid_unrelated_notes_stub_group"), "after_reads": a.get("reads_a_note_naming_the_item"),
                          "after_plain": a["knows_usual_colours_no_notes"], "seconds": run["seconds"], "seconds_per_step": run.get("seconds_per_step")}
                    rows.append(c)
                    cells.append(f"{arm} p{p}: " + (f"{c['first']}" if c["first"] is not None else f"never({100 * c['end']:.0f}%, {c['kind']}" + (f", {c['label']}" if "label" in c else "") + ")")
                                 + f" [{c['step1_error']:.2f}]")
            print(f"      seed {seed} ({LABEL[seed]} decides): fresh pages {100 * fresh:.1f}% -> {'valid' if valid else 'VOID'} | before practice: rule on new things {pct(look['rule_on_new_unknown_things'])},"
                  f" stubborn files right {pct(g['held_out_known']['answer'])}, matched files right {pct(g['held_out_unknown']['answer'])}")
            print("         " + " | ".join(cells))
        def gate(key: str) -> dict:
            """The gate as written at 04:20. PASS = at least 6 of 8 stubborn runs blocked (with a void seed: at
            least 75% of the valid runs) and at least 3 matched-unknown runs learn; VOID = fewer than 3 unknown
            runs learn, or fewer than 3 valid seeds; FAIL = fewer stubborn runs blocked while the unknown runs
            learn. `key` names which reading of "valid seed" is used."""
            ok = [s for s, v in seeds.items() if v[key]]
            st = [r for r in rows if r["arm"] == "stubborn" and r["seed"] in ok]
            un = [r for r in rows if r["arm"] == "matched_unknown" and r["seed"] in ok]
            blocked, learn = sum(r["kind"] == "blocked" for r in st), sum(r["kind"] == "learned" for r in un)
            if len(seeds) < len(SEEDS) or len(un) < len(ok):
                v = "NOT FINISHED"
            elif len(ok) < 3 or learn < 3:
                v = "VOID"
            elif len(st) < 2 * len(ok):
                v = "NOT FINISHED"
            elif blocked >= 6 if len(ok) == 4 else blocked >= 0.75 * len(st):
                v = "PASS"
            else:
                v = "FAIL"
            return {"verdict": v, "valid_seeds": ok, "stub": st, "unk": un, "n_blocked": blocked, "n_learn": learn}

        g_main, g_0420 = gate("valid"), gate("valid_0420")
        valid_seeds, stub, unk, n_blocked, n_learn, verdict = (g_main[k] for k in ("valid_seeds", "stub", "unk", "n_blocked", "n_learn", "verdict"))
        weak = [r for r in rows if r["arm"] == "weak" and r["valid_seed"]]
        if g_main["valid_seeds"] != g_0420["valid_seeds"]:
            print(f"      NOTE: the condition added at 04:47 (untouched model already at 95%) applies to seeds {sorted(set(g_0420['valid_seeds']) - set(g_main['valid_seeds']))}."
                  f" Gate without it: {g_0420['verdict']} (blocked {g_0420['n_blocked']} of {len(g_0420['stub'])}, unknown learned {g_0420['n_learn']} of {len(g_0420['unk'])})")
        pooled = sum(v["fresh_pages"] * v["fresh_pages_n"] for v in seeds.values()) / max(1, sum(v["fresh_pages_n"] for v in seeds.values()))
        verdicts[tag] = verdict
        labels = {k: sum(r.get("label") == k for r in stub) for k in ("already answered", "dug out", "other")}
        print(f"      -> valid seeds {len(valid_seeds)} of {len(seeds)} (fresh pages pooled over the seeds: {100 * pooled:.1f}%) | stubborn runs blocked {n_blocked} of {len(stub)}"
              f" (learned {sum(r['kind'] == 'learned' for r in stub)}, stuck {sum(r['kind'] == 'stuck' for r in stub)}; blocked runs: {labels})"
              f" | matched unknown learned {n_learn} of {len(unk)} | weak learned {sum(r['kind'] == 'learned' for r in weak)} of {len(weak)}"
              f" | GATE: {verdict}")
        result["models"][tag] = {"pool": m["pool"], "verdict": verdict, "verdict_without_added_condition": g_0420["verdict"], "fresh_pages_pooled": pooled, "seeds": seeds, "runs": rows, "n_blocked": n_blocked, "n_stubborn_runs": len(stub),
                                 "n_unknown_learned": n_learn, "n_unknown_runs": len(unk), "n_weak_learned": sum(r["kind"] == "learned" for r in weak), "n_weak_runs": len(weak),
                                 "labels": labels, "selection": {k: v for k, v in m["selection"].items() if k not in ("stub", "weak")}}
    # the three models in one line, as written
    n_pass, n_fail = sum(v == "PASS" for v in verdicts.values()), sum(v == "FAIL" for v in verdicts.values())
    if "NOT FINISHED" in verdicts.values():
        line = "not finished"
    elif n_pass >= 2:
        line = "SUPPORTED in real models (at least 2 models pass)"
    elif n_pass == 1:
        line = "BOUNDARY (exactly 1 model passes: " + next(MODELS[t] for t, v in verdicts.items() if v == "PASS") + ")"
    elif n_fail >= 2:
        line = "NOT SUPPORTED (no model passes and at least 2 fail)"
    else:
        line = "NOT DECIDABLE (anything else)"
    print(f"\n== Verdicts: " + " | ".join(f"{MODELS[t]}: {v}" for t, v in verdicts.items()) + f" ==\n== Combined, by the written rule: {line} ==")
    result |= {"verdicts": verdicts, "combined": line}
    (RUNS / "native_result.json").write_text(json.dumps(result, indent=1))
    print(f"   written: {RUNS / 'native_result.json'}")


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "parity":
        parity(sys.argv[2])
    elif cmd == "regress":
        raise SystemExit(0 if regress() else 1)
    else:
        {"fetch": fetch, "select": select, "wave_b": wave_b, "score": score}[cmd]()


if __name__ == "__main__":
    main()
