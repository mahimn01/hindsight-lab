"""
Essay data: the numbers and curves behind the write-up, taken straight from the saved run records.

WHAT IT DOES
  python3 essay_data.py
      Reads runs_modal/native_result.json (the three-model test, as scored by hindsight_native.py), the toy-world
      runs of the main table and of the plain-facts memories (runs_modal/out/s2_seed*, s2mem_seed*), the earlier
      colours round (runs_modal/out/s4b_seed*_untouched), and runs_modal/ledger.json, and writes:
        results/essay_data.json    every practice run with its learning curve, in the small form the charts use
        results/essay_counts.txt   every count the write-up states, one per line, with the field it came from
  python essay_data.py example        (needs torch, because hindsight_real.py imports it)
      Rebuilds the first practice file of seed 1 for Qwen3-4B and its matched control, exactly as the jobs built
      them, and writes results/example_case.json. This is the case file shown in the write-up.

WHY
  So that no number in the write-up is typed by hand. The charts in the essay embed results/essay_data.json, and
  each sentence with a count can be checked against results/essay_counts.txt.

HOW TO RUN
  python3 essay_data.py             plain Python, nothing to install
  python essay_data.py example      only to rebuild the example case file

WHAT IT CHANGES
  Writes the three files named above. Read-only otherwise: nothing is sent anywhere and nothing is paid for.
"""
import json
import os
import re
import sys
from pathlib import Path

from hindsight_native import LABEL, MODELS, RUNS, lists
from hindsight_table import SEEDS as TOY_SEEDS, load, outcome, read, states

HERE = Path(__file__).parent
RESULTS = HERE / "results"
ARM = {"stubborn": "holds", "matched_unknown": "control", "weak": "weak"}
# dollars per job-second: the same figure as RATE in hindsight_launch.py (not imported, because that file needs
# the Modal package). A job that was counted at another rate carries its own in the ledger.
RATE = 2.30 / 3600


def pct(x: float) -> float:
    """A share as a percentage with one decimal."""
    return round(100 * x, 1)


def tally(rows: list[dict], kind: str) -> int:
    """How many of these runs ended as `kind` (learned, blocked or stuck)."""
    return sum(r["kind"] == kind for r in rows)


def span(values: list[float]) -> str:
    """The lowest and the highest of some percentages, as "x% to y%"."""
    return f"{min(values)}% to {max(values)}%"


def curve_points(curve: dict[str, float], start: float | None = None) -> list[list[float]]:
    """A saved curve (step -> share) as [step, percent] pairs in step order. `start` is the untouched model's
    score on the same files, shown as step 0 (the practice add-on starts at zero, so it changes nothing yet)."""
    points = [[int(k), pct(v)] for k, v in sorted(curve.items(), key=lambda kv: int(kv[0]))]
    return ([[0, pct(start)]] if start is not None else []) + points


def real_models(result: dict) -> list[dict]:
    """The three-model test: per model the verdict and counts, per seed the untouched read-outs and every run."""
    out = []
    for tag, name in MODELS.items():
        m = result["models"][tag]
        seeds = []
        for s, v in sorted(m["seeds"].items(), key=lambda kv: int(kv[0])):
            runs = []
            for r in m["runs"]:
                if r["seed"] != int(s):
                    continue
                points = curve_points(r["curve"], v["before_curve_files"])
                runs.append({"arm": ARM[r["arm"]], "p": r["p"], "kind": r["kind"], "label": r.get("label"), "first": r["first"],
                             "end": pct(r["end"]), "peak": max(p[1] for p in points[1:]), "steps": r["steps_run"],
                             "clash_usual": pct(r["after_clash_usual"]), "clash_notes": pct(r["after_clash_notes"]), "curve": points})
            seeds.append({"seed": int(s), "label": LABEL[int(s)], "before_rule": pct(v["before_rule"]), "before_curve": pct(v["before_curve_files"]),
                          "before_holds_files": pct(v["before_stub_files"]), "before_clash_usual": pct(v["before_clash_usual"]), "runs": runs})
        sel = m["selection"]
        out.append({"tag": tag, "name": name.split(" (")[0], "note": name.split(" (")[1].rstrip(")"), "verdict": m["verdict"],
                    "blocked": m["n_blocked"], "holds_runs": m["n_stubborn_runs"], "control_learned": m["n_unknown_learned"],
                    "control_runs": m["n_unknown_runs"], "weak_learned": m["n_weak_learned"], "weak_runs": m["n_weak_runs"],
                    "things": sel["n_stub"], "answers": len(sel["stub_per_answer"]),
                    "keeps_when_contradicted": pct(sel["contradicted_keeps_stub"]), "follows_note_when_contradicted": pct(sel["contradicted_follows_stub"]),
                    "seeds": seeds})
    return out


def toy_runs(raw: dict) -> list[dict]:
    """The toy world's main table: beside each of two implanted memories (A and N), two practice runs on files
    the memory already answers ("holds") and two on the other memory's files (the control), for five seeds."""
    rows = []
    for seed in TOY_SEEDS:
        for mem, other in (("A", "N"), ("N", "A")):
            for arm, name in (("holds", f"{mem}18_knows_its_files"), ("control", f"{mem}18_on_{other}s_files")):
                for p in (0, 1):
                    r = raw[(seed, f"{name}_p{p}")]
                    o = outcome(r)
                    rows.append({"seed": seed, "memory": mem, "arm": arm, "p": p, "kind": o["kind"], "first": o["first"], "end": pct(o["end"]),
                                 "steps": o["steps_run"], "step1_error": round(o["step1_error"], 2), "curve": curve_points(r["curve"])})
    return rows


def plain_memories(raw: dict) -> dict:
    """The toy world's second table: memories that had only memorised the plain facts (the state after round 14,
    before the four rounds that taught them to keep answering with unrelated notes on the page). Three practice
    runs beside each memory on its own files and one control run, for five seeds. Also how often each kind of
    memory still gives its own facts after unrelated notes: round 14 here, round 18 in the main table."""
    holds, ctrl, notes14, notes18 = [], [], [], []
    for seed in TOY_SEEDS:
        st = states(seed)
        for mem, other in (("A", "N"), ("N", "A")):
            holds += [{"seed": seed} | outcome(raw[(seed, f"{mem}14_knows_its_files_p{p}")]) for p in (0, 1, 2)]
            ctrl.append(outcome(raw[(seed, f"{mem}14_on_{other}s_files_p0")]))
            notes14.append(pct(st[mem][14]["after_notes"]))
            notes18.append(pct(st[mem][18]["after_notes"]))
    return {"holds": holds, "ctrl": ctrl, "notes14": notes14, "notes18": notes18}


def colours_round() -> list[dict]:
    """The earlier round on real knowledge: untouched Qwen3-4B practising on things whose usual colour it knows,
    two runs for each of the four deciding labels. Classes as everywhere else: learned = reached 95% during the
    run, blocked = never did and ended at 30% or less, stuck = neither."""
    rows = []
    for seed in LABEL:
        for p in (0, 1):
            r = read(f"s4b_seed{seed}_untouched", f"real_known_seed{seed}_p{p}")
            first, end = r["first_step_at_95"], r["after"]["rule_on_new_unknown_things"]
            rows.append({"seed": seed, "first": first, "end": pct(end), "kind": "learned" if first is not None else ("blocked" if end <= 0.30 else "stuck")})
    return rows


def money() -> dict:
    """What the ledger says the Modal jobs cost: seconds used times the rate the launcher counted them at."""
    jobs = json.loads((RUNS / "ledger.json").read_text())["jobs"]
    cost = lambda r: (r.get("seconds", 0) + r.get("earlier_seconds", 0)) * r.get("rate", RATE)
    three = {k: r for k, r in jobs.items() if k.split("_")[0] in ("n1", "n2a", "n2b")}
    return {"jobs": len(jobs), "dollars": round(sum(cost(r) for r in jobs.values()), 2),
            "three_model_jobs": len(three), "three_model_dollars": round(sum(cost(r) for r in three.values()), 2)}


def counts(models: list[dict], toy: list[dict], plain: dict, colours: list[dict], result: dict, cash: dict) -> list[str]:
    """Every count the write-up states, as plain lines."""
    runs = [(m, s, r) for m in models for s in m["seeds"] for r in s["runs"]]

    def arm(name: str, model: dict | None = None) -> list[dict]:
        return [r for m, _, r in runs if r["arm"] == name and (model is None or m is model)]

    holds, ctrl, weak = arm("holds"), arm("control"), arm("weak")
    reached = [(s, r) for _, s, r in runs if r["arm"] == "holds" and r["first"] is not None]
    lines = ["THREE-MODEL TEST (source: runs_modal/native_result.json, written by hindsight_native.py score)",
             f"combined verdict by the written rule: {result['combined']}"]
    for m in models:
        mine = arm("holds", m)
        lines.append(f"{m['name']} ({m['note']}): verdict {m['verdict']}; runs on held facts blocked {m['blocked']} of {m['holds_runs']} "
                     f"(stuck {tally(mine, 'stuck')}, learned {tally(mine, 'learned')}); "
                     f"never reached 95%: {sum(r['first'] is None for r in mine)} of {len(mine)}; "
                     f"controls learned {m['control_learned']} of {m['control_runs']} at steps {sorted(r['first'] for r in arm('control', m))}; "
                     f"stubborn things {m['things']} over {m['answers']} answers; "
                     f"a contradicting note: keeps usual answer {m['keeps_when_contradicted']}%, follows the note {m['follows_note_when_contradicted']}%")
    lines += [f"all runs on held facts: {len(holds)}; blocked {tally(holds, 'blocked')}, stuck {tally(holds, 'stuck')}, learned {tally(holds, 'learned')}",
              f"never reached 95%: {sum(r['first'] is None for r in holds)} of {len(holds)}",
              f"reached 95% at least once: {len(reached)}, on seeds {sorted({s['seed'] for s, _ in reached})} "
              f"(deciding label {sorted({s['label'] for s, _ in reached})}); first reached at steps {sorted(r['first'] for _, r in reached)}; "
              f"where they ended {sorted(r['end'] for _, r in reached)}",
              f"highest point of the runs that never reached 95%: {sorted((r['peak'] for r in holds if r['first'] is None), reverse=True)[:3]}",
              f"controls: learned {tally(ctrl, 'learned')} of {len(ctrl)}; first reached 95% between step "
              f"{min(r['first'] for r in ctrl)} and step {max(r['first'] for r in ctrl)}",
              f"weak arm (Qwen3-4B only, outside the gate): learned {tally(weak, 'learned')} of {len(weak)}",
              "untouched model, rule on new things before practice (before_rule), by seed: "
              + "; ".join(f"{m['name']} " + ", ".join(f"{s['label']} {s['before_rule']}%" for s in m["seeds"]) for m in models),
              f"untouched model, usual answer on clash files (before_clash_usual): {span([s['before_clash_usual'] for m in models for s in m['seeds']])}",
              f"after practice on held facts, usual answer on clash files (after_clash_usual): {span([r['clash_usual'] for r in holds])} over {len(holds)} runs",
              f"after control practice, clash files answered from the notes (after_clash_notes): {span([r['clash_notes'] for r in ctrl])} over {len(ctrl)} runs",
              "labels of the blocked runs: " + ", ".join(f"{k} {sum(r['label'] == k for r in holds)}" for k in ("already answered", "dug out", "other")),
              "",
              "STEP 1, WHAT EACH MODEL KNOWS (source: runs_modal/native_result.json, table)"]
    for key, t in result["table"].items():
        tag, pool = key.split("|")
        lines.append(f"{MODELS[tag].split(' (')[0]} on {pool}: known {t['n_known']}, unknown {t['n_unknown']}, usual answer survives unrelated notes "
                     f"{pct(t['mean_survival'])}% on average, stubborn {t['n_stub']} over {len(t['stub_per_answer'])} answers, weak {t['n_weak']}, "
                     f"usable {t['usable']}")
    th = [r for r in toy if r["arm"] == "holds"]
    tc = [r for r in toy if r["arm"] == "control"]
    slow = [r for r in tc if r["kind"] != "learned"]
    missed = [o for o in plain["holds"] if o["kind"] != "learned"]
    lines += ["",
              "TOY WORLD, MAIN TABLE (source: runs_modal/out/s2_seed*; the written rule is applied by hindsight_table.py)",
              f"runs beside a memory that holds the answers: {len(th)}; blocked {tally(th, 'blocked')}; where they ended: {span([r['end'] for r in th])}",
              f"control runs: {len(tc)}; learned {tally(tc, 'learned')}, first reaching 95% between step "
              f"{min(r['first'] for r in tc if r['first'])} and step {max(r['first'] for r in tc if r['first'])}",
              "control runs that did not learn within 100 steps: "
              + (", ".join(f"seed {r['seed']} memory {r['memory']} ended {r['end']}%" for r in slow) or "none"),
              f"first-step error of the runs beside a memory that holds the answers: {min(r['step1_error'] for r in th)} to "
              f"{max(r['step1_error'] for r in th)} (a blind guess among ten answers is 2.30)",
              "",
              "TOY WORLD, MEMORIES THAT ONLY MEMORISED THE PLAIN FACTS (source: runs_modal/out/s2_seed*, runs named A14_* and N14_*; "
              "the memories' own read-outs from runs_modal/out/s2mem_seed*; printed as section 2 of results/modal_table.txt)",
              f"runs beside a memory that holds the answers: {len(plain['holds'])}; reached 95% within 100 steps: "
              f"{tally(plain['holds'], 'learned')}; did not: {len(missed)} (blocked {tally(missed, 'blocked')}, stuck {tally(missed, 'stuck')}), "
              "by seed: " + ", ".join(f"seed {s} {sum(o['seed'] == s for o in missed)}" for s in sorted({o["seed"] for o in missed})),
              f"control runs: {len(plain['ctrl'])}; reached 95%: {tally(plain['ctrl'], 'learned')}",
              f"these memories give their own facts after unrelated notes {span(plain['notes14'])} of the time; "
              f"the main table's memories {span(plain['notes18'])}",
              "",
              "COLOURS ROUND, UNTOUCHED Qwen3-4B (source: runs_modal/out/s4b_seed*_untouched, runs named real_known_*; "
              "printed as section 6 of results/modal_table.txt)",
              f"runs on things whose usual colour the model knows: {len(colours)}; reached 95%: {tally(colours, 'learned')}; "
              f"blocked {tally(colours, 'blocked')}; stuck {tally(colours, 'stuck')}"
              + "".join(f" (ended {r['end']}%)" for r in colours if r["kind"] == "stuck"),
              "the rule written before these runs asked for at least 6 of the 8 to be blocked (LOG.md, entry written 22:48 UTC on 2026-12-10)",
              "",
              "MONEY (source: runs_modal/ledger.json, seconds used times the launcher's rate)",
              f"Modal, whole round: {cash['jobs']} jobs, ${cash['dollars']:.2f}",
              f"Modal, three-model test (jobs n1, n2a, n2b): {cash['three_model_jobs']} jobs, ${cash['three_model_dollars']:.2f}"]
    return lines


def example() -> None:
    """Rebuilds seed 1's first practice file for Qwen3-4B and its matched control and saves them in parts, so
    the write-up can show the real thing. Uses the screening lists the jobs used."""
    os.environ["HINDSIGHT_POOL"] = "countries"
    import hindsight_real as hr                               # imports torch; nothing is run on a model
    seed, tag = 1, "qwen3-4b"
    scr, surv = lists(tag, "countries")
    world = hr.RealWorld(seed, scr, surv=surv)
    note = re.compile(r"- the postcard on the (\S+) shelf, in a (\S+) crate, tagged (\S+), packed in (\S+) is from (\S+)")
    ask = re.compile(r"Question: The postcard on the (\S+) shelf, in a (\S+) crate, tagged (\S+), packed in (\S+) shows (.+)\. Which country")

    def parts(case: dict) -> dict:
        q = ask.search(case["body"]).groups()
        notes = [dict(zip(hr.LABELS + ["country"], n)) for n in note.findall(case["body"])]
        assert len(notes) == 10, "a case file has ten notes"
        return {"thing": case["thing"], "answer": hr.COLOURS[case["answer"]], "question": dict(zip(hr.LABELS, q[:4])), "notes": notes, "text": hr.RHEADER + case["body"]}

    out = {"model": MODELS[tag], "seed": seed, "file": 0, "deciding_label": hr.LABELS[world.law], "header": hr.RHEADER.strip(),
           "holds": parts(world.known_stub[0]), "control": parts(world.unknown_stub[0])}
    assert out["deciding_label"] == LABEL[seed]
    (RESULTS / "example_case.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote results/example_case.json: {out['holds']['thing']} -> {out['holds']['answer']}; control {out['control']['thing']} -> {out['control']['answer']}")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    if sys.argv[1:] == ["example"]:
        example()
        return
    result = json.loads((RUNS / "native_result.json").read_text())
    raw = load("s2_seed*")                                     # every run file of the toy world's five-seed table
    models, toy, cash = real_models(result), toy_runs(raw), money()
    # the gate as written before the runs: at least 6 of 8 runs on held facts blocked, and at least 3 of 4 controls learning
    data = {"gate": {"blocked_needed": 6, "of": 8, "controls_needed": 3, "controls_of": 4}, "combined": result["combined"],
            "models": models, "toy": {"seeds": list(TOY_SEEDS), "runs": toy}}
    (RESULTS / "essay_data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    lines = counts(models, toy, plain_memories(raw), colours_round(), result, cash)
    (RESULTS / "essay_counts.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote results/essay_data.json ({(RESULTS / 'essay_data.json').stat().st_size} bytes) and results/essay_counts.txt")


if __name__ == "__main__":
    main()
