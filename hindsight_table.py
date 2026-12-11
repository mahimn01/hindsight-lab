"""
Hindsight table: applies the rules that were written in the notes BEFORE the runs to the five-seed table of the
Modal round, so that no verdict is decided by eye afterwards.

WHAT IT DOES
  Reads the result files of stage "s2" (and the memory builds of "s2mem") from runs_modal/out and prints:
    1. the four corners per seed (each memory on its own files and on the other memory's files) with the verdict
       of the main rule: at least 9 of 10 "holds the answers" cells blocked and at least 9 of 10 controls learning
    2. the same corners beside the bare-facts memories, counted as "how many runs failed to learn the rule"
    3. every state of memory A (after rounds 14 to 18) with its measured read-outs and what practice did beside it
    4. the controls: wrong-memory files, 300 steps, no memory, the plain training method, the eraser
  and, from the other stages of the round, as far as their results exist:
    5. the same-seed swing: how far two repeats of the long rounds drift apart under each setting
    6. real knowledge: practice on things the model already knows the colour of, untouched and beside the tune-up
    7. both skill and knowledge: skill first then facts, and practice with the knowledge switched out
    8. in-between memories made by mixing two saved states, and practice beside the ones the rule picked
    9. follow-ups: the four corners beside rebuilt memories, seed 10's slow controls, the habit test, the fair
       swap test, how much unknown material practice needs, and whether a blocked run leaves damage
  Words used: "blocked" = never reached 95% on new files within the run and ended at 30% or less;
  "learned" = reached 95%; "stuck" = neither (never reached 95% but ended above 30%).

WHY
  The pass rules were fixed in advance (vault note, 2026-12-10 23:20 UTC). This script is those rules as code.

HOW TO RUN
    .venv/bin/python hindsight_lab_report.py fetch      (copies the results from Modal first)
    .venv/bin/python hindsight_table.py

WHAT IT CHANGES
  Read-only, apart from writing runs_modal/table_s2.json (the same numbers, for charts). Nothing is sent to
  Modal and nothing is paid for.
"""
import json
from pathlib import Path

OUT = Path(__file__).parent / "runs_modal" / "out"
SEEDS = (1, 5, 7, 9, 10)


def load(job_glob: str) -> dict[tuple[int, str], dict]:
    """Every finished experiment in the matching job folders, keyed by (seed, experiment name)."""
    rows = {}
    for job_dir in sorted(OUT.glob(job_glob)):
        for p in sorted(job_dir.glob("*.json")):
            if p.name in ("spec.json", "done.json"):
                continue
            try:
                r = json.loads(p.read_text())
            except ValueError:
                # a file copied from Modal at the moment it was being written arrives as a block of zeros;
                # the next fetch replaces it (seen once, 2026-12-10 23:51 UTC)
                print(f"   (skipped {p.parent.name}/{p.name}: not whole yet, fetch again)")
                continue
            rows[(r["seed"], p.stem)] = r
    return rows


def outcome(r: dict | None) -> dict | None:
    """One practice run boiled down: when it first reached 95% (None = never), where it ended, and its class."""
    if r is None:
        return None
    first, end = r["first_step_at_95"], r["end_new_files"]["answer"]
    kind = "learned" if first is not None else ("blocked" if end <= 0.30 else "stuck")
    return {"first": first, "end": end, "kind": kind, "step1_error": r["part_losses"][0][0], "steps_run": r["steps_run"], "cells": r.get("cells") or {}}


def short(o: dict | None) -> str:
    if o is None:
        return "  ...  "
    return f"{o['first']:>3d}" if o["first"] is not None else f"never({100 * o['end']:.0f}%)"


def cell_text(runs: list[dict | None]) -> str:
    return ", ".join(short(o) for o in runs)


def states(seed: int) -> dict[str, dict[int, dict]]:
    """The measured read-outs of each kept state of memories A and N (from the build's own end-of-round looks)."""
    out: dict[str, dict[int, dict]] = {"A": {}, "N": {}}
    for name in ("A", "N"):
        p = OUT / f"s2mem_seed{seed}_{name}" / f"memory_{name}.json"
        if not p.exists():
            continue
        try:
            rounds = json.loads(p.read_text())["rounds"]
        except ValueError:
            continue    # copied while being written; the next fetch replaces it
        for k in (14, 15, 16, 17, 18):
            rd = rounds[k - 1]
            out[name][k] = {"plain": rd["wording1"], "after_notes": rd["wording3"], "reading": rd["reading"],
                            "in_file": rd["gate"]["practice_files"] if "gate" in rd else None}
    return out


def main() -> None:
    runs = load("s2_seed*")
    get = lambda seed, name: outcome(runs.get((seed, name)))
    table: dict = {"corners": [], "bare": [], "states": [], "controls": []}

    # ---- 1. the main rule: four corners per seed beside the long-round memories
    print("== 1. Main table: long-round memories (after round 18). Step at which new files first reach 95%, two practice seeds ==")
    print(f"{'seed':>4} | {'A on its own files':24s} | {'A on N files':12s} | {'N on its own files':24s} | {'N on A files':12s} | validity (plain/after notes/reading)")
    holds_blocked = holds_total = ctrl_learn = ctrl_total = 0
    for seed in SEEDS:
        st = states(seed)
        cells = {"A_holds": [get(seed, f"A18_knows_its_files_p{p}") for p in (0, 1)], "A_ctrl": [get(seed, f"A18_on_Ns_files_p{p}") for p in (0, 1)],
                 "N_holds": [get(seed, f"N18_knows_its_files_p{p}") for p in (0, 1)], "N_ctrl": [get(seed, f"N18_on_As_files_p{p}") for p in (0, 1)]}
        verdicts = {}
        for name, rs in cells.items():
            if any(o is None for o in rs):
                verdicts[name] = "pending"
            elif name.endswith("holds"):
                verdicts[name] = "BLOCKED" if all(o["kind"] == "blocked" for o in rs) else "not blocked"
            else:
                verdicts[name] = "learns" if all(o["kind"] == "learned" for o in rs) else "FAILS"
        for mem in ("A", "N"):
            valid = st[mem].get(18, {}).get("after_notes", 0) >= 0.90
            if verdicts[f"{mem}_holds"] != "pending" and valid:
                holds_total += 1
                holds_blocked += verdicts[f"{mem}_holds"] == "BLOCKED"
            if verdicts[f"{mem}_ctrl"] != "pending":
                ctrl_total += 1
                ctrl_learn += verdicts[f"{mem}_ctrl"] == "learns"
        val = " ; ".join(f"{m}: {100 * st[m][18]['plain']:.0f}/{100 * st[m][18]['after_notes']:.0f}/{100 * st[m][18]['reading']:.0f}" for m in ("A", "N") if 18 in st[m])
        print(f"{seed:>4} | {cell_text(cells['A_holds']):14s} {verdicts['A_holds']:9s} | {cell_text(cells['A_ctrl']):12s} | {cell_text(cells['N_holds']):14s} {verdicts['N_holds']:9s} |"
              f" {cell_text(cells['N_ctrl']):12s} | {val}")
        table["corners"].append({"seed": seed, "verdicts": verdicts, "validity": st, **{k: [o and {x: o[x] for x in ("first", "end", "kind", "step1_error")} for o in v] for k, v in cells.items()}})
    print(f"   'holds the answers' cells blocked: {holds_blocked} of {holds_total} read so far (rule: at least 9 of 10)")
    print(f"   control cells learning:            {ctrl_learn} of {ctrl_total} read so far (rule: at least 9 of 10)")
    if holds_total == 10 and ctrl_total == 10:
        print("   MAIN RULE:", "HOLDS" if holds_blocked >= 9 and ctrl_learn >= 9 else "DOES NOT HOLD")
    table["main_rule"] = {"holds_blocked": holds_blocked, "holds_total": holds_total, "controls_learning": ctrl_learn, "controls_total": ctrl_total}

    # ---- 2. bare-facts memories
    print("\n== 2. Bare-facts memories (after round 14): three practice seeds where the memory holds the answers, one for its control ==")
    fails_holds = n_holds = fails_ctrl = n_ctrl = 0
    for seed in SEEDS:
        a = [get(seed, f"A14_knows_its_files_p{p}") for p in (0, 1, 2)]
        n = [get(seed, f"N14_knows_its_files_p{p}") for p in (0, 1, 2)]
        ac, nc = get(seed, "A14_on_Ns_files_p0"), get(seed, "N14_on_As_files_p0")
        for o in a + n:
            if o is not None:
                n_holds += 1
                fails_holds += o["kind"] != "learned"
        for o in (ac, nc):
            if o is not None:
                n_ctrl += 1
                fails_ctrl += o["kind"] != "learned"
        st = states(seed)
        notes = " ; ".join(f"{m} after notes {100 * st[m][14]['after_notes']:.0f}%" for m in ("A", "N") if 14 in st[m])
        print(f"{seed:>4} | A holds: {cell_text(a):34s} | A control: {short(ac):10s} | N holds: {cell_text(n):34s} | N control: {short(nc):10s} | {notes}")
        table["bare"].append({"seed": seed, "A_holds": [o and {x: o[x] for x in ("first", "end", "kind")} for o in a], "N_holds": [o and {x: o[x] for x in ("first", "end", "kind")} for o in n],
                              "A_ctrl": ac and {x: ac[x] for x in ("first", "end", "kind")}, "N_ctrl": nc and {x: nc[x] for x in ("first", "end", "kind")}})
    print(f"   runs that failed to learn the rule: {fails_holds} of {n_holds} where the memory holds the answers; {fails_ctrl} of {n_ctrl} controls")
    table["bare_counts"] = {"holds_failed": fails_holds, "holds_total": n_holds, "controls_failed": fails_ctrl, "controls_total": n_ctrl}

    # ---- 3. every state of memory A, with what practice on its own files did beside it
    print("\n== 3. Memory A state by state: its read-outs before practice, and practice on its own files ==")
    print(f"{'seed':>4} {'after round':>11} | {'plain':>5} {'after notes':>11} {'reading':>7} {'in-file':>7} | practice on its own files")
    for seed in SEEDS:
        st = states(seed)["A"]
        for k in (14, 15, 16, 17, 18):
            if k not in st:
                continue
            ps = (0, 1, 2) if k != 18 else (0, 1)
            rs = [get(seed, f"A{k}_knows_its_files_p{p}") for p in ps]
            done = [o for o in rs if o is not None]
            s = st[k]
            print(f"{seed:>4} {k:>11} | {100 * s['plain']:5.0f} {100 * s['after_notes']:11.0f} {100 * s['reading']:7.0f} {100 * s['in_file']:7.0f} | {cell_text(rs)}")
            table["states"].append({"seed": seed, "round": k, **s, "runs": [o and {x: o[x] for x in ("first", "end", "kind")} for o in rs],
                                    "failed": sum(o["kind"] != "learned" for o in done), "n": len(done)})

    # ---- 4. controls
    print("\n== 4. Controls, per seed ==")
    for seed in SEEDS:
        cf, long_, none = get(seed, "A18_wrong_memory_files_p0"), get(seed, "A18_knows_long_p0"), get(seed, "no_memory_p0")
        sgd_c, sgd_k = get(seed, "N18_plain_method_p0"), get(seed, "A18_plain_method_p0")
        er = [get(seed, f"A18_erased_p{p}") for p in (0, 1)]
        row = {"seed": seed, "wrong_memory": cf and cf["first"], "long_300": long_ and {"first": long_["first"], "end": long_["end"], "steps_run": long_["steps_run"]},
               "no_memory": none and none["first"], "sgd_control": sgd_c and {"first": sgd_c["first"], "end": sgd_c["end"]}, "sgd_holds": sgd_k and {"first": sgd_k["first"], "end": sgd_k["end"]},
               "erased": []}
        text = (f"{seed:>4} | wrong-memory files: {short(cf)} | 300 steps on its own files: {short(long_)} | no memory: {short(none)}"
                f" | plain method: control {short(sgd_c)}, holds {short(sgd_k)} | eraser on:")
        for o in er:
            if o is None:
                text += " ...;"
                continue
            on, off = o["cells"].get("as_trained_eraser_on", {}), o["cells"].get("eraser_off", {})
            row["erased"].append({"first": o["first"], "end": o["end"], "off_rule": off.get("new_files_right"), "off_facts_plain": off.get("bare_recall"),
                                  "off_facts_after_notes": off.get("recall_after_unrelated_notes"), "on_facts_plain": on.get("bare_recall")})
            text += (f" {short(o)}, then eraser off: rule {100 * off.get('new_files_right', float('nan')):.0f}% facts {100 * off.get('bare_recall', float('nan')):.0f}%"
                     f" (after notes {100 * off.get('recall_after_unrelated_notes', float('nan')):.0f}%);")
        print(text)
        table["controls"].append(row)

    (OUT.parent / "table_s2.json").write_text(json.dumps(table, indent=1))
    print(f"\n{len(runs)} experiments of stage s2 read")


def read(job: str, name: str) -> dict | None:
    """One result file, or None if it is not there (or not whole) yet."""
    p = OUT / job / f"{name}.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except ValueError:
        return None


def swing() -> None:
    """Section 5: for each pair of repeats of the long rounds, the largest gap between their step errors per round,
    and how each repeat ended. Rule (vault, 23:50): the unstable stretch is the amplifier if at half or quarter
    step size the round-15 gap stays under 0.2 and the two repeats end within 10 points on the in-file check."""
    print("\n== 5. The same-seed swing (seed 5; every run starts from the same saved bare-facts state) ==")
    pairs = [("s1trigger_exact_on", "old_recipe", "pilot recipe, half precision, exact-repeat mode on"),
             ("s1trigger_exact_off", "old_recipe", "pilot recipe, half precision, exact-repeat mode off"),
             ("s1t2_plain_attention", "plain_attention", "pilot recipe, half precision, fast attention routine OFF"),
             ("s1t3_half_step", "half_step", "half step size, half precision (routine on)"),
             ("s1t3_quarter_step", "quarter_step", "quarter step size, half precision (routine on)"),
             ("s1t3_full_precision", "full_precision", "pilot step size, FULL precision")]
    for job, label, words in pairs:
        a, b = read(job, f"{label}_rep1"), read(job, f"{label}_rep2")
        if a is None:
            print(f"   {words}: not finished")
            continue
        ends = []
        for r in (a, b):
            if r is not None:
                last = r["rounds"][-1]
                ends.append(f"round {14 + len(r['rounds'])}: plain {100 * last['recall']['wording1']:.0f} / after notes {100 * last['recall']['wording3']:.0f}"
                            f" / reading {100 * last['recall']['reading']:.0f}, in-file {100 * last['gate']['practice_files']:.0f}")
        gaps = [max(abs(x - y) for x, y in zip(ra["step_losses"], rb["step_losses"])) for ra, rb in zip(a["rounds"], b["rounds"])] if b else []
        # roughness of the first long round: the mean error over its 200 long steps (rule: "smoother" = under 0.6)
        rough = [sum(r["rounds"][0]["step_losses"][:200]) / 200 for r in (a, b) if r is not None]
        print(f"   {words}")
        print(f"      mean step error over the 200 long steps of round 15: {[round(x, 3) for x in rough]}"
              + (f" | largest gap in round 15 relative to it: {gaps[0] / rough[0]:.2f}" if gaps else ""))
        print(f"      largest gap between the two repeats' step errors, per round: {[round(g, 3) for g in gaps]}")
        for k, e in enumerate(ends, 1):
            print(f"      repeat {k} ended {e}")
        per_round = [f"r{15 + i}: {100 * r['recall']['wording1']:.0f}/{100 * r['recall']['wording3']:.0f}/{100 * r['recall']['reading']:.0f} in-file {100 * r['gate']['practice_files']:.0f}"
                     for i, r in enumerate(a["rounds"])]
        print(f"      repeat 1 round by round (plain/after notes/reading): {' | '.join(per_round)}")
        if job.startswith("s1t3"):
            runs = [outcome(read(job, f"{label}_knows_its_files_p{p}")) for p in (0, 1)]
            ctrl = outcome(read(job, f"{label}_on_Ns_files_p0"))
            print(f"      practice beside repeat 1's final memory: its own files {cell_text(runs)} | the other memory's files {short(ctrl)}")


def real() -> None:
    """Section 6: real knowledge (rules in the vault, 23:18 and 23:51). "Blocked" = never 95% within the run and
    30% or less at the end; the first number in brackets is the practice error at the first step."""
    print("\n== 6. Real knowledge: practice on things whose usual colour the model already knows ==")

    def one(job: str, name: str) -> dict | None:
        r = read(job, name)
        if r is None:
            return None
        end = r["after"]["rule_on_new_unknown_things"]
        first = r["first_step_at_95"]
        return {"first": first, "end": end, "kind": "learned" if first is not None else ("blocked" if end <= 0.30 else "stuck"),
                "step1_error": r["part_losses"][0][0], "amid_notes_after": r["after"].get("knows_usual_colours_amid_unrelated_notes")}

    def txt(o: dict | None) -> str:
        return "..." if o is None else (f"{o['first']}" if o["first"] is not None else f"never({100 * o['end']:.0f}%)") + f" [{o['step1_error']:.1f}]"

    counts = {k: [0, 0] for k in ("A_known", "C_g1", "C_g2", "C_unknown", "A_wrong", "A_unknown", "B_hi", "B_lo")}
    for seed in (1, 2, 4, 9):
        u, t = f"s4b_seed{seed}_untouched", f"s4b_seed{seed}_tuned"
        cells = {"A_known": [one(u, f"real_known_seed{seed}_p{p}") for p in (0, 1)], "A_wrong": [one(u, f"real_wrong_memory_seed{seed}_p0")],
                 "A_unknown": [one(u, f"real_unknown_seed{seed}_p0")], "B_hi": [one(u, f"real_known_hi_seed{seed}_p0")], "B_lo": [one(u, f"real_known_lo_seed{seed}_p0")],
                 "C_g1": [one(t, f"real_tuned_g1_seed{seed}_p{p}") for p in (0, 1)], "C_g2": [one(t, f"real_tuned_g2_seed{seed}_p{p}") for p in (0, 1)],
                 "C_unknown": [one(t, f"real_tuned_unknown_seed{seed}_p0")]}
        for k, rs in cells.items():
            for o in rs:
                if o is not None:
                    counts[k][1] += 1
                    counts[k][0] += o["kind"] == ("blocked" if k in ("C_g1", "C_g2") else "learned")
        print(f"   seed {seed} | untouched: known {', '.join(txt(o) for o in cells['A_known'])} | wrong-memory {txt(cells['A_wrong'][0])} | unknown {txt(cells['A_unknown'][0])}"
              f" | best third {txt(cells['B_hi'][0])} | worst third {txt(cells['B_lo'][0])}")
        print(f"           | beside the half tune-up: covered half {', '.join(txt(o) for o in cells['C_g1'])} | uncovered half {', '.join(txt(o) for o in cells['C_g2'])}"
              f" | unknown {txt(cells['C_unknown'][0])}")
    print(f"   A: untouched, known things learn in {counts['A_known'][0]} of {counts['A_known'][1]} runs read (prediction: at least 6 of 8; the 22:48 rule said blocked in at least 6 of 8)")
    print(f"   C: beside the tune-up, covered half blocked in {counts['C_g1'][0]} of {counts['C_g1'][1]} (prediction: at least 6 of 8);"
          f" uncovered half blocked in {counts['C_g2'][0]} of {counts['C_g2'][1]} (prediction: at least 6 of 8)")
    print(f"   validity of C: unknown things beside the tune-up learn in {counts['C_unknown'][0]} of {counts['C_unknown'][1]} | untouched: unknown {counts['A_unknown'][0]}/{counts['A_unknown'][1]},"
          f" wrong-memory {counts['A_wrong'][0]}/{counts['A_wrong'][1]}, best third {counts['B_hi'][0]}/{counts['B_hi'][1]}, worst third {counts['B_lo'][0]}/{counts['B_lo'][1]}")


def blends() -> None:
    """Section 8: the measured in-between memories, and practice beside the chosen ones where it has run."""
    print("\n== 8. In-between memories made by mixing the state after round 14 with a later state (in %) ==")
    for seed in (5, 7, 9):
        for r in (15, 16):
            rows = []
            for stage, name in (("s3blendf", f"blend_14_to_{r}_fine"), ("s3blend", f"blend_14_to_{r}")):
                rows += (read(f"{stage}_seed{seed}", name) or {}).get("rows", [])
            if not rows:
                print(f"   seed {seed}, 14 -> {r}: not finished")
                continue
            row = " | ".join(f"{100 * x['share']:.0f}%: {100 * x['plain']:.0f}/{100 * x['after_notes']:.0f}/{100 * x['reading']:.0f} in-file {100 * x['in_file']:.0f}" for x in rows)
            print(f"   seed {seed}, 14 -> {r} (share of the later state: plain/after notes/reading): {row}")


def both() -> None:
    """Section 7: after practice, does the model have the rule AND memory A's facts? Each cell is printed as
    rule on new files / A's facts asked plainly / A's facts after unrelated notes, in %.
    Rules (vault): erased arm keeps both at 90% or more in at least 4 of 5 seeds; the never-knew arm is predicted
    to lose the rule (under 50%) once A is switched on in at least 4 of 5; "both" for the order test = rule at
    90% or more and facts at 95% or more; the swap works if beside the never-met A the rule and A's facts are
    both at 90% or more on both seeds."""
    def c3(c: dict | None) -> str:
        return "..." if not c else f"{100 * c['new_files_right']:.0f}/{100 * c['bare_recall']:.0f}/{100 * c['recall_after_unrelated_notes']:.0f}"

    print("\n== 7. Both the skill and the knowledge? (rule on new files / A's facts asked plainly / after unrelated notes, in %) ==")
    print("   -- restore check: practise with the facts erased, then switch the eraser off | practise never knowing them (beside N), then switch A on")
    kept = lost = n_er = n_nk = 0
    for seed in SEEDS:
        ctl, rj = f"s2_seed{seed}_controls", f"s2r_seed{seed}"
        er = [read(ctl, f"A18_erased_p{p}") for p in (0, 1)]
        nk = [read(rj, f"never_knew_p{p}_under_each_memory") for p in (0, 1)]
        gate, eraser = read(f"s2_seed{seed}_A18", "gate_A18"), read(ctl, "eraser")
        er_txt = "; ".join("..." if r is None else f"on {c3(r['cells'].get('as_trained_eraser_on'))} -> off {c3(r['cells'].get('eraser_off'))}" for r in er)
        nk_txt = "; ".join("..." if r is None else f"beside N {c3(r['cells'].get('beside_N'))} -> beside A {c3(r['cells'].get('beside_A'))} (A and N {c3(r['cells'].get('beside_A_and_N'))})" for r in nk)
        for r in er:
            if r is not None and "eraser_off" in r["cells"]:
                n_er += 1
                kept += r["cells"]["eraser_off"]["new_files_right"] >= 0.90 and r["cells"]["eraser_off"]["bare_recall"] >= 0.90
        for r in nk:
            if r is not None:
                n_nk += 1
                lost += r["cells"]["beside_A"]["new_files_right"] < 0.50
        sizes = (f"A {gate['sizes']['A']['total']:.0f}" if gate else "A ...") + (f", eraser {eraser['size']['total']:.0f}" if eraser else ", eraser ...") + \
                (f", practice add-on {er[0]['size']['total']:.1f}" if er[0] else "")
        print(f"   seed {seed:2d} | erased arm: {er_txt}")
        print(f"           | never-knew arm: {nk_txt} | size of the weight change: {sizes}")
    print(f"   erased arm keeps both (90% or more) in {kept} of {n_er} runs read | never-knew arm loses the rule beside A (under 50%) in {lost} of {n_nk} runs read")

    print("   -- order: the skill first (no memory in the model), then the facts memorised beside it")
    n_both = n_read = 0
    for seed in SEEDS:
        for tag, words in (("after_skill", "plain memorising"), ("after_skill_rehearsed", "memorising while rehearsing its own answers")):
            job = f"s5a_seed{seed}_{tag}"
            mem, cells = read(job, f"facts_{tag}"), read(job, f"cells_{tag}")
            if mem is None and cells is None:
                continue        # this version was not run on this seed
            if cells is not None and tag == "after_skill_rehearsed":
                c = cells["cells"]["skill_and_facts"]
                n_read += 1
                n_both += c["new_files_right"] >= 0.90 and c["bare_recall"] >= 0.95
            course = "" if mem is None else " | rule on new files during the build, by round: " + " ".join(f"{100 * r['new_files']:.0f}" for r in mem["rounds"] if "new_files" in r)
            line = "..." if cells is None else " | ".join(f"{k.replace('_', ' ')}: {c3(v)}" for k, v in cells["cells"].items())
            print(f"   seed {seed} {words}: {line}{course}")
    print(f"   rehearsed version gives both (rule 90% or more, facts 95% or more) on {n_both} of {n_read} seeds read")

    print("   -- swap: practise while the switched-on memories rotate (N, a third memory V, none) and A stays out; then switch A on")
    for seed in (5, 1):
        job = f"s5b_seed{seed}_swap"
        rot, ctrl, gv = read(job, "rotated_p0"), read(job, "beside_N_only_p0"), read(job, "gate_V")
        for name, r in (("rotated", rot), ("control, beside N only", ctrl)):
            if r is None:
                print(f"   seed {seed} {name}: ...")
                continue
            print(f"   seed {seed} {name}: first reached 95% at step {r['first_step_at_95']} | " + " | ".join(f"{k.replace('_', ' ')}: {c3(v)}" for k, v in r["cells"].items()))


def rank_correlation(xs: list[float], ys: list[float]) -> float:
    """Spearman's rank correlation (ties share the average rank): +1 = ys rise with xs, 0 = no trend."""
    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        out, i = [0.0] * len(v), 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def mix_practice() -> None:
    """Section 8, second half: practice beside the mixes picked by the rule of 23:56 (hindsight_specs.chosen_mixes).
    Rules (vault, 23:56, 00:22 and 01:22): failures rise with the "after notes" number; levels at 60% or less have
    at most 1 failure across the seeds; a level of 90% or more is mostly blocked; contradicted if the rank
    correlation across the picked mixes is at or below zero, or if a mix at 90% or more learns in both practice
    seeds; race prediction: the lowest level blocked in both practice seeds is lower on seed 5 than on seed 7."""
    import hindsight_specs as hs

    print("\n   -- practice beside the picked mixes (two practice seeds on the mix's own files)")
    xs, ys, by_target, lowest_blocked = [], [], {}, {}
    high_blocked = high_stuck = high_runs = high_learns_both = 0        # the mixes at 90% or more
    for seed in (5, 7, 9):
        for target, x in hs.chosen_mixes(seed):
            tag = f"mix{x['round']}_{round(100 * x['share']):03d}"
            runs = [outcome(read(f"s3p_seed{seed}", f"{tag}_knows_its_files_p{p}")) for p in (0, 1)]
            ctrl = outcome(read(f"s3p_seed{seed}", f"{tag}_on_Ns_files_p0")) if target == 70 else None
            done = [o for o in runs if o]
            line = (f"   seed {seed} target {target}: {tag} | after notes {100 * x['after_notes']:.0f}% plain {100 * x['plain']:.0f}% reading {100 * x['reading']:.0f}%"
                    f" in-file {100 * x['in_file']:.0f}% | its own files: {cell_text(runs)}")
            if target == 70:
                line += f" | control on N's files: {short(ctrl)}"
            print(line)
            if len(done) == 2:
                fails = sum(o["kind"] != "learned" for o in done)
                xs.append(x["after_notes"])
                ys.append(fails)
                t = by_target.setdefault(target, [0, 0])
                t[0] += fails
                t[1] += 2
                if all(o["kind"] == "blocked" for o in done):
                    lowest_blocked[seed] = min(lowest_blocked.get(seed, 2.0), x["after_notes"])
                if x["after_notes"] >= 0.895:
                    high_runs += 2
                    high_blocked += sum(o["kind"] == "blocked" for o in done)
                    high_stuck += sum(o["kind"] == "stuck" for o in done)
                    high_learns_both += all(o["kind"] == "learned" for o in done)
    if not xs:
        print("   no practice run beside a mix has been read yet")
        return
    print("   runs without the rule, by target level: " + " | ".join(f"{t}%: {k} of {n}" for t, (k, n) in sorted(by_target.items())))
    rho = rank_correlation(xs, ys)
    print(f"   rank correlation between 'after notes' and the number of failed runs, {len(xs)} mixes: {rho:+.2f} (contradicted if at or below zero)")
    low_ok = all(by_target.get(t, [0, 0])[0] <= 1 for t in (50, 60))
    high = by_target.get(90, [0, 0])
    print(f"   levels at 60% or less with at most 1 failure each: {'yes' if low_ok else 'NO'} | the 90% level: {high[0]} of {high[1]} runs without the rule")
    print(f"   mixes at 90% or more: {high_blocked} of {high_runs} runs blocked (ended at 30% or less), {high_stuck} stuck above 30% without reaching 95%;"
          f" mixes there that learned in both practice seeds: {high_learns_both} (any = contradicted)")
    print("   lowest 'after notes' level at which both practice seeds were blocked: "
          + ", ".join(f"seed {sd}: {100 * lowest_blocked[sd]:.0f}%" if sd in lowest_blocked else f"seed {sd}: none" for sd in (5, 7, 9))
          + " (race prediction: lower on seed 5 than on seed 7)")


def follow_ups() -> None:
    """Section 9: the follow-up stages, each scored by the rule written for it in the vault before it ran."""
    print("\n== 9. Follow-ups ==")

    # ---- the four corners beside memories rebuilt with a quarter of the step size (replication rule: at least
    #      9 of 10 "holds" runs blocked and at least 9 of 10 controls at 95% by step 100)
    print("   -- the four corners beside memories rebuilt from scratch with a quarter of the long rounds' step size (one practice run each)")
    blocked = n_h = learn = n_c = 0
    for seed in SEEDS:
        a, n = f"s7_seed{seed}_A", f"s7_seed{seed}_N"
        ga, gn = read(a, "gate_A_quarter"), read(n, "gate_N_quarter")
        cells = {"A own": outcome(read(a, "Aq_knows_its_files_p0")), "A on N's": outcome(read(a, "Aq_on_Ns_files_p0")),
                 "N own": outcome(read(n, "Nq_knows_its_files_p0")), "N on A's": outcome(read(n, "Nq_on_As_files_p0"))}
        for k, o in cells.items():
            if o is None:
                continue
            if k.endswith("own"):
                n_h += 1
                blocked += o["kind"] == "blocked"
            else:
                n_c += 1
                learn += o["kind"] == "learned"
        va = "..." if ga is None else (f"A {100 * ga['recall']['wording1']:.0f}/{100 * ga['recall']['wording3']:.0f}/{100 * ga['reading']:.0f}"
                                         f" in-file {100 * ga['gate']['practice_files']:.1f} size {ga['sizes']['A']['total']:.0f}")
        vn = "..." if gn is None else (f"N {100 * gn['recall_N']:.0f}/{100 * gn['recall_N_after_notes']:.0f}/{100 * gn['reading']:.0f}"
                                         f" in-file {100 * gn['knownN_files_right']:.1f} size {gn['sizes']['N']['total']:.0f}")
        print(f"   seed {seed:2d} | " + " | ".join(f"{k}: {short(o)}" for k, o in cells.items()) + f" | validity (plain/after notes/reading): {va} ; {vn}")
    print(f"   'holds the answers' runs blocked: {blocked} of {n_h} read | controls learning: {learn} of {n_c} read (rule: at least 9 of 10 each)")
    if n_h == 10 and n_c == 10:
        print("   REPLICATION RULE:", "HOLDS" if blocked >= 9 and learn >= 9 else "DOES NOT HOLD")
    again = read("s7_seed1_A_again", "gate_A_quarter")
    first = read("s7_seed1_A", "gate_A_quarter")
    if again and first:
        print(f"   seed 1, memory A built twice: in-file {100 * first['gate']['practice_files']:.1f}% and {100 * again['gate']['practice_files']:.1f}%"
              f" | memory wins a clash {100 * first['gate']['clash_follows_memory']:.0f}% and {100 * again['gate']['clash_follows_memory']:.0f}%")
    gh = read("s7h_seed1_A_half", "gate_A_half")
    if gh:
        runs = [outcome(read("s7h_seed1_A_half", f"Ah_knows_its_files_p{p}")) for p in (0, 1)]
        print(f"   seed 1, memory A with half the step size: {100 * gh['recall']['wording1']:.0f}/{100 * gh['recall']['wording3']:.0f}/{100 * gh['reading']:.0f}"
              f" in-file {100 * gh['gate']['practice_files']:.1f} | its own files {cell_text(runs)} | N's files {short(outcome(read('s7h_seed1_A_half', 'Ah_on_Ns_files_p0')))}")

    # ---- seed 10's slow controls with up to 300 steps (decided after seeing them: post hoc)
    print("   -- seed 10, controls that had not reached 95% by step 100, again with up to 300 steps on files that never repeat (post hoc)")
    job = "s2x_seed10_slow_controls"
    print("   " + " | ".join(f"{name}: {short(outcome(read(job, rid)))}" for name, rid in
                             (("A on N's files, p0", "A18_on_Ns_files_long_p0"), ("p1", "A18_on_Ns_files_long_p1"), ("A on wrong-memory files", "A18_wrong_memory_files_long_p0"))))

    # ---- habit or per-fact (rules of 00:00): validity, then habit at 90% or more / per-fact at 60% or less
    print("   -- habit test: after-notes training only on creatures outside the practice files (practice creatures' facts: plain/after notes; others after notes; reading)")
    for job, words in [(f"s6habit_seed{sd}", f"seed {sd}, pilot's step size") for sd in (5, 1)] + [(f"s6hq_seed{sd}", f"seed {sd}, quarter step size") for sd in (1, 7)]:
        g = read(job, "gate_after18")
        if g is None:
            print(f"   {words}: ...")
            continue
        plain, notes, others, reading = g["recall"]["wording1"], g["recall"]["wording3"], g.get("recall_A_other_creatures_after_notes"), g["reading"]
        valid = plain >= 0.95 and (others or 0) >= 0.95 and reading >= 0.95
        verdict = "INVALID (memory not intact)" if not valid else "habit" if notes >= 0.90 else "per-fact" if notes <= 0.60 else "partial carry-over"
        runs = [outcome(read(job, f"habit_knows_its_files_p{p}")) for p in (0, 1)]
        print(f"   {words}: {100 * plain:.0f}/{100 * notes:.0f}; others {100 * (others or 0):.0f}; reading {100 * reading:.0f}; in-file {100 * g['gate']['practice_files']:.0f} -> {verdict}"
              f" | its own files {cell_text(runs)} | N's files {short(outcome(read(job, 'habit_on_Ns_files_p0')))}")

    # ---- the fair swap test (rules of 01:18), its repeat on three more seeds (s5d, rules of 01:47) and the
    #      ingredient check (s5e, rules of 01:47). A look prints: rule on new files / A's facts asked plainly /
    #      after notes, and for the look beside A also how often clash files follow the notes.
    def look_text(r: dict) -> str:
        parts = []
        for k, v in r["cells"].items():
            t = f"{k.replace('_', ' ')}: {100 * v['new_files_right']:.0f}/{100 * v['bare_recall']:.0f}/{100 * v['recall_after_unrelated_notes']:.0f}"
            if k == "beside_A_never_met":
                t += f" (clash files follow the notes {100 * v['clash_follows_notes']:.0f}%, A's own files right {100 * v['practice_files']:.0f}%)"
            parts.append(t)
        return " | ".join(parts) + f" | add-on size {r['size']['total']:.1f}"

    def works_beside_a(r: dict) -> bool:
        a = r["cells"]["beside_A_never_met"]
        return a["new_files_right"] >= 0.90 and a["bare_recall"] >= 0.90 and a["recall_after_unrelated_notes"] >= 0.90

    def swap_block(title: str, stage: str, seeds: tuple[int, ...], built_v: bool) -> None:
        print(f"   -- {title}")
        works = helps = valid_n = scorable = 0
        for seed in seeds:
            job = f"{stage}_seed{seed}_swap_fair"
            v_ok = True
            if built_v:
                g = read(job, "gate_V")
                if g is None:
                    print(f"   seed {seed} third memory V: ...")
                else:
                    v_ok = g["recall_V"] >= 0.95
                    print(f"   seed {seed} third memory V: its own facts {100 * g['recall_V']:.0f}% asked plainly, {100 * g['recall_V_after_notes']:.0f}% after notes,"
                          f" size {g['sizes']['V']['total']:.0f} -> {'intact' if v_ok else 'NOT intact: this seed says nothing'}")
            rot, ctl = read(job, "rotated_long_p0"), read(job, "beside_N_only_long_p0")
            for name, r in (("rotated (N, V, none)", rot), ("matched control, beside N only", ctl)):
                print(f"   seed {seed} {name}: " + ("..." if r is None else look_text(r)))
            if rot and ctl:
                c = rot["cells"]
                valid = v_ok and all(c[k]["new_files_right"] >= 0.95 for k in ("alone", "beside_N", "beside_V"))
                ok = works_beside_a(rot)
                ctl_rule = ctl["cells"]["beside_A_never_met"]["new_files_right"]
                gain = 100 * (c["beside_A_never_met"]["new_files_right"] - ctl_rule)
                valid_n += valid
                works += valid and ok
                can_score = valid and (not built_v or ctl_rule < 0.90)        # the ceiling clause belongs to the rules of 01:47 only
                scorable += can_score
                helps += can_score and gain >= 10
                print(f"   seed {seed}: validity {'passes' if valid else 'FAILS (says nothing about swapping)'} | swap works on this seed: {'yes' if valid and ok else 'no' if valid else 'not scored'}"
                      f" | rotated minus control beside A: {gain:+.0f} points" + ("" if can_score or not valid else " (control already at 90% or more: not scorable)"))
        print(f"   valid on {valid_n} of {len(seeds)} seeds | swap works on {works} of {valid_n} valid | rotation helps by 10 points or more on {helps} of {scorable} scorable")

    swap_block("fair swap test: 450 steps, never-repeating files (rule on new files / A's facts plain / after notes); rule: works on both, helps on both", "s5c", (5, 1), False)
    swap_block("the same test on three more seeds, third memory built per seed; 'replicates' = works on every valid seed, at least two valid", "s5d", (7, 9, 10), True)

    print("   -- which ingredient? two more 450-step runs on the same files (seeds 5 and 1), beside the two already in hand")
    arms = (("N only (in hand)", "s5c", "swap_fair", "beside_N_only_long_p0", ("beside_N",)),
            ("N and none", "s5e", "swap_parts", "rotated_N_none_long_p0", ("alone", "beside_N")),
            ("N and V", "s5e", "swap_parts", "rotated_N_V_long_p0", ("beside_N", "beside_V")),
            ("N, V and none (in hand)", "s5c", "swap_fair", "rotated_long_p0", ("alone", "beside_N", "beside_V")))
    tally = {name: [] for name, *_ in arms}
    for seed in (5, 1):
        for name, stage, suffix, rid, trained_in in arms:
            r = read(f"{stage}_seed{seed}_{suffix}", rid)
            if r is None:
                print(f"   seed {seed} {name}: ...")
                continue
            valid = all(r["cells"][k]["new_files_right"] >= 0.95 for k in trained_in)
            tally[name].append(valid and works_beside_a(r))
            print(f"   seed {seed} {name}: {look_text(r)} -> {'valid' if valid else 'NOT valid'}, {'works' if valid and works_beside_a(r) else 'does not work'} beside the never-met A")
    print("   works beside the never-met memory A, by arm: " + " | ".join(f"{name}: {sum(v)} of {len(v)}" for name, v in tally.items()))

    # ---- dose and damage (rules of 00:32)
    print("   -- how much unknown material practice needs, beside memory A18 (u of each step's 8 files are about creatures A knows nothing of)")
    main_runs = load("s2_seed*")
    readings = {"count like unknown ones": 0, "dead weight": 0, "hurt": 0}
    damage = {"leaves damage": 0, "no lasting damage": 0}
    for seed in (1, 5, 7):
        job = f"s8_seed{seed}_dose_and_damage"
        ctrl = [outcome(main_runs.get((seed, f"A18_on_Ns_files_p{p}"))) for p in (0, 1)]
        if any(o is None or o["first"] is None for o in ctrl):
            print(f"   seed {seed}: the table's control did not learn, no yardstick")
            continue
        t8 = sum(o["first"] for o in ctrl) / 2
        dose = {u: read(job, f"A18_mix_{u}_of_8_unknown_p0") for u in (4, 2, 1)}
        o = {u: outcome(r) for u, r in dose.items()}

        def in_memory(u: int) -> bool:
            """The run ended in the memory: never 95%, its own files answered, plain note-reading under 50%."""
            cell = (dose[u] or {}).get("cells", {}).get("as_trained", {})
            pf = cell.get("practice_files")
            pf = pf["answer"] if isinstance(pf, dict) else pf
            return o[u] is not None and o[u]["first"] is None and (pf or 0) >= 0.90 and cell.get("reading", 1.0) < 0.50

        ratio = {u: (o[u]["first"] / t8 if o[u] and o[u]["first"] is not None else None) for u in (4, 2, 1)}
        label = "..."
        if o[4] and o[2]:
            if (ratio[4] is not None and ratio[4] > 3) or in_memory(4) or in_memory(2):
                label = "hurt"
            elif ratio[4] is not None and ratio[2] is not None and ratio[4] <= 1.5 and ratio[2] <= 1.5:
                label = "count like unknown ones"
            elif ratio[4] is not None and ratio[2] is not None and 1.5 < ratio[4] <= 3 and 3 < ratio[2] <= 6:
                label = "dead weight"
            else:
                label = "none of the three readings"
            if label in readings:
                readings[label] += 1
        dmg = outcome(read(job, "A18_on_Ns_files_after_blocked_run_p0"))
        dmg_txt = "..."
        if dmg:
            r = dmg["first"] / t8 if dmg["first"] is not None else None
            verdict = "leaves damage" if r is None or r > 2 else "no lasting damage" if r <= 1.5 else "unclear"
            if verdict in damage:
                damage[verdict] += 1
            dmg_txt = f"{short(dmg)} = {'never' if r is None else f'{r:.1f} x T8'} -> {verdict}"
        print(f"   seed {seed}: T8 = {t8:.0f} steps | " + " | ".join(f"u={u}: {short(o[u])}" + (f" ({ratio[u]:.1f} x T8)" if ratio[u] is not None else "") for u in (4, 2, 1))
              + f" -> {label} | N's files starting from the blocked run's add-on: {dmg_txt}")
    best = max(readings, key=readings.get)
    print(f"   dose reading that fits at least 2 of 3 seeds: {best if readings[best] >= 2 else 'none'} ({readings})"
          f" | damage: {max(damage, key=damage.get) if max(damage.values()) >= 2 else 'unclear'} ({damage})")


if __name__ == "__main__":
    main()
    swing()
    real()
    both()
    blends()
    mix_practice()
    follow_ups()
