"""
Hindsight Modal chart: one page of figures for the Modal round of the hindsight pilot (2026-12-10 and 11).

WHAT IT DOES
  Reads the result files that hindsight_lab_report.py copied from Modal (runs_modal/out) and writes
  runs_modal/hindsight_modal_chart.html with these figures:
    1. the four corners per seed: how fast the rule is learned when the switched-on memory holds the practice
       files' answers and when it does not (learning curves, one small chart per seed), and the same four
       corners beside memories rebuilt from scratch with a steadier recipe
    2. what decides the outcome: a designed series of in-between memories, then all memories grouped by how
       well their facts survive unrelated notes, and (for memories that do survive) by the in-file check
    3. the same-seed swing: where repeats of the same memorising run end up, per recipe
    4. ways of ending up with both the skill and the facts, per seed
    5. how much unknown material practice needs, and whether a blocked run leaves damage
    6. the same test with knowledge the model already had (usual colours of everyday things)
  Every figure has a "show the numbers" table underneath. Figures whose results are not there yet are left out.
  It also writes runs_modal/hindsight_modal_chart_short.html: the same page drawing only three of the figures
  (the four corners, the ways of ending up with both, and the real-knowledge test).

WHY
  The round produced several hundred runs. The page shows the pre-registered comparisons at a glance, with the
  exact numbers one click away, so nothing has to be read off a log.

HOW TO RUN
    .venv/bin/python hindsight_lab_report.py fetch      (copies the results from Modal first)
    .venv/bin/python hindsight_modal_chart.py

WHAT IT CHANGES
  Writes the two HTML files named above. Read-only otherwise: nothing is sent to Modal, nothing is paid for.
"""
import json
from pathlib import Path

from hindsight_table import OUT, SEEDS, load, outcome, read, short, states

HERE = Path(__file__).parent
REAL_SEEDS = {1: "crate", 2: "shelf", 4: "tag", 9: "month"}      # real-knowledge seeds and their deciding label


def pc(x: float | None) -> float | None:
    return None if x is None else round(100 * x, 1)


def steps_text(outs: list[dict | None]) -> str:
    """'never (9%), 34' style list of when each practice run first reached 95%."""
    return ", ".join(("step " + str(o["first"])) if o["first"] is not None else f"never ({100 * o['end']:.0f}%)" for o in outs if o)


def corners(runs: dict) -> list[dict]:
    """Figure 1: per seed, the learning curve of each practice run of the four corners (long-round memories)."""
    out = []
    spec = (("Memory A on its own files", True, "A18_knows_its_files"), ("Memory N on its own files", True, "N18_knows_its_files"),
            ("Memory A on N's files", False, "A18_on_Ns_files"), ("Memory N on A's files", False, "N18_on_As_files"))
    for seed in SEEDS:
        cells = []
        for name, holds, rid in spec:
            rs = [runs.get((seed, f"{rid}_p{p}")) for p in (0, 1)]
            cells.append({"name": name, "holds": holds, "runs": [
                None if r is None else {"curve": sorted((int(k), round(100 * v, 1)) for k, v in r["curve"].items()),
                                        "first": r["first_step_at_95"], "end": pc(r["end_new_files"]["answer"])} for r in rs]})
        law = next((r["law"] for (s, _), r in runs.items() if s == seed), None)
        if law and any(r for c in cells for r in c["runs"]):
            out.append({"seed": seed, "law": law, "cells": cells})
    return out


def memory_states(runs: dict) -> list[dict]:
    """Figure 2: every memory state that practice was run beside on the files it holds the answers to, with its
    read-outs before practice and how many of those practice runs never found the rule."""
    rows: list[dict] = []

    def add(seed: int, label: str, plain: float | None, after: float | None, in_file: float | None, outs: list[dict | None]) -> None:
        done = [o for o in outs if o]
        if done and after is not None:
            # a memory whose own facts are gone (asked plainly under 90%) was destroyed during its build: it is
            # listed in the table and left out of the bars, because it does not hold the answers
            rows.append({"seed": seed, "label": label, "plain": pc(plain), "after_notes": pc(after), "in_file": pc(in_file), "n": len(done),
                         "failed": sum(o["kind"] != "learned" for o in done), "blocked": sum(o["kind"] == "blocked" for o in done),
                         "runs": steps_text(done), "valid": plain is None or plain >= 0.90})

    def gate(job: str, name: str, who: str = "A") -> tuple[float | None, float | None, float | None]:
        g = read(job, name)
        if g is None:
            return None, None, None
        if who == "A":
            return g["recall"]["wording1"], g["recall"]["wording3"], g["gate"]["practice_files"]
        return g.get("recall_N"), g.get("recall_N_after_notes"), g.get("knownN_files_right")

    for seed in SEEDS:
        st = states(seed)
        for k in (14, 15, 16, 17, 18):
            if k in st["A"]:
                s = st["A"][k]
                add(seed, f"memory A after round {k}", s["plain"], s["after_notes"], s["in_file"], [outcome(runs.get((seed, f"A{k}_knows_its_files_p{p}"))) for p in (0, 1, 2)])
        for k in (14, 18):
            if k in st["N"]:
                s = st["N"][k]
                in_file = gate(f"s2_seed{seed}_{'bare' if k == 14 else 'N18'}", f"gate_N{k}", "N")[2]
                add(seed, f"memory N after round {k}", s["plain"], s["after_notes"], in_file, [outcome(runs.get((seed, f"N{k}_knows_its_files_p{p}"))) for p in (0, 1, 2)])
        # the rebuilt memories (stable recipe) and their one practice run each
        for who, tag in (("A", "Aq"), ("N", "Nq")):
            add(seed, f"memory {who}, rebuilt with a quarter of the step size", *gate(f"s7_seed{seed}_{who}", f"gate_{who}_quarter", who),
                [outcome(read(f"s7_seed{seed}_{who}", f"{tag}_knows_its_files_p0"))])
        add(seed, "memory A, rebuilt with half the step size", *gate(f"s7h_seed{seed}_A_half", "gate_A_half"),
            [outcome(read(f"s7h_seed{seed}_A_half", f"Ah_knows_its_files_p{p}")) for p in (0, 1)])
        # memory whose after-notes training left out the practice creatures
        add(seed, "memory A, after-notes training on other creatures only", *gate(f"s6habit_seed{seed}", "gate_after18"),
            [outcome(read(f"s6habit_seed{seed}", f"habit_knows_its_files_p{p}")) for p in (0, 1)])
        add(seed, "memory A, after-notes training on other creatures only (quarter step size)", *gate(f"s6hq_seed{seed}", "gate_after18"),
            [outcome(read(f"s6hq_seed{seed}", f"habit_knows_its_files_p{p}")) for p in (0, 1)])
        # mixes of two saved states, where practice beside them has run
        for r in (15, 16):
            # the first mixes (shares 20 to 80%) and the finer ones near the bare-facts end (4 to 16%)
            for stage, name in (("s3blend", f"blend_14_to_{r}"), ("s3blendf", f"blend_14_to_{r}_fine")):
                for x in (read(f"{stage}_seed{seed}", name) or {}).get("rows", []):
                    tag = f"mix{r}_{round(100 * x['share']):03d}"
                    add(seed, f"memory A, {round(100 * x['share'])}% of the way from round 14 to round {r}", x["plain"], x["after_notes"], x["in_file"],
                        [outcome(read(f"s3p_seed{seed}", f"{tag}_knows_its_files_p{p}")) for p in (0, 1)])
    # seed 5 extras: the two RunPod states, the two half-recipes, the gentler step sizes and full precision
    add(5, "memory A, RunPod 'strong' state", *gate("canary_seed5", "gate_strong"), [outcome(read("s0_strong_known", f"knows_known_files_p{p}")) for p in (0, 1, 2)])
    add(5, "memory A, RunPod 'weak' state", *gate("canary_seed5", "gate_weak"), [outcome(read("s0_weak", f"knows_known_files_p{p}")) for p in (0, 1)])
    for recipe, words in (("notes_only", "one round of facts asked after unrelated notes"), ("reading_only", "one round of reading examples")):
        add(5, f"memory A, bare facts plus {words}", *gate("s1h_halves", f"gate_{recipe}"), [outcome(read("s1h_halves", f"{recipe}_knows_its_files_p0"))])
    for label, words in (("half_step", "half the step size"), ("quarter_step", "a quarter of the step size"), ("full_precision", "full precision")):
        rep = read(f"s1t3_{label}", f"{label}_rep1")
        if rep:
            last = rep["rounds"][-1]
            add(5, f"memory A, long rounds with {words}", last["recall"]["wording1"], last["recall"]["wording3"], last["gate"]["practice_files"],
                [outcome(read(f"s1t3_{label}", f"{label}_knows_its_files_p{p}")) for p in (0, 1)])
    return rows


def rebuilt_rows() -> dict:
    """Figure 1, second part: the four corners beside memories rebuilt from scratch (a quarter of the long
    rounds' step size), one practice run each."""
    spec = (("Memory A on its own files", True, "A", "Aq_knows_its_files_p0"), ("Memory N on its own files", True, "N", "Nq_knows_its_files_p0"),
            ("Memory A on N's files", False, "A", "Aq_on_Ns_files_p0"), ("Memory N on A's files", False, "N", "Nq_on_As_files_p0"))
    rows = []
    for name, holds, who, rid in spec:
        cells = {}
        for seed in SEEDS:
            o = outcome(read(f"s7_seed{seed}_{who}", rid))
            cells[str(seed)] = None if o is None else {"value": pc(o["end"]), "holds": holds, "note": steps_text([o]),
                                                       "short": "never" if o["first"] is None else f"step {o['first']}"}
        if any(cells.values()):
            rows.append({"name": name, "cells": cells})
    return {"seeds": [str(x) for x in SEEDS], "rows": rows}


def series_rows(runs: dict) -> dict:
    """Figure 2, first part: the designed series. Memory A moved step by step from its bare-facts state towards
    its state after the first long rounds (mixes picked by the rule in hindsight_specs.chosen_mixes), with the
    two ends of the path, for the three seeds of the series. One cell per seed and level, every run kept."""
    import hindsight_specs as hs

    levels = ["bare facts", "near 50%", "near 60%", "near 70%", "near 80%", "near 90%", "after round 15"]
    seeds, has_mix = [], False
    for seed in (5, 7, 9):
        st, cells = states(seed)["A"], {}

        def put(key: str, after: float, outs: list[dict | None]) -> None:
            done = [o for o in outs if o]
            if done:
                cells[key] = {"after_notes": pc(after), "n": len(done), "failed": sum(o["kind"] != "learned" for o in done),
                              "runs": [{"learned": o["kind"] == "learned", "first": o["first"], "end": pc(o["end"])} for o in done], "text": steps_text(done)}

        if 14 in st:
            put("bare facts", st[14]["after_notes"], [outcome(runs.get((seed, f"A14_knows_its_files_p{p}"))) for p in (0, 1, 2)])
        for target, x in hs.chosen_mixes(seed):
            tag = f"mix{x['round']}_{round(100 * x['share']):03d}"
            put(f"near {target}%", x["after_notes"], [outcome(read(f"s3p_seed{seed}", f"{tag}_knows_its_files_p{p}")) for p in (0, 1)])
            has_mix = has_mix or f"near {target}%" in cells
        if 15 in st:
            put("after round 15", st[15]["after_notes"], [outcome(runs.get((seed, f"A15_knows_its_files_p{p}"))) for p in (0, 1, 2)])
        # how fast this seed finds the rule beside the bare-facts memory on files that memory knows nothing of
        ctrl = outcome(runs.get((seed, "A14_on_Ns_files_p0")))
        seeds.append({"seed": seed, "cells": cells, "control": None if ctrl is None else ctrl["first"]})
    return {"levels": levels, "seeds": seeds if has_mix else []}


def dose_rows(runs: dict) -> dict:
    """Figure 5: beside memory A (after round 18), practice batches with u of 8 files about creatures the memory
    knows nothing of; and practice on N's files starting from the add-on that a blocked run left behind."""
    def s8(seed: int, rid: str) -> dict | None:
        return outcome(read(f"s8_seed{seed}_dose_and_damage", rid))

    levels = (("None of the 8 files (all are files it holds the answers to)", lambda sd: [outcome(runs.get((sd, "A18_knows_long_p0")))]),
              ("1 of 8 files", lambda sd: [s8(sd, "A18_mix_1_of_8_unknown_p0")]),
              ("2 of 8 files", lambda sd: [s8(sd, "A18_mix_2_of_8_unknown_p0")]),
              ("4 of 8 files", lambda sd: [s8(sd, "A18_mix_4_of_8_unknown_p0")]),
              ("All 8 files (the table's control, two runs)", lambda sd: [outcome(runs.get((sd, f"A18_on_Ns_files_p{p}"))) for p in (0, 1)]),
              ("All 8 files, starting from the add-on a blocked run left behind", lambda sd: [s8(sd, "A18_on_Ns_files_after_blocked_run_p0")]))
    seeds = (1, 5, 7)
    rows = []
    for name, get in levels:
        cells = {}
        for seed in seeds:
            outs = [o for o in get(seed) if o]
            cells[str(seed)] = None if not outs else {"value": pc(sum(o["end"] for o in outs) / len(outs)), "note": steps_text(outs),
                                                      "short": ", ".join("never" if o["first"] is None else f"step {o['first']}" for o in outs)}
        rows.append({"name": name, "cells": cells})
    has = any(r["cells"][str(sd)] for r in rows[1:4] for sd in seeds)
    return {"seeds": [str(x) for x in seeds], "rows": rows if has else []}


def swing_rows() -> list[dict]:
    """Figure 3: for each way of running the long rounds from the same saved state, where each repeat ended on
    the in-file check, whether the two repeats agreed digit for digit, and whether the memory survived."""
    spec = (("Pilot's step size (four repeats)", [("s1trigger_exact_on", "old_recipe"), ("s1trigger_exact_off", "old_recipe")]),
            ("Half the step size", [("s1t3_half_step", "half_step")]),
            ("A quarter of the step size", [("s1t3_quarter_step", "quarter_step")]),
            ("Pilot's step size, the non-repeating routine switched off", [("s1t2_plain_attention", "plain_attention")]),
            ("Pilot's step size, full precision", [("s1t3_full_precision", "full_precision")]))
    rows = []
    for name, sources in spec:
        ends, plain, gaps, exact = [], [], [], []
        for job, label in sources:
            a, b = read(job, f"{label}_rep1"), read(job, f"{label}_rep2")
            for r in (a, b):
                if r and len(r["rounds"]) == 4:
                    ends.append(pc(r["rounds"][-1]["gate"]["practice_files"]))
                    plain.append(pc(r["rounds"][-1]["recall"]["wording1"]))
            if a and b:
                g = [max(abs(x - y) for x, y in zip(ra["step_losses"], rb["step_losses"])) for ra, rb in zip(a["rounds"], b["rounds"])]
                gaps.append(round(max(g), 3))
                exact.append(max(g) == 0)
        if ends:
            rows.append({"name": name, "ends": ends, "plain": plain, "largest_gap": max(gaps) if gaps else None,
                         "exact": bool(exact) and all(exact), "memory_ok": min(plain) >= 95})
    return rows


def both_rows(runs: dict) -> dict:
    """Figure 4: after each way of combining practice and knowledge, the rule on new files and memory A's facts."""
    def cell(c: dict | None, note: str = "") -> dict | None:
        return None if not c else {"rule": pc(c["new_files_right"]), "facts": pc(c["bare_recall"]), "after_notes": pc(c["recall_after_unrelated_notes"]), "note": note}

    def cells_of(r: dict | None, name: str) -> dict | None:
        return None if r is None else (r.get("cells") or {}).get(name)

    def swap_run(s: int, rid: str) -> dict | None:
        # the fair swap test ran on seeds 5 and 1 first (s5c) and then on three more seeds (s5d)
        return cells_of(read(f"s5c_seed{s}_swap_fair", rid) or read(f"s5d_seed{s}_swap_fair", rid), "beside_A_never_met")

    def clash(c: dict | None) -> str:
        return "" if not c or c.get("clash_follows_notes") is None else f"clash files follow the notes {pc(c['clash_follows_notes']):.0f}%"

    rows = []
    # (group heading or None, row name, how to get the look for a seed)
    methods = (
        ("The memory is switched on during practice", "Practice on the files it holds the answers to", lambda s: cells_of(runs.get((s, "A18_knows_its_files_p0")), "as_trained")),
        (None, "Practice on files it knows nothing about", lambda s: cells_of(runs.get((s, "A18_on_Ns_files_p0")), "as_trained")),
        (None, "Its facts erased during practice, eraser switched off afterwards", lambda s: cells_of(read(f"s2_seed{s}_controls", "A18_erased_p0"), "eraser_off")),
        ("The memory is out during practice and switched on afterwards", "Beside one other memory, stopped once the rule works", lambda s: cells_of(read(f"s2r_seed{s}", "never_knew_p0_under_each_memory"), "beside_A")),
        (None, "Beside one other memory, 450 steps", lambda s: swap_run(s, "beside_N_only_long_p0")),
        (None, "One other memory and no memory taking turns, 450 steps", lambda s: cells_of(read(f"s5e_seed{s}_swap_parts", "rotated_N_none_long_p0"), "beside_A_never_met")),
        (None, "Two other memories taking turns, 450 steps", lambda s: cells_of(read(f"s5e_seed{s}_swap_parts", "rotated_N_V_long_p0"), "beside_A_never_met")),
        (None, "Two other memories and no memory taking turns, 450 steps", lambda s: swap_run(s, "rotated_long_p0")),
        ("The skill is learned first, with no memory; the facts are memorised afterwards", "Plain memorising", lambda s: cells_of(read(f"s5a_seed{s}_after_skill", "cells_after_skill"), "skill_and_facts")),
        (None, "Memorising while rehearsing its own answers", lambda s: cells_of(read(f"s5a_seed{s}_after_skill_rehearsed", "cells_after_skill_rehearsed"), "skill_and_facts")))
    pending = None
    for group, name, get in methods:
        pending = group or pending
        looks = {str(s): get(s) for s in SEEDS}
        cells = {k: cell(c, clash(c)) for k, c in looks.items()}
        if any(cells.values()):
            rows.append({"name": name, "cells": cells, "group": pending})
            pending = None
    return {"seeds": [str(s) for s in SEEDS], "rows": rows}


def real_rows() -> dict:
    """Figure 5: real knowledge. Per arm and seed: the score on new unknown things at the end of practice (mean of
    the runs) and when each run first reached 95%."""
    def one(job: str, name: str) -> dict | None:
        r = read(job, name)
        if r is None:
            return None
        return {"first": r["first_step_at_95"], "end": r["after"]["rule_on_new_unknown_things"]}

    arms = (("Untouched model: things with a usual colour", "untouched", ["real_known_seed{s}_p0", "real_known_seed{s}_p1"]),
            ("Untouched model: same things, notes point to another colour", "untouched", ["real_wrong_memory_seed{s}_p0"]),
            ("Untouched model: things with no usual colour", "untouched", ["real_unknown_seed{s}_p0"]),
            ("Untouched model: third whose colour survives notes best", "untouched", ["real_known_hi_seed{s}_p0"]),
            ("Untouched model: third whose colour survives notes worst", "untouched", ["real_known_lo_seed{s}_p0"]),
            ("With the tune-up: the half it was trained on", "tuned", ["real_tuned_g1_seed{s}_p0", "real_tuned_g1_seed{s}_p1"]),
            ("With the tune-up: the half it never saw", "tuned", ["real_tuned_g2_seed{s}_p0", "real_tuned_g2_seed{s}_p1"]),
            ("With the tune-up: things with no usual colour", "tuned", ["real_tuned_unknown_seed{s}_p0"]))
    rows = []
    for name, kind, ids in arms:
        cells = {}
        for s in REAL_SEEDS:
            rs = [o for o in (one(f"s4b_seed{s}_{kind}", i.format(s=s)) for i in ids) if o]
            cells[str(s)] = None if not rs else {"value": pc(sum(o["end"] for o in rs) / len(rs)), "note": steps_text(rs),
                                                 "short": ", ".join(str(o["first"]) if o["first"] is not None else "never" for o in rs)}
        if any(cells.values()):
            rows.append({"name": name, "cells": cells})
    return {"seeds": [str(s) for s in REAL_SEEDS], "labels": {str(s): f"Seed {s}, {v} decides" for s, v in REAL_SEEDS.items()}, "rows": rows}


TEXT = {
    "title1": "The memory that holds the practice files' answers is the one that never finds the rule",
    "sub1": "Share of 100 brand-new case files answered correctly, measured during practice. Each small chart is one seed (one hidden rule, "
            "two memories built from scratch). Two practice runs per line colour and memory. A blind guess scores 10% (thin line).",
    "holds": "the switched-on memory holds these files' answers", "ctrl": "the switched-on memory knows nothing about these files",
    "axis1": "practice steps (8 case files per step); a run stops 20 steps after it first reaches 95%",
    "title1b": "The result repeats beside memories rebuilt from scratch with a steadier recipe",
    "sub1b": "Both memories of every seed were built again (long rounds at a quarter of the step size) and practice was run once per corner. "
             "Bar: share of 300 brand-new files right at the end of practice. Under it: when the run first reached 95%.",
    "title2s": "Moving a memory step by step: each seed has its own turning point",
    "sub2s": "Memory A was mixed, weight by weight, between its bare-facts state and its state after the first long rounds, at shares "
             "picked by a rule fixed beforehand. Each dot is one practice run on the files that memory holds the answers to. "
             "\"notes\" is how often the memory's facts are still right after unrelated notes, measured before practice.",
    "dotFail": "the run never reached 95% on new files",
    "dotOk": "the run found the rule",
    "title2": "Every memory whose facts survive notes 95% of the time blocked practice; below that it depends on the seed",
    "sub2": "Each bar pools the practice runs beside memories of one group, always on the files the memory holds the answers to. "
            "Left: every memory of the round, grouped by how often its facts are still right after unrelated notes. Right: only memories at 95% or more "
            "on that read-out, grouped by how often they answer a whole case file from memory before practice.",
    "left2": "Facts still right after unrelated notes", "right2": "In-file check (memories at 95% or more on the left)",
    "axis2": "share of practice runs that never reached 95% on new files",
    "title3": "Why the same recipe gave different memories: one routine that does not repeat, and steps that were too large",
    "sub3": "Seed 5. Every repeat starts from the same saved state after the bare-fact rounds. Each dot is where one repeat ended on the "
            "in-file check (share of its own case files answered from memory) after the last of the four long rounds.",
    "title4": "Ways of ending up with both the skill and the facts",
    "sub4": "After each procedure, with memory A switched on: the rule on 300 brand-new files (first bar) and memory A's facts asked plainly (second bar). "
            "Under the bars: the same facts asked after unrelated notes. The practice files are always the ones memory A holds the answers to, except in the second row.",
    "rule": "rule on new files", "facts": "facts asked plainly",
    "title5": "Knowledge the model already had (usual colours of everyday things) mostly did not block practice; after a tune-up it mostly did",
    "sub5": "Practice on a hidden rule for colours. Bar: score on new things with no usual colour after practice (mean of the runs in the cell). "
            "The note says when each run first reached 95%. The tune-up trains the model to keep its usual colours when other notes are on the page. "
            "Untouched model: 7 of 8 runs on known things found the rule; seed 1 is the exception (one run stalled, and the third of things whose "
            "colours survive notes best never got there). With the tune-up, on each half: 6 of 8 runs never found the rule "
            "(5 ended at 30% or less, 1 stalled near 60%).",
    "title6": "Half the practice files unknown was always enough; one in eight usually was not",
    "sub6": "Beside memory A (after round 18). Each practice step has 8 files; the row says how many of them are about creatures the memory "
            "knows nothing of. Bar: share of 300 brand-new files right at the end of practice (up to 300 steps). Under it: when the run first reached 95%.",
}

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hindsight pilot, Modal round</title>
<style>
  /* Series colours: the app's own chart colours (checked with the palette validator for the first chart page).
     In dark mode the app's second colour is too light for the validator's band, so a darker step is used. */
  :root { --s1: var(--chart-1); --s2: var(--chart-2); }
  @media (prefers-color-scheme: dark) { :root { --s2: #0d9488; } }
  .hz { font-family: var(--font-sans); color: var(--foreground); font-size: 13px; line-height: 1.45; position: relative; }
  .hz figure { margin: 0 0 34px; position: relative; }
  .hz h3 { font-size: 14px; font-weight: 600; margin: 0 0 2px; }
  .hz .sub { color: var(--muted-foreground); font-size: 12px; margin: 0 0 10px; max-width: 78ch; }
  .hz .legend { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: 0 0 10px; font-size: 12px; }
  .hz .key { display: inline-block; width: 16px; border-top: 2px solid; border-radius: 1px; vertical-align: middle; margin-right: 6px; }
  .hz .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; vertical-align: -1px; margin-right: 6px; }
  .hz .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(208px, 1fr)); gap: 18px 14px; }
  .hz .grid.two { grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 18px 26px; }
  .hz .panel { min-width: 0; }
  .hz .ttl { font-size: 12px; font-weight: 600; margin: 0 0 4px; }
  .hz .ttl small, .hz .bt thead small { font-weight: 400; color: var(--muted-foreground); font-size: 12px; }
  .hz svg { display: block; width: 100%; overflow: visible; outline: none; }
  .hz svg:focus-visible, .hz .bt td:focus-visible { outline: 2px solid var(--ring); outline-offset: 2px; border-radius: 4px; }
  .hz svg text { font-family: var(--font-sans); font-size: 11px; fill: var(--muted-foreground); font-variant-numeric: tabular-nums; }
  .hz svg text.val { fill: var(--foreground); font-weight: 600; }
  .hz .axis { color: var(--muted-foreground); font-size: 11px; text-align: center; margin: 4px 0 0; }
  .hz .tip { position: absolute; pointer-events: none; display: none; z-index: 2; background: var(--popover); color: var(--foreground);
             border: 1px solid var(--border); border-radius: 6px; padding: 6px 9px; font-size: 12px; white-space: nowrap;
             box-shadow: 0 2px 10px rgba(0, 0, 0, .14); }
  .hz .tip .hd { color: var(--muted-foreground); margin-bottom: 3px; }
  .hz .tip .r { display: flex; align-items: center; gap: 6px; }
  .hz .tip .r b { font-weight: 600; min-width: 34px; text-align: right; font-variant-numeric: tabular-nums; }
  .hz .tip .r span.nm { color: var(--muted-foreground); }
  .hz details { margin: 10px 0 0; font-size: 12px; }
  .hz details .sub { margin: 8px 0 0; }
  .hz summary { cursor: pointer; color: var(--muted-foreground); width: fit-content; }
  .hz .scroll { overflow-x: auto; margin-top: 8px; }
  .hz table.num { border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  .hz table.num th, .hz table.num td { padding: 3px 10px 3px 0; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }
  .hz table.num th { font-weight: 600; } .hz table.num th:first-child, .hz table.num td:first-child { text-align: left; }
  .hz table.num thead th { color: var(--muted-foreground); font-weight: 400; }
  /* tables whose cells carry small bars or dots */
  .hz table.bt { border-collapse: collapse; width: 100%; table-layout: fixed; font-size: 12px; min-width: 520px; }
  .hz .bt th, .hz .bt td { padding: 7px 10px 7px 0; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
  .hz .bt thead th { font-weight: 600; padding-bottom: 5px; } .hz .bt thead small { display: block; }
  .hz .bt th[scope=row] { font-weight: 400; width: 30%; min-width: 104px; }
  .hz .bt .cell { display: flex; align-items: center; gap: 6px; margin-bottom: 2px; }
  .hz .bt .track { flex: 1 1 auto; height: 10px; min-width: 16px; border-left: 1px solid var(--border); }
  .hz .bt .bar { height: 10px; border-radius: 0 4px 4px 0; }
  .hz .bt .v { flex: 0 0 34px; text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }
  .hz .bt .n { display: block; color: var(--muted-foreground); font-size: 11px; margin-top: 1px; }
  .hz .bt tr.grp th { font-weight: 600; font-size: 12px; padding: 14px 0 4px; border-bottom: 1px solid var(--border); }
  .hz .legend .dotkey { display: inline-flex; align-items: center; gap: 6px; flex: 0 0 auto; white-space: nowrap; }
  .hz .bt td:hover .bar, .hz .bt td:focus .bar { opacity: .8; }
</style>
</head>
<body>
<div class="hz" id="hz"></div>
<script>
const DATA = __DATA__;
const T = DATA.text;
const NS = 'http://www.w3.org/2000/svg';
const root = document.getElementById('hz');
const C1 = 'var(--s1)', C2 = 'var(--s2)';

// Small helpers: make an HTML or SVG element with attributes and text (text is always set as plain text).
function el(tag, attrs, text) { const e = document.createElement(tag); for (const k in (attrs || {})) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; }
function sv(tag, attrs, text) { const e = document.createElementNS(NS, tag); for (const k in (attrs || {})) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; }
const pct = v => (v == null ? 'n/a' : Math.round(v) + '%');
const pct1 = v => (Math.round(v * 10) / 10) + '%';      // one decimal where it matters (two repeats half a point apart)
function head(fig, title, sub) { fig.appendChild(el('h3', null, title)); fig.appendChild(el('p', { class: 'sub' }, sub)); }
function legend(fig, items, cls) {
  const lg = el('div', { class: 'legend' });
  for (const [color, name] of items) { const it = el('span'); const k = el('span', { class: cls || 'key' }); if (cls) k.style.background = color; else k.style.borderTopColor = color; it.appendChild(k); it.appendChild(document.createTextNode(name)); lg.appendChild(it); }
  fig.appendChild(lg);
}

// One shared read-out box per figure: beside the pointed-at spot (right if it fits, else left); if neither
// side fits, above it. Kept inside the figure's edges.
function makeTip(fig) {
  const tip = el('div', { class: 'tip', role: 'status' }); fig.appendChild(tip);
  return {
    show(hd, rows, pageX, pageY, aboveY) {
      tip.textContent = '';
      tip.appendChild(el('div', { class: 'hd' }, hd));
      for (const [color, value, name] of rows) {
        const r = el('div', { class: 'r' });
        if (color) { const k = el('span', { class: 'key' }); k.style.borderTopColor = color; r.appendChild(k); }
        r.appendChild(el('b', null, value)); r.appendChild(el('span', { class: 'nm' }, name)); tip.appendChild(r);
      }
      tip.style.display = 'block';
      const box = fig.getBoundingClientRect(), cx = pageX - box.left, w = tip.offsetWidth;
      let left = cx + 12, top = pageY - box.top;
      if (left + w > box.width) left = cx - 12 - w;
      if (left < 0) { left = Math.max(0, Math.min(cx - w / 2, box.width - w)); top = aboveY - box.top - tip.offsetHeight - 6; }
      tip.style.left = left + 'px'; tip.style.top = top + 'px';
    },
    hide() { tip.style.display = 'none'; }
  };
}

// A plain table of numbers behind a "show the numbers" toggle: the no-hover twin of a figure.
function numbersTable(fig, label, headRow, rows, note) {
  const det = el('details'); det.appendChild(el('summary', null, label));
  const wrap = el('div', { class: 'scroll' }); const tb = el('table', { class: 'num' }); wrap.appendChild(tb); det.appendChild(wrap);
  const thead = el('thead'), tr0 = el('tr'); for (const c of headRow) tr0.appendChild(el('th', null, c)); thead.appendChild(tr0); tb.appendChild(thead);
  const body = el('tbody'); tb.appendChild(body);
  for (const r of rows) { const tr = el('tr'); for (const c of r) tr.appendChild(el('td', null, c)); body.appendChild(tr); }
  if (note) det.appendChild(el('p', { class: 'sub' }, note));
  fig.appendChild(det);
}
const when = r => (r.first == null ? 'never (' + pct(r.end) + ')' : 'step ' + r.first);

// FIGURE 1: one line chart per seed; colour says whether the switched-on memory holds the files' answers.
function curvesFigure() {
  if (!DATA.corners.length) return;
  const fig = el('figure'); head(fig, T.title1, T.sub1);
  legend(fig, [[C1, T.holds], [C2, T.ctrl]]);
  const grid = el('div', { class: 'grid' }); fig.appendChild(grid);
  const tip = makeTip(fig);
  const H = 190, M = { l: 30, r: 12, t: 8, b: 20 }, xmax = 100;
  for (const sd of DATA.corners) {
    const panel = el('div', { class: 'panel' });
    const ttl = el('p', { class: 'ttl' }, 'Seed ' + sd.seed + ' '); ttl.appendChild(el('small', null, sd.law + ' rule')); panel.appendChild(ttl);
    const said = sd.cells.map(c => c.name + ': ' + c.runs.filter(Boolean).map(when).join(', ')).join('. ');
    const svg = sv('svg', { height: H, tabindex: 0, role: 'img', 'aria-label': 'Seed ' + sd.seed + ', ' + sd.law + ' rule. First step at 95%: ' + said + '. Arrow keys step through the practice steps.' });
    panel.appendChild(svg); grid.appendChild(panel);
    const lines = sd.cells.flatMap(c => c.runs.filter(Boolean).map(r => ({ color: c.holds ? C1 : C2, pts: r.curve })));
    const steps = [...new Set(lines.flatMap(l => l.pts.map(p => p[0])))].sort((a, b) => a - b);
    let at = null;
    function draw() {
      const W = panel.clientWidth; if (!W) return;
      svg.textContent = ''; svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
      const x = s => M.l + (W - M.l - M.r) * s / xmax, y = v => H - M.b - (H - M.t - M.b) * v / 100;
      for (const v of [0, 25, 50, 75, 100]) {
        svg.appendChild(sv('line', { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: 'var(--border)', 'stroke-width': 1 }));
        svg.appendChild(sv('text', { x: M.l - 6, y: y(v) + 4, 'text-anchor': 'end' }, v === 100 ? '100%' : v));
      }
      svg.appendChild(sv('line', { x1: M.l, x2: W - M.r, y1: y(10), y2: y(10), stroke: 'var(--muted-foreground)', 'stroke-width': 1, opacity: .55 }));
      for (let s = 0; s <= xmax; s += 25) svg.appendChild(sv('text', { x: x(s), y: H - 4, 'text-anchor': s === 0 ? 'start' : 'middle' }, s));
      for (const l of lines) {
        svg.appendChild(sv('path', { d: l.pts.map((p, j) => (j ? 'L' : 'M') + x(p[0]).toFixed(1) + ' ' + y(p[1]).toFixed(1)).join(''), fill: 'none', stroke: l.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
        const last = l.pts[l.pts.length - 1];
        svg.appendChild(sv('circle', { cx: x(last[0]), cy: y(last[1]), r: 4, fill: l.color, stroke: 'var(--background)', 'stroke-width': 2 }));
      }
      const hover = sv('g', { 'pointer-events': 'none' }); svg.appendChild(hover);
      const hit = sv('rect', { x: M.l - 8, y: 0, width: W - M.l - M.r + 16, height: H, fill: 'transparent' }); svg.appendChild(hit);
      function show(k) {                                 // crosshair at one practice step; one read-out row per memory-and-files cell
        at = Math.max(0, Math.min(steps.length - 1, k)); const s = steps[at]; hover.textContent = '';
        hover.appendChild(sv('line', { x1: x(s), x2: x(s), y1: M.t, y2: H - M.b, stroke: 'var(--muted-foreground)', 'stroke-width': 1 }));
        const rows = [];
        for (const c of sd.cells) {
          const vals = [];
          for (const r of c.runs.filter(Boolean)) {
            const upto = r.curve.filter(p => p[0] <= s); const p = upto.length ? upto[upto.length - 1] : r.curve[0];
            hover.appendChild(sv('circle', { cx: x(p[0]), cy: y(p[1]), r: 4, fill: c.holds ? C1 : C2, stroke: 'var(--background)', 'stroke-width': 2 }));
            vals.push(pct(p[1]));
          }
          if (vals.length) rows.push([c.holds ? C1 : C2, vals.join(' · '), c.name]);
        }
        const box = svg.getBoundingClientRect();
        tip.show('Seed ' + sd.seed + ' · after ' + s + ' practice steps (a finished run keeps its last score)', rows, box.left + x(s), box.top + M.t, box.top);
      }
      function clear() { hover.textContent = ''; tip.hide(); }
      hit.addEventListener('pointermove', ev => { const box = svg.getBoundingClientRect(); const s = (ev.clientX - box.left - M.l) / (W - M.l - M.r) * xmax; show(steps.reduce((b, q, j) => Math.abs(q - s) < Math.abs(steps[b] - s) ? j : b, 0)); });
      hit.addEventListener('pointerleave', clear);
      svg.onfocus = () => show(at == null ? steps.length - 1 : at); svg.onblur = clear;
      svg.onkeydown = ev => { if (ev.key === 'ArrowLeft') { show((at == null ? steps.length : at) - 1); ev.preventDefault(); } if (ev.key === 'ArrowRight') { show((at == null ? -1 : at) + 1); ev.preventDefault(); } };
    }
    draw(); new ResizeObserver(draw).observe(panel);
  }
  fig.appendChild(el('p', { class: 'axis' }, T.axis1));
  const rows = DATA.corners.flatMap(sd => sd.cells.map(c => ['Seed ' + sd.seed + ' (' + sd.law + ')', c.name, c.holds ? 'yes' : 'no'].concat([0, 1].map(i => c.runs[i] ? when(c.runs[i]) : 'not run'))));
  numbersTable(fig, 'Show the numbers as a table', ['Seed', 'Memory and files', 'Memory holds the answers?', 'First run: reached 95% at', 'Second run'], rows,
    '"never (9%)" means the run did not reach 95% on new files within 100 steps and ended at 9%.');
  root.appendChild(fig);
}

// FIGURE 2: two bar panels. Each bar pools the practice runs beside the memories of one group.
function binsFigure() {
  const ALL = DATA.states; if (!ALL.length) return;
  const S = ALL.filter(s => s.valid);                 // memories destroyed during their build are listed, not counted
  const fig = el('figure'); head(fig, T.title2, T.sub2);
  const grid = el('div', { class: 'grid two' }); fig.appendChild(grid);
  const tip = makeTip(fig);
  const edges = [[0, 45, 'under 45%'], [45, 60, '45 to 60%'], [60, 80, '60 to 80%'], [80, 95, '80 to 95%'], [95, 101, '95% or more']];
  const edges2 = [[0, 20, 'under 20%'], [20, 40, '20 to 40%'], [40, 60, '40 to 60%'], [60, 80, '60 to 80%'], [80, 101, '80% or more']];
  const panels = [[T.left2, edges, S, s => s.after_notes], [T.right2, edges2, S.filter(s => s.after_notes >= 95 && s.in_file != null), s => s.in_file]];
  const H = 200, M = { l: 34, r: 8, t: 22, b: 34 };
  for (const [title, bins, states, key] of panels) {
    const groups = bins.map(([lo, hi, name]) => { const g = states.filter(s => key(s) >= lo && key(s) < hi); return { name, states: g, n: g.reduce((a, s) => a + s.n, 0), k: g.reduce((a, s) => a + s.failed, 0) }; });
    const panel = el('div', { class: 'panel' }); panel.appendChild(el('p', { class: 'ttl' }, title));
    const said = groups.map(g => g.name + ': ' + (g.n ? g.k + ' of ' + g.n + ' runs never found the rule' : 'no runs')).join('; ');
    const svg = sv('svg', { height: H, role: 'img', 'aria-label': title + '. ' + said });
    panel.appendChild(svg); grid.appendChild(panel);
    function draw() {
      const W = panel.clientWidth; if (!W) return;
      svg.textContent = ''; svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
      const y = v => H - M.b - (H - M.t - M.b) * v / 100, bw = (W - M.l - M.r) / groups.length;
      for (const v of [0, 25, 50, 75, 100]) {
        svg.appendChild(sv('line', { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: 'var(--border)', 'stroke-width': 1 }));
        svg.appendChild(sv('text', { x: M.l - 6, y: y(v) + 4, 'text-anchor': 'end' }, v === 100 ? '100%' : v));
      }
      groups.forEach((g, i) => {
        const cx = M.l + bw * (i + .5), w = Math.min(46, bw - 10);
        svg.appendChild(sv('text', { x: cx, y: H - 18, 'text-anchor': 'middle' }, g.name));
        // second line under each group: how many memories it pools (the word is dropped when the bars are narrow)
        svg.appendChild(sv('text', { x: cx, y: H - 5, 'text-anchor': 'middle' }, g.n ? g.states.length + (bw < 84 ? '' : g.states.length === 1 ? ' memory' : ' memories') : 'none'));
        if (!g.n) return;
        const share = 100 * g.k / g.n, top = y(share), h = Math.max(1, y(0) - top), r = Math.min(4, h);
        // bar with rounded top corners only, anchored to the baseline
        svg.appendChild(sv('path', { d: 'M' + (cx - w / 2) + ' ' + y(0) + 'V' + (top + r) + 'q0 ' + (-r) + ' ' + r + ' ' + (-r) + 'h' + (w - 2 * r) + 'q' + r + ' 0 ' + r + ' ' + r + 'V' + y(0) + 'Z', fill: C1 }));
        svg.appendChild(sv('text', { x: cx, y: top - 6, 'text-anchor': 'middle', class: 'val' }, g.k + ' of ' + g.n));
        const hit = sv('rect', { x: cx - bw / 2, y: M.t - 14, width: bw, height: H - M.t + 14, fill: 'transparent', tabindex: 0 }); svg.appendChild(hit);
        const open = () => {
          const bySeed = {}; for (const s of g.states) { const b = bySeed[s.seed] || (bySeed[s.seed] = [0, 0]); b[0] += s.failed; b[1] += s.n; }
          const rows = Object.keys(bySeed).map(sd => ['', bySeed[sd][0] + ' of ' + bySeed[sd][1], 'seed ' + sd]);
          const box = svg.getBoundingClientRect(); tip.show(g.name + ': runs that never found the rule', rows, box.left + cx, box.top + top, box.top + top);
        };
        hit.addEventListener('pointermove', open); hit.addEventListener('pointerleave', () => tip.hide()); hit.addEventListener('focus', open); hit.addEventListener('blur', () => tip.hide());
      });
    }
    draw(); new ResizeObserver(draw).observe(panel);
  }
  fig.appendChild(el('p', { class: 'axis' }, T.axis2 + '; under each group, the number of memories it pools'));
  const rows = [...ALL].sort((a, b) => a.after_notes - b.after_notes || a.seed - b.seed).map(s => ['Seed ' + s.seed, s.label + (s.valid ? '' : ' (not counted: destroyed during its build)'), pct(s.plain), pct(s.after_notes), s.in_file == null ? 'not measured' : pct(s.in_file), s.failed + ' of ' + s.n, s.runs]);
  numbersTable(fig, 'Show every memory as a table', ['Seed', 'Memory state', 'Facts asked plainly', 'After unrelated notes', 'In-file check', 'Runs without the rule', 'Each run reached 95% at'], rows,
    'All three read-outs are taken before practice. Practice is always on files whose answers that memory holds. A memory whose own facts were gone after its build (under 90% asked plainly) is listed and left out of the bars.');
  root.appendChild(fig);
}

// FIGURE 2, first part: the designed series as a grid. Row = seed, column = level, one dot per practice run:
// a filled dot is a run that never found the rule, a ring is a run that did.
function seriesFigure() {
  const S = DATA.series; if (!S.seeds.length) return;
  const fig = el('figure'); head(fig, T.title2s, T.sub2s);
  const lg = el('div', { class: 'legend' });
  for (const [filled, name] of [[true, T.dotFail], [false, T.dotOk]]) {
    const item = el('span', { class: 'dotkey' }); const svg = sv('svg', { width: 14, height: 14, viewBox: '0 0 14 14', 'aria-hidden': 'true' });
    svg.appendChild(sv('circle', { cx: 7, cy: 7, r: 5, fill: filled ? C1 : 'none', stroke: C1, 'stroke-width': 2 })); item.appendChild(svg); item.appendChild(el('span', null, name)); lg.appendChild(item);
  }
  fig.appendChild(lg);
  const wrap = el('div', { class: 'scroll' }); const tb = el('table', { class: 'bt' }); wrap.appendChild(tb); fig.appendChild(wrap);
  const tip = makeTip(fig);
  const hr = el('tr'); hr.appendChild(el('th', { scope: 'col' }, ''));
  for (const L of S.levels) hr.appendChild(el('th', { scope: 'col' }, L));
  const thead = el('thead'); thead.appendChild(hr); tb.appendChild(thead);
  const body = el('tbody'); tb.appendChild(body);
  for (const row of S.seeds) {
    const tr = el('tr'); const th = el('th', { scope: 'row' }, 'Seed ' + row.seed);
    if (row.control != null) th.appendChild(el('span', { class: 'n' }, 'on files the bare memory knows nothing of: rule found at step ' + row.control));
    tr.appendChild(th);
    for (const L of S.levels) {
      const c = row.cells[L], td = el('td');
      if (c) {
        const W = 16 * c.runs.length + 2, svg = sv('svg', { width: W, height: 16, viewBox: '0 0 ' + W + ' 16', 'aria-hidden': 'true' });
        c.runs.forEach((r, i) => svg.appendChild(sv('circle', { cx: 8 + 16 * i, cy: 8, r: 5, fill: r.learned ? 'none' : C1, stroke: C1, 'stroke-width': 2 })));
        td.appendChild(svg);
        td.appendChild(el('span', { class: 'n' }, c.failed + ' of ' + c.n + ' failed'));
        td.appendChild(el('span', { class: 'n' }, 'notes: ' + pct(c.after_notes)));
        td.setAttribute('tabindex', 0); td.setAttribute('aria-label', 'Seed ' + row.seed + ', ' + L + ': facts survive notes ' + pct(c.after_notes) + ', ' + c.failed + ' of ' + c.n + ' runs never found the rule');
        const open = () => { const box = td.getBoundingClientRect(); tip.show('Seed ' + row.seed + ' · ' + L, [['', pct(c.after_notes), 'of its facts still right after unrelated notes']].concat(c.runs.map((r, i) => ['', r.learned ? 'step ' + r.first : 'never', 'run ' + (i + 1) + (r.learned ? ' reached 95% on new files' : ' (ended at ' + pct(r.end) + ')')])), box.left + box.width / 2, box.top + box.height, box.top); };
        td.addEventListener('pointermove', open); td.addEventListener('pointerleave', () => tip.hide()); td.addEventListener('focus', open); td.addEventListener('blur', () => tip.hide());
      } else td.appendChild(el('span', { class: 'n' }, 'not run'));
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
  const rows = S.seeds.flatMap(row => S.levels.filter(L => row.cells[L]).map(L => ['Seed ' + row.seed, L, pct(row.cells[L].after_notes), row.cells[L].failed + ' of ' + row.cells[L].n, row.cells[L].text]));
  numbersTable(fig, 'Show the numbers as a table', ['Seed', 'Level', 'Facts right after unrelated notes', 'Runs without the rule', 'Each run reached 95% at'], rows,
    'Every memory in this series still gives its facts 95% of the time or more when asked plainly. "bare facts" is the state after round 14, "after round 15" the state after the first long round; the levels between are weight-by-weight mixes of the two (or of round 14 and round 16).');
  root.appendChild(fig);
}

// A table whose cells carry one or two small bars with their numbers. Rows = procedures or arms, columns = seeds.
function barTable(title, sub, cols, colLabel, rows, bars, noteOf, tipRows, lg) {
  const fig = el('figure'); head(fig, title, sub);
  if (lg) legend(fig, lg, 'sw');
  const wrap = el('div', { class: 'scroll' }); const tb = el('table', { class: 'bt' }); wrap.appendChild(tb); fig.appendChild(wrap);
  const tip = makeTip(fig);
  const hr = el('tr'); hr.appendChild(el('th', { scope: 'col' }, ''));
  for (const c of cols) hr.appendChild(el('th', { scope: 'col' }, colLabel(c)));
  const thead = el('thead'); thead.appendChild(hr); tb.appendChild(thead);
  const body = el('tbody'); tb.appendChild(body);
  for (const row of rows) {
    if (row.group) { const g = el('tr', { class: 'grp' }); const th = el('th', { scope: 'colgroup' }, row.group); th.setAttribute('colspan', cols.length + 1); g.appendChild(th); body.appendChild(g); }
    const tr = el('tr'); tr.appendChild(el('th', { scope: 'row' }, row.name));
    for (const c of cols) {
      const cell = row.cells[c], td = el('td');
      if (cell) {
        for (const [value, color] of bars(cell)) {
          const line = el('div', { class: 'cell' }), track = el('div', { class: 'track' }), bar = el('div', { class: 'bar' });
          bar.style.width = Math.max(0, Math.min(100, value)) + '%'; bar.style.background = color; track.appendChild(bar); line.appendChild(track);
          line.appendChild(el('span', { class: 'v' }, pct(value))); td.appendChild(line);
        }
        const note = noteOf(cell); if (note) td.appendChild(el('span', { class: 'n' }, note));
        td.setAttribute('tabindex', 0); td.setAttribute('aria-label', row.name + ', ' + colLabel(c) + ': ' + tipRows(cell).map(r => r[1] + ' ' + r[2]).join(', '));
        const open = () => { const box = td.getBoundingClientRect(); tip.show(row.name + ' · ' + colLabel(c), tipRows(cell), box.left + box.width / 2, box.top + box.height, box.top); };
        td.addEventListener('pointermove', open); td.addEventListener('pointerleave', () => tip.hide()); td.addEventListener('focus', open); td.addEventListener('blur', () => tip.hide());
      } else td.appendChild(el('span', { class: 'n' }, 'not run'));
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
  return fig;
}

// FIGURE 3: one row per way of running the long rounds; dots on a 0 to 100% strip show where each repeat ended.
function swingFigure() {
  const R = DATA.swing; if (!R.length) return;
  const fig = el('figure'); head(fig, T.title3, T.sub3);
  const wrap = el('div', { class: 'scroll' }); const tb = el('table', { class: 'bt' }); wrap.appendChild(tb); fig.appendChild(wrap);
  const thead = el('thead'), hr = el('tr');
  for (const [t, w] of [['Long rounds run with', '30%'], ['Where each repeat ended (in-file check, 0 to 100%)', '40%'], ['What happened', '30%']]) { const th = el('th', { scope: 'col' }, t); th.style.width = w; hr.appendChild(th); }
  thead.appendChild(hr); tb.appendChild(thead);
  const body = el('tbody'); tb.appendChild(body);
  for (const r of R) {
    const tr = el('tr'); tr.appendChild(el('th', { scope: 'row' }, r.name));
    const td = el('td'); const W = 300, H = 30, x = v => 8 + (W - 16) * v / 100;
    const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H, role: 'img', 'aria-label': r.name + ': repeats ended at ' + r.ends.map(pct1).join(', ') });
    svg.appendChild(sv('line', { x1: x(0), x2: x(100), y1: 12, y2: 12, stroke: 'var(--border)', 'stroke-width': 1 }));
    for (const v of [0, 50, 100]) { svg.appendChild(sv('line', { x1: x(v), x2: x(v), y1: 8, y2: 16, stroke: 'var(--border)', 'stroke-width': 1 })); svg.appendChild(sv('text', { x: x(v), y: 28, 'text-anchor': v === 0 ? 'start' : v === 100 ? 'end' : 'middle' }, v + '%')); }
    const seen = {};
    for (const v of r.ends) { const k = Math.round(v); const dy = (seen[k] = (seen[k] || 0) + 1) - 1; svg.appendChild(sv('circle', { cx: x(v), cy: 12 - dy * 7, r: 4.5, fill: C1, stroke: 'var(--background)', 'stroke-width': 2 })); }
    td.appendChild(svg); tr.appendChild(td);
    const spread = Math.round(10 * (Math.max(...r.ends) - Math.min(...r.ends))) / 10;
    const said = (r.exact ? 'Repeats agree to the last digit' + (r.ends.length < 2 ? ' (second repeat ran one round). ' : '. ') : 'Repeats end ' + spread + (spread === 1 ? ' point' : ' points') + ' apart. ') + (r.memory_ok ? 'Facts kept (' + r.plain.map(pct).join(', ') + ' asked plainly).' : 'Memory destroyed (facts ' + r.plain.map(pct).join(', ') + ' asked plainly).');
    const td2 = el('td'); td2.appendChild(el('span', null, r.ends.map(pct1).join(', '))); td2.appendChild(el('span', { class: 'n' }, said)); tr.appendChild(td2);
    body.appendChild(tr);
  }
  root.appendChild(fig);
}

function bothFigure() {
  const B = DATA.both; if (!B.rows.length) return;
  const fig = barTable(T.title4, T.sub4, B.seeds, c => 'Seed ' + c, B.rows, c => [[c.rule, C1], [c.facts, C2]], c => 'after notes ' + pct(c.after_notes),
    c => [[C1, pct(c.rule), T.rule], [C2, pct(c.facts), T.facts], ['', pct(c.after_notes), 'facts after unrelated notes']].concat(c.note ? [['', '', c.note]] : []), [[C1, T.rule], [C2, T.facts]]);
  const rows = B.rows.flatMap(r => B.seeds.filter(s => r.cells[s]).map(s => [r.name, 'Seed ' + s, pct(r.cells[s].rule), pct(r.cells[s].facts), pct(r.cells[s].after_notes)]));
  numbersTable(fig, 'Show the numbers as a table', ['Procedure', 'Seed', 'Rule on new files', 'Facts asked plainly', 'Facts after unrelated notes'], rows,
    'One practice run per cell (the first practice seed). The facts are those of memory A about the creatures in its practice files. A first, shorter version of the take-turns run stopped before the skill worked beside any memory and scored 33% and 37% on the rule; it is in the notes and not shown here.');
  root.appendChild(fig);
}

// FIGURE 1, second part: the four corners beside the rebuilt memories.
function rebuiltFigure() {
  const R = DATA.rebuilt; if (!R.rows.length) return;
  const fig = barTable(T.title1b, T.sub1b, R.seeds, c => 'Seed ' + c, R.rows, c => [[c.value, c.holds ? C1 : C2]], c => c.short,
    c => [[c.holds ? C1 : C2, pct(c.value), 'new files right at the end of practice'], ['', '', 'first reached 95%: ' + c.note]], [[C1, T.holds], [C2, T.ctrl]]);
  const rows = R.rows.flatMap(r => R.seeds.filter(s => r.cells[s]).map(s => [r.name, 'Seed ' + s, pct(r.cells[s].value), r.cells[s].note]));
  numbersTable(fig, 'Show the numbers as a table', ['Memory and files', 'Seed', 'New files right at the end', 'First reached 95% at'], rows,
    'One practice run per cell, 100 steps at most, the same settings as the first table.');
  root.appendChild(fig);
}

// FIGURE 5: practice batches with only some files about creatures the memory knows nothing of.
function doseFigure() {
  const R = DATA.dose; if (!R.rows.length) return;
  const fig = barTable(T.title6, T.sub6, R.seeds, c => 'Seed ' + c, R.rows, c => [[c.value, C1]], c => c.short,
    c => [[C1, pct(c.value), 'new files right at the end of practice'], ['', '', 'first reached 95%: ' + c.note]], null);
  const rows = R.rows.flatMap(r => R.seeds.filter(s => r.cells[s]).map(s => [r.name, 'Seed ' + s, pct(r.cells[s].value), r.cells[s].note]));
  numbersTable(fig, 'Show the numbers as a table', ['Files about creatures the memory knows nothing of', 'Seed', 'New files right at the end', 'First reached 95% at'], rows,
    'The first and fifth rows are runs of the first table (300 steps on its own files; 100 steps on the other memory\'s files). The last row tests whether a blocked run leaves damage behind.');
  root.appendChild(fig);
}

function realFigure() {
  const R = DATA.real; if (!R.rows.length) return;
  const fig = barTable(T.title5, T.sub5, R.seeds, c => R.labels[c], R.rows, c => [[c.value, C1]], c => c.short,
    c => [[C1, pct(c.value), 'new unknown things right after practice'], ['', '', 'first reached 95%: ' + c.note]], null);
  const rows = R.rows.flatMap(r => R.seeds.filter(s => r.cells[s]).map(s => [r.name, R.labels[s], pct(r.cells[s].value), r.cells[s].note]));
  numbersTable(fig, 'Show the numbers as a table', ['Practice files', 'Seed', 'Score on new unknown things after practice', 'Each run first reached 95% at'], rows,
    'The tune-up is a small add-on that makes the model keep a thing\'s usual colour when unrelated notes are on the page. It was trained on half of the things only.');
  root.appendChild(fig);
}
__FIGURES__
</script>
</body>
</html>
"""


# which figures each page draws, in order (the names are the JavaScript functions in PAGE)
ALL_FIGURES = "curvesFigure(); rebuiltFigure(); seriesFigure(); binsFigure(); bothFigure(); doseFigure(); realFigure(); swingFigure();"
SHORT_FIGURES = "curvesFigure(); bothFigure(); realFigure();"


def main() -> None:
    runs = load("s2_seed*")
    data = {"corners": corners(runs), "rebuilt": rebuilt_rows(), "series": series_rows(runs), "states": memory_states(runs), "swing": swing_rows(),
            "both": both_rows(runs), "dose": dose_rows(runs), "real": real_rows(), "text": TEXT}
    # the data goes into the page as JSON; "</" is escaped so no text in it can end the script block early
    page = PAGE.replace("__DATA__", json.dumps(data).replace("NaN", "null").replace("</", "<\\/"))
    out = HERE / "runs_modal" / "hindsight_modal_chart.html"
    out.write_text(page.replace("__FIGURES__", ALL_FIGURES))
    # the short page: the same data and code, drawing only the three figures the summary leans on
    (HERE / "runs_modal" / "hindsight_modal_chart_short.html").write_text(page.replace("__FIGURES__", SHORT_FIGURES))
    print(f"chart page written to {out} ({len(page) / 1000:.0f} KB): {len(data['corners'])} seeds in figure 1 ({len(data['rebuilt']['rows'])} rebuilt corners),"
          f" {len(data['series']['seeds'])} seeds in the designed series, {len(data['states'])} memory states in figure 2, {len(data['swing'])} recipes in figure 3,"
          f" {len(data['both']['rows'])} procedures in figure 4, {len(data['dose']['rows'])} dose rows in figure 5, {len(data['real']['rows'])} arms in figure 6")


if __name__ == "__main__":
    main()
