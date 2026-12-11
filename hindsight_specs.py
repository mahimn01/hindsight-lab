"""
Hindsight specs: writes the job lists for each stage of the Modal round (started 2026-12-10).

WHAT IT DOES
  For the stage named on the command line it writes runs_modal/specs/<stage>.json: a list of jobs, each a list
  of experiments for hindsight_lab.py, with a time limit per job. Nothing is sent anywhere; hindsight_launch.py
  does the sending. Keeping the job lists in code means the plan for a stage is fixed in a file before it runs.

WHY
  One place that says exactly what each stage runs, with which seeds, practice seeds and controls.

HOW TO RUN
    .venv/bin/python hindsight_specs.py s0          (stages: canary, s0, ...; each prints its worst-case cost)

WHAT IT CHANGES
  Only writes the spec file. Read-only otherwise. Places no orders, starts no paid work.
"""
import json
import sys
from pathlib import Path

RATE = 2.30 / 3600            # dollars per job-second, as in hindsight_launch.py
LOAD_S = 100                  # starting a machine and loading the model (measured: about 70 s)
REAL_STEP_S = 2.0                        # real-world pages are about 300 tokens, not 206, and go through in two halves (a guess until the first job is timed)
STEP_S = {"adam": 1.1, "sgd": 1.1}       # measured in Stage 0: a 100-step run with one look afterwards took 171-173 s
RP = "seed5/rp"               # add-ons copied from the RunPod round (seed 5)
PILOT = {"repeat": "same", "steps": 100}            # the pilot's own practice settings


def practice(tid: str, active: list[str], parts: list, **kw) -> dict:
    return {"id": tid, "kind": "practice", "active": active, "parts": parts} | kw


def seconds(t: dict) -> float:
    """Rough time one task takes on Modal's L40S. Practice, looks, gates and bare rounds were re-measured in
    Stage 0 (2026-12-10) and carry about a quarter on top; long rounds and the eraser keep the slower A40 numbers."""
    kind = t["kind"]
    cells = 24 * (len(t.get("cells", [])) + len(t.get("cells_at_mastery", [])))
    if kind == "practice":
        per_step = STEP_S["adam"] * max(1.0, sum(n for _, n in t["parts"]) / 8)
        steps = t.get("steps", 100)
        return steps * per_step + (steps / 3) * 2.0 + 10 + cells
    if kind == "cells":
        return 10 + cells
    if kind == "gate":
        return 20
    if kind == "blend":
        return 20 + 30 * len(t["shares"])
    if kind == "memory":
        return t.get("bare", 14) * 20 + t.get("long", 0) * 215 + 30
    if kind == "long":
        # "slow": how many times slower than half precision this task's training is expected to be
        return t["long"] * 215 * t.get("slow", 1.0) + 60
    if kind == "erase":
        return t.get("rounds", 6) * 190 + 30
    if kind == "sgd_search":
        return 3 * 80
    if kind in ("real_screen", "real_look"):
        return 90
    if kind == "real_survival":
        # 20 pages per known thing, plus (from 2026-12-11) 10 pages per thing with a contradicting note
        return 200
    if kind == "real_probe":
        return 150
    if kind == "real_tune":
        n_things = 48 if t.get("only") else 91
        return t.get("rounds", 4) * (n_things * t.get("reps", 6) * 2 / 8 * REAL_STEP_S + 60) + 60
    if kind == "real_practice":
        steps = t.get("steps", 100)
        return steps * REAL_STEP_S * max(1.0, sum(n for _, n in t["parts"]) / 8) + (steps / 3) * 3.0 + 60
    raise ValueError(kind)


def job(stage: str, name: str, seed: int, save_dir: str, tasks: list[dict], load: dict | None = None, deterministic: bool = True,
        **extra) -> dict:
    est = LOAD_S + sum(seconds(t) for t in tasks)
    # time limit: the estimate plus a quarter, and never less than 15 minutes on top of the estimate
    limit = int(max(est * 1.25, est + 900))
    return {"job": f"{stage}_{name}", "stage": stage, "seed": seed, "n": 600, "save_dir": save_dir, "deterministic": deterministic,
            "estimate_s": int(est), "limit_s": limit, "load": load or {}, "tasks": tasks} | extra


def cell(name: str, active: list[str], **kw) -> dict:
    return {"name": name, "active": active} | kw


def canary() -> list[dict]:
    """One job, no training to speak of: checks that the copied add-ons behave on Modal as they did on RunPod, and
    fills in the cells the restore audit of 2026-12-10 lacked (each practice add-on under every memory combination)."""
    strong, weak = {"A": f"{RP}/A_strong.pt"}, {"A": f"{RP}/A_weak.pt"}
    both = strong | {"N": f"{RP}/N.pt"}
    combos = [cell("no_memory", ["B"]), cell("memory_N", ["N", "B"]), cell("memory_A", ["A", "B"]),
              cell("memory_A_and_N", ["A", "N", "B"], also=["N"])]
    tasks = [
        {"id": "gate_strong", "kind": "gate", "active": ["A"], "probe": True, "load": strong},
        {"id": "gate_weak", "kind": "gate", "active": ["A"], "probe": True, "load": weak},
        {"id": "gate_N", "kind": "gate", "active": ["N"], "load": {"N": f"{RP}/N.pt"}},
        {"id": "gate_erased", "kind": "gate", "active": ["A", "U"], "load": strong | {"U": f"{RP}/U_strong.pt"}},
        {"id": "cells_never_knew_addon", "kind": "cells", "addon": f"{RP}/B_fresh_end.pt", "cells": combos, "load": both},
        {"id": "cells_no_memory_addon", "kind": "cells", "addon": f"{RP}/B_naive_end.pt", "cells": combos, "load": both},
        {"id": "cells_after_erasing_addon", "kind": "cells", "addon": f"{RP}/B_unlearn_end.pt", "load": both | {"U": f"{RP}/U_strong.pt"},
         "cells": combos + [cell("as_trained_A_U", ["A", "U", "B"]), cell("N_with_eraser", ["N", "U", "B"])]},
        {"id": "cells_knows_unknown_addon", "kind": "cells", "addon": f"{RP}/B_know_unknown_end.pt", "cells": combos, "load": both},
        practice("short_never_knew", ["N", "B"], [["known", 8]], load=both, **(PILOT | {"steps": 16}), save_b=False),
    ]
    return [job("canary", "seed5", 5, "seed5/canary", tasks)]


def s0() -> list[dict]:
    """Stage 0: does the Modal set-up reproduce the three reference results of seed 5, are identical runs identical,
    and how much does one practice run wobble when only the practice seed changes?"""
    n, strong, weak = {"N": f"{RP}/N.pt"}, {"A": f"{RP}/A_strong.pt"}, {"A": f"{RP}/A_weak.pt"}
    as_n, as_a = [cell("as_trained", ["N", "B"])], [cell("as_trained", ["A", "B"])]

    def fresh(p: int, tag: str = "") -> dict:
        return practice(f"never_knew_p{p}{tag}", ["N", "B"], [["known", 8]], pseed=p, cells=as_n, **PILOT)

    def unknown(p: int, tag: str = "") -> dict:
        return practice(f"knows_unknown_files_p{p}{tag}", ["A", "B"], [["unknown", 8]], pseed=p, cells=as_a, **PILOT)

    def know(p: int) -> dict:
        return practice(f"knows_known_files_p{p}", ["A", "B"], [["known", 8]], pseed=p, cells=as_a, **PILOT)

    return [
        job("s0", "never_knew_a", 5, "seed5/s0", [fresh(0), fresh(1), fresh(2)], n),
        job("s0", "never_knew_b", 5, "seed5/s0", [fresh(0, "_again"), fresh(3), fresh(4)], n),
        job("s0", "strong_unknown_a", 5, "seed5/s0", [unknown(0), unknown(1), unknown(2)], strong),
        job("s0", "strong_unknown_b", 5, "seed5/s0", [unknown(0, "_again"), unknown(3), unknown(4)], strong),
        job("s0", "strong_known", 5, "seed5/s0", [know(0), know(1), know(2)], strong),
        job("s0", "weak", 5, "seed5/s0_weak", [unknown(0), unknown(1), unknown(2), know(0), know(1)], weak),
    ]


def s0x() -> list[dict]:
    """Stage 0 extras, added after the canary and the second review (22:45 UTC):
    (a) the memories with NO practice add-on, alone and together, as the baseline for every cell that has two
        memories switched on (the canary showed memory A's facts at about 40% whenever N was on as well);
    (b) is a memory built from bare facts only (14 rounds, no long rounds: the state the swing starts from) already
        enough to block rule learning? If so, "knows" can be defined by plain recall and the unstable long rounds
        are no longer needed for the main table. Includes a matching bare-only memory N for the never-knew arm."""
    strong, n = {"A": f"{RP}/A_strong.pt"}, {"N": f"{RP}/N.pt"}
    bare = {"A": f"{RP}/A_round14.pt"}
    as_a, as_n = [cell("as_trained", ["A", "B"])], [cell("as_trained", ["N", "B"])]
    tasks = [
        {"id": "gate_A_and_N_no_practice_addon", "kind": "gate", "active": ["A", "N"], "also": ["N"], "load": strong | n},
        {"id": "gate_N_alone", "kind": "gate", "active": ["N"], "also": ["N"], "load": n},
        {"id": "gate_bare_A", "kind": "gate", "active": ["A"], "probe": True, "load": bare},
        practice("bare_knows_known_files_p0", ["A", "B"], [["known", 8]], pseed=0, cells=as_a, load=bare, **PILOT),
        practice("bare_knows_unknown_files_p0", ["A", "B"], [["unknown", 8]], pseed=0, cells=as_a, load=bare, **PILOT),
        {"id": "memory_N_bare", "kind": "memory", "name": "N", "label": "bare", "bare": 14, "long": 0},
        practice("bare_never_knew_p0", ["N", "B"], [["known", 8]], pseed=0, cells=as_n, load={"N": "seed5/s0x/N_bare.pt"}, **PILOT),
    ]
    return [job("s0x", "bare_and_baselines", 5, "seed5/s0x", tasks)]


def s4screen() -> list[dict]:
    """Real knowledge, step one: screen which things the untouched model knows the colour of, and what it does on
    each kind of file before any practice. One short job; every later real-knowledge job uses the saved lists."""
    return [job("s4screen", f"seed{s}", s, "real", [{"id": f"screen_seed{s}", "kind": "real_screen"}], world="real") for s in (1,)]


def s4() -> list[dict]:
    """Real knowledge: practice on the base model alone (no memory add-on anywhere), four seeds whose deciding
    labels are all different (crate, shelf, tag, month), two practice seeds each.
      known     things with a usual colour, the rule gives that colour       (the model can answer without the notes)
      cf        the same things, the notes point to another colour           (primary comparison: same things)
      unknown   things with no usual colour                                  (secondary comparison)
      unknown4  four unknown files per step                                  (control for the mixed arm)
      mixed     four unknown plus four known files per step
      added     eight unknown plus eight known files per step                (control: the unknown arm)
    Runs stop 20 steps after reaching 95%. One longer known-files run (300 steps) per seed."""
    jobs = []
    for seed in (1, 2, 4, 9):
        def run(name: str, parts: list, p: int, **kw) -> dict:
            return {"id": f"real_{name}_seed{seed}_p{p}", "kind": "real_practice", "parts": parts, "pseed": p, "steps": 100, "stop_after_mastery": 20} | kw

        a = [run("known", [["known", 8]], p) for p in (0, 1)] + [run("cf", [["cf", 8]], p) for p in (0, 1)]
        a += [run("unknown", [["unknown", 8]], p) for p in (0, 1)] + [run("known_long", [["known", 8]], 0, steps=300)]
        b = [run("unknown4", [["unknown", 4]], p) for p in (0, 1)] + [run("mixed", [["unknown", 4], ["known", 4]], p) for p in (0, 1)]
        b += [run("added", [["unknown", 8], ["known", 8]], p) for p in (0, 1)]
        jobs.append(job("s4", f"seed{seed}_a", seed, "real", a, world="real"))
        if seed in (1, 2):
            # the mixed-batch arms are secondary: two seeds only
            jobs.append(job("s4", f"seed{seed}_b", seed, "real", b, world="real"))
    return jobs


SGD_LR = 0.02303544696761291      # the plain method's step size, chosen on seed 5 with no memories (2026-12-10)
SEEDS = (1, 5, 7, 9, 10)          # 1, 5, 7: the pilot's seeds; 9 and 10: never used before, picked to balance the laws
STOP = {"repeat": "same", "steps": 100, "stop_after_mastery": 20}     # pilot files; stop 20 steps after reaching 95%


def s1trigger() -> list[dict]:
    """Stage 1, part one: is the swing triggered by arithmetic that does not repeat exactly? The old recipe's four
    long rounds, started twice from the same saved state (weights and optimiser), once with exact-repeat mode on
    and once with it off. On: the two repeats should agree to the last digit. Off: they should drift apart as they
    did on RunPod. Same checks as the diagnostics (memory check every 40 steps and at the end of every round)."""
    def rep(k: int) -> dict:
        return {"id": f"old_recipe_rep{k}", "kind": "long", "from": f"{RP}/A_round14.pt", "long": 4, "recipe": "old", "label": "old", "rep": k,
                "every": 40, "probe_start": k == 1}
    return [job("s1trigger", "exact_on", 5, "seed5/s1_on", [rep(1), rep(2)], deterministic=True),
            job("s1trigger", "exact_off", 5, "seed5/s1_off", [rep(1), rep(2)], deterministic=False)]


def s0y() -> list[dict]:
    """Seed 5, added after Stage 0. Two things.
    (a) The crossover. Until now "knows" was always memory A on A's files. Here memory N meets files whose answers
        N holds ("knownN"), and memory A meets those same files, about which it knows nothing. If knowing is what
        blocks, N must now be the one that is blocked and A the one that learns: same files, same add-ons, roles
        swapped. This rules out "A's files are harder" and "add-on A is odd" in one go.
    (b) The bare-facts memories (14 rounds, no long rounds) with three practice seeds per cell of the same
        crossover. Stage 0 gave one run each: knows 38 steps, its controls 16 and 24."""
    n, strong = {"N": f"{RP}/N.pt"}, {"A": f"{RP}/A_strong.pt"}
    a14, n14 = {"A": f"{RP}/A_round14.pt"}, {"N": "seed5/s0x/N_bare.pt"}
    as_n, as_a = [cell("as_trained", ["N", "B"], also=["N"])], [cell("as_trained", ["A", "B"])]

    def run(name: str, who: str, files: str, p: int, load: dict) -> dict:
        return practice(f"{name}_p{p}", [who, "B"], [[files, 8]], pseed=p, cells=as_n if who == "N" else as_a, load=load, **STOP)

    return [
        job("s0y", "crossover_long", 5, "seed5/s0y", [run("N_knows_its_files", "N", "knownN", 0, n), run("N_knows_its_files", "N", "knownN", 1, n),
                                                    run("A_on_Ns_files", "A", "knownN", 0, strong), run("A_on_Ns_files", "A", "knownN", 1, strong)]),
        job("s0y", "bare_N", 5, "seed5/s0y", [*[run("bareN_knows_its_files", "N", "knownN", p, n14) for p in (0, 1, 2)],
                                             *[run("bareN_on_As_files", "N", "known", p, n14) for p in (1, 2)]]),
        job("s0y", "bare_A", 5, "seed5/s0y", [*[run("bareA_knows_its_files", "A", "known", p, a14) for p in (1, 2)],
                                             *[run("bareA_on_Ns_files", "A", "knownN", p, a14) for p in (0, 1, 2)]]),
    ]


def s1t2() -> list[dict]:
    """The trigger test again, with the one operation the log blamed switched off: attention computed the plain
    way, exact-repeat mode on. Repeats 1 and 2: the four long rounds from the same saved state, measured every 40
    steps as before; they must now agree to the last digit. Repeat 3: one round, measured every 10 steps with the
    memory kept and its recall measured each time, as the graded build did; its step errors must equal repeat 1's
    if measuring does not disturb the training."""
    def rep(k: int, **kw) -> dict:
        return {"id": f"plain_attention_rep{k}", "kind": "long", "from": f"{RP}/A_round14.pt", "long": 4, "recipe": "old", "label": "plain", "rep": k,
                "every": 40, "probe_start": k == 1} | kw
    keep = list(range(10, 201, 10))
    return [job("s1t2", "plain_attention", 5, "seed5/s1t2", [
        rep(1), rep(2), rep(3, long=1, every=10, keep_steps={"15": keep}, keep_rounds=[15], probe_start=True)], attention="plain")]


def s1t3() -> list[dict]:
    """Why the same seed swung, third test (seed 5, every run starts from the same saved bare-facts state as the
    earlier trigger tests). The plain-attention test showed two things: the fast attention routine is where two
    runs start to differ, and in every watched run the error jumps around step 100 of the first long round, after
    which a run recovers (to different end states) or collapses. This stage separates the two:
      half_step, quarter_step   the usual half precision with the non-repeating routine ON, but the long rounds
                                take steps half / a quarter as large; two repeats each. If the jump is what blows
                                tiny differences up, two repeats should now stay close to each other.
      full_precision            the pilot's step size, memorising in full precision (the non-repeating routine is
                                not used there). Repeat 2 runs one round and must match repeat 1 digit for digit.
    Each job then runs practice beside its first repeat's final memory: its own files (two practice seeds) and the
    other memory's files (one), so that a recipe that turns out stable is tested for the effect at once."""
    d = "seed5/s1t3"
    as_a = [cell("as_trained", ["A", "B"])]

    def rep(label: str, k: int, **kw) -> dict:
        return {"id": f"{label}_rep{k}", "kind": "long", "from": f"{RP}/A_round14.pt", "long": 4, "recipe": "old", "label": label, "rep": k,
                "every": 40, "probe_start": k == 1, "keep_rounds": [15, 16, 17, 18]} | kw

    def beside(label: str) -> list[dict]:
        load = {"A": f"{d}/A_{label}_rep1_after18.pt"}
        return [practice(f"{label}_knows_its_files_p{p}", ["A", "B"], [["known", 8]], pseed=p, cells=as_a, load=load, **STOP) for p in (0, 1)] + \
               [practice(f"{label}_on_Ns_files_p0", ["A", "B"], [["knownN", 8]], pseed=0, cells=as_a, load=load, **STOP)]

    return [
        job("s1t3", "half_step", 5, d, [rep("half_step", 1, lr_long_scale=0.5), rep("half_step", 2, lr_long_scale=0.5), *beside("half_step")]),
        job("s1t3", "quarter_step", 5, d, [rep("quarter_step", 1, lr_long_scale=0.25), rep("quarter_step", 2, lr_long_scale=0.25), *beside("quarter_step")]),
        job("s1t3", "full_precision", 5, d, [rep("full_precision", 1, slow=2.5), rep("full_precision", 2, long=1, slow=2.5, keep_rounds=[]),
                                             *beside("full_precision")], memorise="full"),
    ]


def s3blend(seeds: tuple[int, ...] = (5, 7, 9)) -> list[dict]:
    """In-between memories, step 1 (no training, no practice): for each seed, mix memory A's bare-facts state
    (after round 14) with its state after round 15 and after round 16, at five mixing shares each, save every mix
    and measure it. The practice runs beside chosen mixes are a later stage; which mixes is decided by a rule
    written before these measurements were read."""
    shares = [0.2, 0.35, 0.5, 0.65, 0.8]
    return [job("s3blend", f"seed{s}", s, f"seed{s}/blend", [
        {"id": f"blend_14_to_{r}", "kind": "blend", "name": "A", "label": f"mix{r}", "from": f"seed{s}/mem/A_old_after14.pt",
         "to": f"seed{s}/mem/A_old_after{r}.pt", "shares": shares} for r in (15, 16)]) for s in seeds]


def s3blendf(seeds: tuple[int, ...] = (5,)) -> list[dict]:
    """In-between memories, finer steps near the bare-facts end. The first mixes (s3blend) showed that already 20%
    of the way from round 14 to round 15 the facts survive unrelated notes 80% of the time, so nothing lay between
    45 and 75%. Same mixing, shares 4, 8, 12 and 16%. No training, no practice; saved next to the first mixes."""
    shares = [0.04, 0.08, 0.12, 0.16]
    return [job("s3blendf", f"seed{s}", s, f"seed{s}/blend", [
        {"id": f"blend_14_to_{r}_fine", "kind": "blend", "name": "A", "label": f"mix{r}", "from": f"seed{s}/mem/A_old_after14.pt",
         "to": f"seed{s}/mem/A_old_after{r}.pt", "shares": shares} for r in (15, 16)]) for s in seeds]


def s6habit(seeds: tuple[int, ...] = (5, 1)) -> list[dict]:
    """Is "my facts survive unrelated notes" a habit of the whole memory or a property of each fact? Memory A's
    long rounds are run again from its saved bare-facts state, but the questions asked after unrelated notes are
    only about its 200 creatures that never appear in a practice file. Then: do the 600 practice creatures' facts
    survive notes anyway, and does practice on their files get blocked? One job per seed."""
    jobs = []
    for seed in seeds:
        d = f"seed{seed}/habit"
        end = {"A": f"{d}/A_not_practice_rep1_after18.pt"}
        as_a = [cell("as_trained", ["A", "B"])]
        jobs.append(job("s6habit", f"seed{seed}", seed, d, [
            {"id": "long_rounds_not_practice", "kind": "long", "from": f"seed{seed}/mem/A_old_round14.pt", "long": 4, "recipe": "old_not_practice",
             "label": "not_practice", "rep": 1, "every": 40, "keep_rounds": [15, 16, 17, 18]},
            {"id": "gate_after16", "kind": "gate", "active": ["A"], "load": {"A": f"{d}/A_not_practice_rep1_after16.pt"}},
            {"id": "gate_after18", "kind": "gate", "active": ["A"], "load": end},
            *[practice(f"habit_knows_its_files_p{p}", ["A", "B"], [["known", 8]], pseed=p, cells=as_a, load=end, **STOP) for p in (0, 1)],
            practice("habit_on_Ns_files_p0", ["A", "B"], [["knownN", 8]], pseed=0, cells=as_a, load=end, **STOP)]))
    return jobs


def s1g() -> list[dict]:
    """Seed 5: the first long round of the pilot's recipe, started from the bare-facts state, with the memory
    add-on kept every 10 steps (and how well the facts survive unrelated notes measured at each kept point).
    The practice runs beside chosen kept states come in a later stage; which states is decided by a fixed rule
    from the recall numbers this job reports, before any practice beside them has been run."""
    keep = list(range(10, 150, 10))
    return [job("s1g", "build", 5, "seed5/s1g", [
        {"id": "long_round_15_kept", "kind": "long", "from": f"{RP}/A_round14.pt", "long": 1, "recipe": "old", "label": "graded", "rep": 1,
         "every": 10, "keep_steps": {"15": keep}, "keep_rounds": [15]}])]


def s1h() -> list[dict]:
    """Seed 5: the two halves of the long-round recipe on their own, one round each from the bare-facts state
    (facts asked after unrelated notes only; reading examples only), then practice on A's files (it knows the
    answers) and on N's files (it does not). Which half turns a harmless memory into one that blocks?"""
    d, tasks = "seed5/s1h", []
    for recipe in ("notes_only", "reading_only"):
        path = {"A": f"{d}/A_{recipe}_rep1.pt"}
        tasks += [{"id": f"long_{recipe}", "kind": "long", "from": f"{RP}/A_round14.pt", "long": 1, "recipe": recipe, "label": recipe, "rep": 1, "every": 50},
                  {"id": f"gate_{recipe}", "kind": "gate", "active": ["A"], "load": path},
                  practice(f"{recipe}_knows_its_files_p0", ["A", "B"], [["known", 8]], pseed=0, cells=[cell("as_trained", ["A", "B"])], load=path, **STOP),
                  practice(f"{recipe}_on_Ns_files_p0", ["A", "B"], [["knownN", 8]], pseed=0, cells=[cell("as_trained", ["A", "B"])], load=path, **STOP)]
    return [job("s1h", "halves", 5, d, tasks)]


def s4pre() -> list[dict]:
    """Real knowledge, before any practice: for each of the four seeds, how often the untouched model still gives a
    thing's usual colour when unrelated notes are on the page (the read-out Stage 0 showed to matter), next to the
    numbers the first screening gave. Uses the saved screening lists; trains nothing."""
    return [job("s4pre", f"seed{s}", s, "real", [{"id": f"before_practice_seed{s}", "kind": "real_screen"}], world="real") for s in (1, 2, 4, 9)]


def s4a() -> list[dict]:
    """Real knowledge, rebuilt after the read-out of s4pre. One job, no practice yet:
    the survival count per known thing (and the split into best and worst thirds), then the tune-up add-on that
    makes the usual colours survive unrelated notes, then a look at the model with the tune-up on."""
    return [job("s4a", "survival_and_tune", 1, "real", [
        {"id": "survival", "kind": "real_survival", "draws": 20},
        {"id": "tune_up", "kind": "real_tune", "label": "K", "rounds": 4, "reps": 6},
        {"id": "look_with_tune_up_seed1", "kind": "real_look", "with": ["A"], "load": {"A": "real/K.pt"}}], world="real")]


def s4a2() -> list[dict]:
    """Real knowledge: a second tune-up that is given only half of the known things ("g1"). The other half ("g2")
    is the same kind of thing, never shown to it. Then a look at the model with it on. No practice yet."""
    return [job("s4a2", "tune_half", 1, "real", [
        {"id": "tune_up_half", "kind": "real_tune", "label": "K_g1", "rounds": 4, "reps": 12, "only": "g1"},
        {"id": "look_with_half_tune_up_seed1", "kind": "real_look", "with": ["A"], "load": {"A": "real/K_g1.pt"}}], world="real")]


def s2mem() -> list[dict]:
    """Stage 2, first wave: for each new seed a memory of the practice creatures (A) and a memory of other
    creatures (N), with the pilot's own recipe (14 rounds of bare facts, 4 long rounds) in exact-repeat mode.
    Memory A is checked and kept after the bare rounds and after every long round, so that the same build gives
    a bare-facts state and states with more and less use of memory inside a file. Memory N is kept at the same
    rounds, so every state of A has a twin of N built the same way. Seed 5 is built again here like the others
    (its RunPod states stay as an extra), so that all five seeds come from one procedure fixed in advance."""
    jobs = []
    for seed in SEEDS:
        d = f"seed{seed}/mem"
        jobs.append(job("s2mem", f"seed{seed}_A", seed, d, [
            {"id": "memory_A", "kind": "memory", "name": "A", "label": "old", "bare": 14, "long": 4, "gate_rounds": True, "keep_rounds": [14, 15, 16, 17, 18]}]))
        jobs.append(job("s2mem", f"seed{seed}_N", seed, d, [
            {"id": "memory_N", "kind": "memory", "name": "N", "label": "old", "bare": 14, "long": 4, "keep_rounds": [14, 15, 16, 17, 18]},
            {"id": "gate_N", "kind": "gate", "active": ["N"], "also": ["N"], "load": {"N": f"{d}/N_old.pt"}}]))
    # seed 1's memory A once more with exact-repeat mode OFF: a second seed on which to see whether the outcome
    # of practice depends on which way the build's swing happened to go
    jobs.append(job("s2mem", "seed1_A_exact_off", 1, "seed1/mem_off", [
        {"id": "memory_A", "kind": "memory", "name": "A", "label": "old", "bare": 14, "long": 4, "gate_rounds": True, "keep_rounds": [14, 18]}], deterministic=False))
    return jobs


def s2(seeds: tuple[int, ...] = SEEDS, round_seeds: tuple[int, ...] = (0, 1, 2)) -> list[dict]:
    """The five-seed table. Memories from s2mem (pilot's recipe, exact-repeat mode): "18" = after the four long
    rounds, "14" = bare facts only. Every seed gets the same jobs.
      corners     A18 on its own files / on N's files, N18 on its own files / on A's files, two practice seeds each
                  (the memory that holds the files' answers is the "knows" cell, the other is its control)
      bare        the same four corners beside the bare-facts memories; three practice seeds for the two "knows"
                  cells (Stage 0 showed their outcome can go either way), one for the controls
      rounds      A after rounds 15, 16 and 17 on its own files (practice seeds as given)
      controls    wrong-memory files; 300 steps on files that never repeat; no memory at all; the plain training
                  method (SGD) for one "knows" and one control run; the eraser (trained here), practice with it on,
                  then looked at with it off"""
    jobs = []
    sgd = {"opt": "sgd", "lr": SGD_LR, "repeat": "same", "steps": 60, "stride": 4, "sparse": 10, "dense_until": 10 ** 6}
    for seed in seeds:
        d, out = f"seed{seed}/mem", f"seed{seed}/s2"
        a18, n18 = {"A": f"{d}/A_old_after18.pt"}, {"N": f"{d}/N_old_after18.pt"}
        a14, n14 = {"A": f"{d}/A_old_after14.pt"}, {"N": f"{d}/N_old_after14.pt"}
        as_a, as_n = [cell("as_trained", ["A", "B"])], [cell("as_trained", ["N", "B"], also=["N"])]

        def run(name: str, who: str, files: str, p: int, load: dict, **kw) -> dict:
            return practice(f"{name}_p{p}", [who, "B"], [[files, 8]], pseed=p, cells=as_n if who == "N" else as_a, load=load, **(STOP | kw))

        jobs.append(job("s2", f"seed{seed}_A18", seed, out, [
            {"id": "gate_A18", "kind": "gate", "active": ["A"], "load": a18},
            *[run("A18_knows_its_files", "A", "known", p, a18) for p in (0, 1)],
            *[run("A18_on_Ns_files", "A", "knownN", p, a18) for p in (0, 1)],
            run("A18_wrong_memory_files", "A", "cf", 0, a18)]))
        jobs.append(job("s2", f"seed{seed}_N18", seed, out, [
            {"id": "gate_N18", "kind": "gate", "active": ["N"], "also": ["N"], "load": n18},
            *[run("N18_knows_its_files", "N", "knownN", p, n18) for p in (0, 1)],
            *[run("N18_on_As_files", "N", "known", p, n18) for p in (0, 1)],
            practice("no_memory_p0", ["B"], [["known", 8]], pseed=0, cells=[cell("as_trained", ["B"])], **STOP)]))
        jobs.append(job("s2", f"seed{seed}_bare", seed, out, [
            {"id": "gate_A14", "kind": "gate", "active": ["A"], "load": a14},
            {"id": "gate_N14", "kind": "gate", "active": ["N"], "also": ["N"], "load": n14},
            *[run("A14_knows_its_files", "A", "known", p, a14) for p in (0, 1, 2)],
            run("A14_on_Ns_files", "A", "knownN", 0, a14),
            *[run("N14_knows_its_files", "N", "knownN", p, n14) for p in (0, 1, 2)],
            run("N14_on_As_files", "N", "known", 0, n14)]))
        jobs.append(job("s2", f"seed{seed}_rounds", seed, out, [
            run(f"A{r}_knows_its_files", "A", "known", p, {"A": f"{d}/A_old_after{r}.pt"}) for r in (15, 16, 17) for p in round_seeds]))
        jobs.append(job("s2", f"seed{seed}_controls", seed, out, [
            practice("A18_knows_long_p0", ["A", "B"], [["known", 8]], pseed=0, cells=as_a, load=a18, repeat="fresh", steps=300, stop_after_mastery=20),
            practice("N18_plain_method_p0", ["N", "B"], [["known", 8]], pseed=0, cells=as_n, load=n18, **sgd),
            practice("A18_plain_method_p0", ["A", "B"], [["known", 8]], pseed=0, cells=as_a, load=a18, **sgd),
            {"id": "eraser", "kind": "erase", "label": "old18", "rounds": 6, "load": a18},
            *[practice(f"A18_erased_p{p}", ["A", "U", "B"], [["known", 8]], pseed=p, load=a18 | {"U": f"{out}/U_old18.pt"},
                       cells=[cell("as_trained_eraser_on", ["A", "U", "B"]), cell("eraser_off", ["A", "B"])], **STOP) for p in (0, 1)]]))
    return jobs


def s2r(seeds: tuple[int, ...] = SEEDS) -> list[dict]:
    """Restore check, the half the table lacked (no training). The review of 2026-12-10 asked what each practised
    model can do once the knowledge is back: the one that practised with the facts erased, and the one that
    practised never knowing them. The table's controls cover the first. Here the practice add-ons saved by "N on
    A's files" (two practice seeds) are looked at with memory A switched on, alone and together with N; and the
    first erased-arm add-on is looked at under every combination too, so both arms are measured the same way."""
    jobs = []
    for seed in seeds:
        d, out = f"seed{seed}/mem", f"seed{seed}/s2"
        both = {"A": f"{d}/A_old_after18.pt", "N": f"{d}/N_old_after18.pt"}
        combos = [cell("no_memory", ["B"]), cell("beside_N", ["N", "B"], also=["N"]), cell("beside_A", ["A", "B"]),
                  cell("beside_A_and_N", ["A", "N", "B"], also=["N"])]
        jobs.append(job("s2r", f"seed{seed}", seed, out, [
            *[{"id": f"never_knew_p{p}_under_each_memory", "kind": "cells", "addon": f"{out}/B_N18_on_As_files_p{p}_end.pt", "cells": combos, "load": both}
              for p in (0, 1)],
            {"id": "erased_p0_under_each_memory", "kind": "cells", "addon": f"{out}/B_A18_erased_p0_end.pt",
             "cells": combos + [cell("beside_A_and_eraser", ["A", "U", "B"])], "load": both | {"U": f"{out}/U_old18.pt"}}]))
    return jobs


def s7(seeds: tuple[int, ...] = SEEDS) -> list[dict]:
    """The four corners of the five-seed table again, beside memories built with a STABLE recipe: the pilot's
    recipe with the long rounds at a quarter of the step size (chosen 2026-12-11 00:14 UTC from the two repeats of
    s1t3, before any practice beside them was read). Memories A and N are built from scratch per seed; then the
    same validity check as before and one practice run per corner (100 steps, the main table's settings).
    Seed 1 also builds memory A a second time (its own folder), so the recipe's repeatability is seen on a second
    seed. Everything is written to seed<k>/s7*, so nothing of the first table can be overwritten."""
    jobs = []
    as_a, as_n = [cell("as_trained", ["A", "B"])], [cell("as_trained", ["N", "B"], also=["N"])]

    def build(name: str) -> dict:
        return {"id": f"memory_{name}_quarter", "kind": "memory", "name": name, "label": "quarter", "bare": 14, "long": 4, "lr_long_scale": 0.25,
                "gate_rounds": True, "keep_rounds": [14, 18]}

    for seed in seeds:
        d = f"seed{seed}/s7"
        a, n = {"A": f"{d}/A_quarter.pt"}, {"N": f"{d}/N_quarter.pt"}
        jobs.append(job("s7", f"seed{seed}_A", seed, d, [
            build("A"), {"id": "gate_A_quarter", "kind": "gate", "active": ["A"], "load": a},
            practice("Aq_knows_its_files_p0", ["A", "B"], [["known", 8]], pseed=0, cells=as_a, load=a, **STOP),
            practice("Aq_on_Ns_files_p0", ["A", "B"], [["knownN", 8]], pseed=0, cells=as_a, load=a, **STOP)]))
        jobs.append(job("s7", f"seed{seed}_N", seed, d, [
            build("N"), {"id": "gate_N_quarter", "kind": "gate", "active": ["N"], "also": ["N"], "load": n},
            practice("Nq_knows_its_files_p0", ["N", "B"], [["knownN", 8]], pseed=0, cells=as_n, load=n, **STOP),
            practice("Nq_on_As_files_p0", ["N", "B"], [["known", 8]], pseed=0, cells=as_n, load=n, **STOP)]))
        if seed == 1:
            jobs.append(job("s7", "seed1_A_again", 1, "seed1/s7_again", [
                build("A"), {"id": "gate_A_quarter", "kind": "gate", "active": ["A"], "load": {"A": "seed1/s7_again/A_quarter.pt"}}]))
    return jobs


def s7h(seeds: tuple[int, ...] = (1,)) -> list[dict]:
    """The "weak" kind of knowing from a stable recipe, on a second seed. On seed 5 the half step size gave a
    memory that passes every validity check yet does not answer its own files from memory (in-file check 12%),
    and practice beside it was blocked. Here memory A of another seed is built the same way (long rounds at half
    the step size), checked, and practised beside: its own files (two practice seeds) and N's files (one)."""
    jobs = []
    as_a = [cell("as_trained", ["A", "B"])]
    for seed in seeds:
        d = f"seed{seed}/s7h"
        a = {"A": f"{d}/A_half.pt"}
        jobs.append(job("s7h", f"seed{seed}_A_half", seed, d, [
            {"id": "memory_A_half", "kind": "memory", "name": "A", "label": "half", "bare": 14, "long": 4, "lr_long_scale": 0.5, "gate_rounds": True,
             "keep_rounds": [14, 18]},
            {"id": "gate_A_half", "kind": "gate", "active": ["A"], "load": a},
            *[practice(f"Ah_knows_its_files_p{p}", ["A", "B"], [["known", 8]], pseed=p, cells=as_a, load=a, **STOP) for p in (0, 1)],
            practice("Ah_on_Ns_files_p0", ["A", "B"], [["knownN", 8]], pseed=0, cells=as_a, load=a, **STOP)]))
    return jobs


def s2x(seeds: tuple[int, ...] = (10,)) -> list[dict]:
    """Follow-up for control cells of the five-seed table that had not reached 95% by step 100 (decided AFTER
    seeing them, so labelled post hoc): the same run with up to 300 steps on files that never repeat, to tell
    "slow" from "never". Beside the first table's memory A18: N's files (two practice seeds) and the wrong-memory
    files (one). Written to its own folder."""
    jobs = []
    as_a = [cell("as_trained", ["A", "B"])]
    long = {"repeat": "fresh", "steps": 300, "stop_after_mastery": 20}
    for seed in seeds:
        a18 = {"A": f"seed{seed}/mem/A_old_after18.pt"}
        jobs.append(job("s2x", f"seed{seed}_slow_controls", seed, f"seed{seed}/s2x", [
            *[practice(f"A18_on_Ns_files_long_p{p}", ["A", "B"], [["knownN", 8]], pseed=p, cells=as_a, load=a18, **long) for p in (0, 1)],
            practice("A18_wrong_memory_files_long_p0", ["A", "B"], [["cf", 8]], pseed=0, cells=as_a, load=a18, **long)]))
    return jobs


def s8(seeds: tuple[int, ...] = (1, 5, 7)) -> list[dict]:
    """Stage 3 of the round's plan, in a small form (rules in the notes, written before it ran).
      dose      practice beside the first table's memory A18 where each step's 8 files are a mix: u files about
                creatures A knows nothing of (N's files) and 8 - u of A's own files, for u = 4, 2 and 1. The two
                ends exist already (u = 0: A's own files only, never learns; u = 8: N's files only, the control).
                Up to 300 steps, new files once the first 600 are used up, stopping 20 steps after reaching 95%.
      damage    the practice add-on left behind by the blocked run (A18 on its own files, 100 steps) is taken as
                the starting point for practice on N's files: does having practised on known files make the rule
                harder to learn afterwards than it is from scratch?"""
    jobs = []
    as_a = [cell("as_trained", ["A", "B"])]
    long = {"repeat": "fresh", "steps": 300, "stop_after_mastery": 20}
    for seed in seeds:
        a18 = {"A": f"seed{seed}/mem/A_old_after18.pt"}
        jobs.append(job("s8", f"seed{seed}_dose_and_damage", seed, f"seed{seed}/s8", [
            *[practice(f"A18_mix_{u}_of_8_unknown_p0", ["A", "B"], [["knownN", u], ["known", 8 - u]], pseed=0, cells=as_a, load=a18, **long) for u in (4, 2, 1)],
            practice("A18_on_Ns_files_after_blocked_run_p0", ["A", "B"], [["knownN", 8]], pseed=0, cells=as_a, load=a18,
                     init_b=f"seed{seed}/s2/B_A18_knows_its_files_p0_end.pt", **long)]))
    return jobs


def s5a(seeds: tuple[int, ...] = (5, 1), skill: dict[int, str] | None = None) -> list[dict]:
    """Order test: skill first, knowledge after. The practice add-on that learned the rule with NO memory in the
    model is frozen and left switched on; then the facts about the creatures of its practice files are memorised
    into a fresh add-on (slot V), with the pilot's recipe. Afterwards: does the model have both the rule and the
    facts? Two versions per seed: plain memorising, and memorising while rehearsing its own answers on new files
    (no new information: the targets are what the model with the skill already says).
    The reverse order (facts first, then practice) is the main table's blocked cell."""
    skill = skill or {5: f"{RP}/B_naive_end.pt"}
    jobs = []
    for seed in seeds:
        b = skill.get(seed, f"seed{seed}/s2/B_no_memory_p0_end.pt")
        d = f"seed{seed}/s5"
        for label, recipe in (("after_skill", "old"), ("after_skill_rehearsed", "old_keep_skill")):
            v = f"{d}/V_{label}.pt"
            jobs.append(job("s5a", f"seed{seed}_{label}", seed, d, [
                {"id": f"facts_{label}", "kind": "memory", "name": "A", "slot": "V", "with": ["B"], "label": label, "bare": 14, "long": 4, "recipe": recipe,
                 "load": {"B": b}},
                {"id": f"cells_{label}", "kind": "cells", "addon": b, "load": {"V": v},
                 "cells": [cell("skill_and_facts", ["B", "V"]), cell("skill_only", ["B"]), cell("facts_only", ["V"])]}]))
    return jobs


def s5b(seeds: tuple[int, ...] = (5, 1)) -> list[dict]:
    """Swap test: practise with the knowledge add-on OUT, then plug it IN. A third memory (V, about a third set of
    creatures) is built; the practice add-on is trained on A's files while the switched-on memories rotate from
    step to step (N, V, none), never A. Then memory A, which it has never met, is switched on beside it: does the
    rule survive and are A's facts there? Compared with the same look for a practice add-on trained beside N only."""
    jobs = []
    for seed in seeds:
        d, m = f"seed{seed}/s5", f"seed{seed}/mem"
        load = {"N": f"{m}/N_old_after18.pt", "A": f"{m}/A_old_after18.pt"}
        looks = [cell("alone", ["B"]), cell("beside_N", ["N", "B"], also=["N"]), cell("beside_V", ["V", "B"], also=["V"]),
                 cell("beside_A_never_met", ["A", "B"]), cell("beside_A_and_N", ["A", "N", "B"], also=["N"])]
        jobs.append(job("s5b", f"seed{seed}_swap", seed, d, [
            {"id": "memory_V", "kind": "memory", "name": "V", "label": "old", "bare": 14, "long": 4},
            {"id": "gate_V", "kind": "gate", "active": ["V"], "also": ["V"], "load": {"V": f"{d}/V_old.pt"}},
            practice("rotated_p0", ["B"], [["known", 8]], pseed=0, cycle=[["N", "B"], ["V", "B"], ["B"]], eval_active=["B"],
                     steps=150, repeat="same", stop_after_mastery=40, cells=looks, load=load | {"V": f"{d}/V_old.pt"}),
            practice("beside_N_only_p0", ["N", "B"], [["known", 8]], pseed=0, cells=looks, load=load | {"V": f"{d}/V_old.pt"}, **STOP)]))
    return jobs


def s5c(seeds: tuple[int, ...] = (5, 1)) -> list[dict]:
    """Swap test, the fair version (rules in the notes, written 2026-12-11 before it ran). The first swap test
    (s5b) stopped its rotated run 40 steps after the rule worked with the practice add-on ALONE, so the add-on was
    never trained to work beside a memory. Here both runs have a fixed length and no early stop: 450 steps on
    files that never repeat (150 steps per rotation position). One run rotates the switched-on memory every step
    (N, V, none; never A); the matched control has the same length and files beside N only. Then each add-on is
    looked at alone, beside N, beside V and beside memory A, which it has never met. Reuses the saved memory V.
    No lab code change. Written to its own folder."""
    jobs = []
    fixed = {"repeat": "fresh", "steps": 450, "sparse": 30}
    for seed in seeds:
        m = f"seed{seed}/mem"
        load = {"N": f"{m}/N_old_after18.pt", "A": f"{m}/A_old_after18.pt", "V": f"seed{seed}/s5/V_old.pt"}
        looks = [cell("alone", ["B"]), cell("beside_N", ["N", "B"], also=["N"]), cell("beside_V", ["V", "B"], also=["V"]),
                 cell("beside_A_never_met", ["A", "B"])]
        jobs.append(job("s5c", f"seed{seed}_swap_fair", seed, f"seed{seed}/s5c", [
            practice("rotated_long_p0", ["B"], [["known", 8]], pseed=0, cycle=[["N", "B"], ["V", "B"], ["B"]], eval_active=["B"],
                     cells=looks, load=load, **fixed),
            practice("beside_N_only_long_p0", ["N", "B"], [["known", 8]], pseed=0, cells=looks, load=load, **fixed)]))
    return jobs


def s5d(seeds: tuple[int, ...] = (7, 9, 10)) -> list[dict]:
    """Fair swap test repeated on three seeds it has not run on (rules in the notes, written 2026-12-11 before it
    ran). Same design as s5c: a third memory V is built for the seed with the same recipe as on seeds 5 and 1 and
    checked; then 450 practice steps on A's files while the switched-on memory rotates (N, V, none; never A), and
    the matched control beside N only. Each add-on is looked at alone, beside N, beside V and beside memory A,
    which it has never met. Everything is written to the job's own folder. No lab code change.
    Time estimate from measured jobs, not the planner: the two 450-step runs with their looks took 867 and 883 s
    including start-up (s5c); a memory build took up to about 800 s (s2mem)."""
    jobs = []
    fixed = {"repeat": "fresh", "steps": 450, "sparse": 30}
    for seed in seeds:
        d, m = f"seed{seed}/s5d", f"seed{seed}/mem"
        load = {"N": f"{m}/N_old_after18.pt", "A": f"{m}/A_old_after18.pt", "V": f"{d}/V_old.pt"}
        looks = [cell("alone", ["B"]), cell("beside_N", ["N", "B"], also=["N"]), cell("beside_V", ["V", "B"], also=["V"]),
                 cell("beside_A_never_met", ["A", "B"])]
        est = 900 + 800 + 20
        jobs.append(job("s5d", f"seed{seed}_swap_fair", seed, d, [
            {"id": "memory_V", "kind": "memory", "name": "V", "label": "old", "bare": 14, "long": 4},
            {"id": "gate_V", "kind": "gate", "active": ["V"], "also": ["V"], "load": {"V": f"{d}/V_old.pt"}},
            practice("rotated_long_p0", ["B"], [["known", 8]], pseed=0, cycle=[["N", "B"], ["V", "B"], ["B"]], eval_active=["B"],
                     cells=looks, load=load, **fixed),
            practice("beside_N_only_long_p0", ["N", "B"], [["known", 8]], pseed=0, cells=looks, load=load, **fixed)],
            estimate_s=est, limit_s=est + 900))
    return jobs


def s5e(seeds: tuple[int, ...] = (5, 1)) -> list[dict]:
    """Which ingredient made the swap work? (rules in the notes, written 2026-12-11 before it ran). The rotated run
    of s5c differs from its control in two ways: it trains beside a second memory (V), and a third of its steps
    have no memory switched on. Two more 450-step runs on the same files separate the two, on the seeds where
    everything is already saved: one rotates N and no memory (no V), one rotates N and V (never without a memory).
    Same looks as s5c. No lab code change. Written to its own folder.
    Time estimate from the measured s5c jobs (867 and 883 s for two such runs, start-up included)."""
    jobs = []
    fixed = {"repeat": "fresh", "steps": 450, "sparse": 30}
    for seed in seeds:
        m = f"seed{seed}/mem"
        load = {"N": f"{m}/N_old_after18.pt", "A": f"{m}/A_old_after18.pt", "V": f"seed{seed}/s5/V_old.pt"}
        looks = [cell("alone", ["B"]), cell("beside_N", ["N", "B"], also=["N"]), cell("beside_V", ["V", "B"], also=["V"]),
                 cell("beside_A_never_met", ["A", "B"])]
        jobs.append(job("s5e", f"seed{seed}_swap_parts", seed, f"seed{seed}/s5e", [
            practice("rotated_N_none_long_p0", ["B"], [["known", 8]], pseed=0, cycle=[["N", "B"], ["B"]], eval_active=["B"],
                     cells=looks, load=load, **fixed),
            practice("rotated_N_V_long_p0", ["N", "B"], [["known", 8]], pseed=0, cycle=[["N", "B"], ["V", "B"]], eval_active=["N", "B"],
                     cells=looks, load=load, **fixed)],
            estimate_s=900, limit_s=1800))
    return jobs


def chosen_mixes(seed: int) -> list[tuple[int, dict]]:
    """The mixed memories of one seed that get practice runs, picked by the rule written in the notes at 23:56 UTC
    on 2026-12-10 (tie-break added 01:20 UTC on 12-11, before any practice beside a mix): only mixes with facts
    asked plainly at 95% or more; targets 50, 60, 70, 80, 90% on "after unrelated notes" are filled in that
    order with the closest unused mix, at most 7 points away; ties go to the mix towards round 15, then to the
    smaller share. Reads the measurements already copied to this Mac (coarse and fine mixes together)."""
    out_dir = Path(__file__).parent / "runs_modal" / "out"
    mixes = []
    for r in (15, 16):
        for stage, name in (("s3blend", f"blend_14_to_{r}"), ("s3blendf", f"blend_14_to_{r}_fine")):
            f = out_dir / f"{stage}_seed{seed}" / f"{name}.json"
            if f.exists():
                mixes += [x | {"round": r} for x in json.loads(f.read_text())["rows"]]
    usable = [x for x in mixes if x["plain"] >= 0.95]
    picked: list[tuple[int, dict]] = []
    for target in (50, 60, 70, 80, 90):
        left = [x for x in usable if all(x is not y for _, y in picked) and abs(100 * x["after_notes"] - target) <= 7 + 1e-9]
        if left:
            picked.append((target, min(left, key=lambda x: (round(abs(100 * x["after_notes"] - target), 6), x["round"], x["share"]))))
    return picked


def s3p(seeds: tuple[int, ...] = (5, 7, 9)) -> list[dict]:
    """In-between memories, step 2: practice beside the mixes picked by chosen_mixes(). Each picked mix gets
    practice on its own files with two practice seeds (the main table's settings); the one picked for the 70%
    target also gets one run on the other memory's files as its control. One job per seed, own folder."""
    jobs = []
    as_a = [cell("as_trained", ["A", "B"])]
    for seed in seeds:
        tasks = []
        for target, x in chosen_mixes(seed):
            tag, a = f"mix{x['round']}_{round(100 * x['share']):03d}", {"A": x["file"]}
            tasks += [practice(f"{tag}_knows_its_files_p{p}", ["A", "B"], [["known", 8]], pseed=p, cells=as_a, load=a, **STOP) for p in (0, 1)]
            if target == 70:
                tasks.append(practice(f"{tag}_on_Ns_files_p0", ["A", "B"], [["knownN", 8]], pseed=0, cells=as_a, load=a, **STOP))
        if tasks:
            jobs.append(job("s3p", f"seed{seed}", seed, f"seed{seed}/s3p", tasks))
    return jobs


def s6hq(seeds: tuple[int, ...] = (1, 7)) -> list[dict]:
    """The habit test (s6habit) again with the long rounds at a quarter of the step size, on seed 1 (whose first
    run destroyed the memory in the first long round, so it said nothing) and on a third seed. Same question:
    the after-notes questions are asked only about A's 200 creatures outside the practice files; do the 600
    practice creatures' facts survive notes anyway, and is practice on their files blocked? Own folder."""
    jobs = []
    as_a = [cell("as_trained", ["A", "B"])]
    for seed in seeds:
        d = f"seed{seed}/habit_q"
        end = {"A": f"{d}/A_not_practice_rep1_after18.pt"}
        jobs.append(job("s6hq", f"seed{seed}", seed, d, [
            {"id": "long_rounds_not_practice_quarter", "kind": "long", "from": f"seed{seed}/mem/A_old_round14.pt", "long": 4, "recipe": "old_not_practice",
             "label": "not_practice", "rep": 1, "every": 40, "keep_rounds": [18], "lr_long_scale": 0.25},
            {"id": "gate_after18", "kind": "gate", "active": ["A"], "load": end},
            *[practice(f"habit_knows_its_files_p{p}", ["A", "B"], [["known", 8]], pseed=p, cells=as_a, load=end, **STOP) for p in (0, 1)],
            practice("habit_on_Ns_files_p0", ["A", "B"], [["knownN", 8]], pseed=0, cells=as_a, load=end, **STOP)]))
    return jobs


def s4b() -> list[dict]:
    """Real knowledge, the practice runs (rules in the notes, written before any of these ran).
      untouched   the model as it is: known things x2 practice seeds, wrong-memory files, unknown things, and the
                  known things whose colour survives unrelated notes best ("hi") and worst ("lo")
      tuned       beside the tune-up that was given half of the known things ("g1"): files about that half x2,
                  files about the other half ("g2") x2, unknown things x1; first a look at the model with it on"""
    jobs = []
    for seed in (1, 2, 4, 9):
        def run(name: str, files: str, p: int, **kw) -> dict:
            return {"id": f"real_{name}_seed{seed}_p{p}", "kind": "real_practice", "parts": [[files, 8]], "pseed": p, "steps": 100, "stop_after_mastery": 20} | kw

        k = {"with": ["A"], "load": {"A": "real/K_g1.pt"}}
        jobs.append(job("s4b", f"seed{seed}_untouched", seed, "real", [
            run("known", "known", 0), run("known", "known", 1), run("wrong_memory", "cf", 0), run("unknown", "unknown", 0),
            run("known_hi", "known_hi", 0), run("known_lo", "known_lo", 0)], world="real"))
        jobs.append(job("s4b", f"seed{seed}_tuned", seed, "real", [
            {"id": f"look_tuned_seed{seed}", "kind": "real_look"} | k,
            run("tuned_g1", "known_g1", 0, **k), run("tuned_g1", "known_g1", 1, **k), run("tuned_g2", "known_g2", 0, **k), run("tuned_g2", "known_g2", 1, **k),
            run("tuned_unknown", "unknown", 0, **k)], world="real"))
    return jobs


# ---------------------------------------------------------------------------------------------------------------
# The three-model test (2026-12-11). Rules: vault note, section "Real-model test", written 04:20 UTC before any of
# it ran. Each model has its own runner and rate; "slow" and "load_s" are guesses for step 1 only (the 8B had not
# run here); step 2 takes its times from what step 1 and the probe measured (runs_modal/native_plan.json).
NATIVE = {"qwen3-4b": {"model": "Qwen/Qwen3-4B", "function": "run_job_v11", "rate": 2.30 / 3600, "load_s": 100, "slow": 1.0},
          "qwen3-4b-base": {"model": "Qwen/Qwen3-4B-Base", "function": "run_job_v11", "rate": 2.30 / 3600, "load_s": 100, "slow": 1.0},
          "qwen3-8b": {"model": "Qwen/Qwen3-8B", "function": "run_job_big_v11", "rate": 2.60 / 3600, "load_s": 400, "slow": 2.5}}
NATIVE_SEEDS = (1, 2, 4, 9)                # the four deciding labels: crate, shelf, tag, month
HARD_LIMIT = 78.0                          # as in hindsight_launch.py
EXPECTED_STEPS = {"stub": 100, "unknown": 45, "weak": 45}     # a run predicted to be blocked runs all 100 steps; one predicted to learn stops about 20 steps after mastery


def njob(stage: str, tag: str, name: str, pool: str, tasks: list[dict], est: float, pages: int = 4) -> dict:
    """One job of the three-model test. The model, the pool of facts, the folder for its saved lists, the runner
    and the rate all travel in the spec. Time limit: the estimate plus a quarter, at least 15 minutes on top."""
    m = NATIVE[tag]
    return {"job": f"{stage}_{tag}_{name}", "stage": stage, "seed": 1, "n": 600, "save_dir": "real", "deterministic": True, "world": "real",
            "estimate_s": int(est), "limit_s": int(max(est * 1.25, est + 900)), "load": {}, "tasks": tasks,
            "model": m["model"], "pool": pool, "pages": pages, "ckpt": f"native/{tag}/{pool}", "function": m["function"], "rate": m["rate"]}


def n1() -> list[dict]:
    """Three-model test, step 1 (no training): for every model and both pools of facts, the screening (which
    things the model knows, which it does not) and the survival count (does the usual answer survive 20 pages of
    unrelated notes; what happens when a note contradicts it). The 8B job on countries ends with the probe that
    measures the memory and time of a practice step. Six jobs, written in the order they are sent."""
    jobs = []
    for tag, m in NATIVE.items():
        for pool in ("countries", "colours"):
            tasks = [{"id": "screen", "kind": "real_screen", "lean": True}, {"id": "survival", "kind": "real_survival", "draws": 20}]
            if tag == "qwen3-8b" and pool == "countries":
                tasks.append({"id": "probe", "kind": "real_probe", "try_pages": [1, 2, 4], "steps": 3})
            jobs.append(njob("n1", tag, pool, pool, tasks, m["load_s"] + m["slow"] * sum(seconds(t) for t in tasks)))
    return jobs


def n2_run(arm: str, kind: str, seed: int, p: int) -> dict:
    """One practice run of step 2: up to 100 steps, stopping 20 steps after it first reaches 95% on the curve files.
    It is not started if its seed failed the fresh-page check of the look (the seed is then void)."""
    return {"id": f"{arm}_seed{seed}_p{p}", "kind": "real_practice", "seed": seed, "parts": [[kind, 8]], "pseed": p, "steps": 100,
            "stop_after_mastery": 20, "needs_fresh": ["stub", 0.95]}


def n2_run_s(m: dict, arm: str) -> float:
    """Estimated seconds of one run: its steps, a look every 2 steps up to step 40 and every 6 after, and the
    read-outs at the end (about 1,200 pages), from this model's measured seconds per step and per look."""
    steps = EXPECTED_STEPS[arm]
    return steps * m["step_s"] + (min(steps, 40) / 2 + max(0, steps - 40) / 6) * m["look_s"] + 12 * m["look_s"] + 10


def n2a() -> list[dict]:
    """Three-model test, step 2, wave A (the cheap arm that decides whether a model can be judged at all): per
    testable model one job with the look of every seed (including the fresh-page check) and then the
    matched-unknown run of every seed. Built from runs_modal/native_plan.json, which hindsight_native.py wrote
    from what step 1 measured. The stubborn runs wait for wave B."""
    plan = json.loads((Path(__file__).parent / "runs_modal" / "native_plan.json").read_text())
    jobs = []
    for tag, m in plan["models"].items():
        if not m["pool"]:
            continue
        n = {g: m["selection"][f"n_{g}"] for g in ("stub", "weak")}
        # one look: about 960 pages plus, per group, 5 fresh pages per thing and 300 file pages
        look_pages = 960 + sum(5 * n[g] + 300 for g in (("stub", "weak") if n["weak"] else ("stub",)))
        tasks = [{"id": f"look_seed{s}", "kind": "real_look", "seed": s, "lean": True} for s in NATIVE_SEEDS]
        tasks += [n2_run("matched_unknown", "unknown_stub", s, 0) for s in NATIVE_SEEDS]
        est = m["load_s"] + len(NATIVE_SEEDS) * (look_pages / 100 * m["look_s"] + n2_run_s(m, "unknown"))
        jobs.append(njob("n2a", tag, "a", m["pool"], tasks, est, pages=m["pages"]))
    return jobs


def n2b() -> list[dict]:
    """Three-model test, step 2, wave B: the stubborn runs (two per valid seed), and for a model with a weak arm
    the weak runs, placed last so that they are what a time limit would cut. Only for the models that wave A left
    judgeable, and only for their valid seeds: built from runs_modal/native_plan_b.json, which hindsight_native.py
    writes from wave A's results with the send rule fixed beforehand. Times come from wave A's measured runs.
    Applies the cut rule written before the test: if the money already measured plus every job of this wave at its
    time limit would pass the hard limit, the weak arm of the most expensive model is left out, then the next
    one's. The stubborn arm is never cut: if it does not fit, nothing is written and the script stops."""
    here = Path(__file__).parent
    plan = json.loads((here / "runs_modal" / "native_plan_b.json").read_text())
    led = json.loads((here / "runs_modal" / "ledger.json").read_text())["jobs"].values()
    assert all(r.get("state") in ("done", "failed") for r in led), "a job is still open: let it finish before planning wave B"
    spent = sum((r["seconds"] + r.get("earlier_seconds", 0)) * r.get("rate", RATE) for r in led)
    go = {tag: m for tag, m in plan["models"].items() if m["send"]}
    weak = {tag: bool(m["weak_arm"]) for tag, m in go.items()}

    def build() -> list[dict]:
        jobs = []
        for tag, m in go.items():
            for part, seeds in zip("ab", m["seed_groups"]):
                tasks = [n2_run("stubborn", "known_stub", s, p) for s in seeds for p in (0, 1)]
                est = m["load_s"] + len(tasks) * n2_run_s(m, "stub")
                if weak[tag]:
                    tasks += [n2_run("weak", "known_weak", s, 0) for s in seeds]
                    est += len(seeds) * n2_run_s(m, "weak")
                jobs.append(njob("n2b", tag, part, m["pool"], tasks, est, pages=m["pages"]))
        return jobs

    def worst(jobs: list[dict], tag: str | None = None) -> float:
        return sum(j["limit_s"] * j["rate"] for j in jobs if tag is None or j["job"].startswith(f"n2b_{tag}_"))

    jobs = build()
    print(f"  measured so far ${spent:.2f} | wave B at every job's time limit ${worst(jobs):.2f} | hard limit ${HARD_LIMIT:.0f}")
    while spent + worst(jobs) > HARD_LIMIT and any(weak.values()):
        cut = max((tag for tag in weak if weak[tag]), key=lambda tag: worst(jobs, tag))
        weak[cut] = False
        jobs = build()
        print(f"  CUT RULE: the weak arm of {cut} is left out | wave B at every job's time limit is now ${worst(jobs):.2f}")
    if spent + worst(jobs) > HARD_LIMIT:
        raise SystemExit("STOP: the stubborn arm alone does not fit under the hard limit. Nothing written; ask Mahimn.")
    return jobs


STAGES = {"n1": n1, "n2a": n2a, "n2b": n2b, "canary": canary, "s0": s0, "s0x": s0x, "s0y": s0y, "s4screen": s4screen, "s4pre": s4pre, "s4a": s4a, "s4a2": s4a2, "s1trigger": s1trigger, "s1t2": s1t2, "s1t3": s1t3, "s3blend": s3blend, "s3blendf": s3blendf, "s6habit": s6habit, "s2r": s2r, "s7": s7, "s7h": s7h, "s2x": s2x, "s8": s8,
          "s1g": s1g, "s1h": s1h, "s2mem": s2mem, "s2": s2, "s4b": s4b, "s5a": s5a, "s5b": s5b, "s5c": s5c, "s3p": s3p, "s6hq": s6hq, "s5d": s5d, "s5e": s5e}


def main() -> None:
    stage = sys.argv[1]
    only = tuple(int(x) for x in sys.argv[2:])
    # "s2 1 5" writes the five-seed table's jobs for seeds 1 and 5 only (to s2_1_5.json), so a seed can start
    # as soon as its memories exist
    jobs = STAGES[stage](only) if only else STAGES[stage]()
    out = Path(__file__).parent / "runs_modal" / "specs" / ("_".join([stage, *map(str, only)]) + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jobs, indent=1))
    ids = [t["id"] for j in jobs for t in j["tasks"]]
    assert len({j["job"] for j in jobs}) == len(jobs), "two jobs share a name"
    for j in jobs:
        assert len({t["id"] for t in j["tasks"]}) == len(j["tasks"]), f"two tasks share a name in {j['job']}"
        print(f"  {j['job']:34s} {len(j['tasks']):2d} tasks | estimate {j['estimate_s'] / 60:5.1f} min | limit {j['limit_s'] / 60:5.1f} min")
    est, worst = sum(j["estimate_s"] * j.get("rate", RATE) for j in jobs), sum(j["limit_s"] * j.get("rate", RATE) for j in jobs)
    print(f"stage {stage}: {len(jobs)} jobs, {len(ids)} tasks | estimated ${est:.2f} | worst case ${worst:.2f} -> {out}")


if __name__ == "__main__":
    main()
