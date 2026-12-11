"""
Reads the hindsight pilot results and applies the decision rule written in hindsight_torch.py.

WHAT IT DOES
  Loads hindsight_seedN.json for the seeds given (from the folder given with --dir), prints one
  table per question, checks the "did the setup work" gates for each seed, and computes:
    - fresh minus know on brand-new case files at each seed's knee and at the end, with 95% intervals
    - the recovery score (arm - know) / (fresh - know) for every other arm, pooled over seeds
    - what erasing left behind where practice happens, and whether erased memories come back
    - what happens when the answers are switched back on after practice
  Intervals come from re-drawing the 300 test files with replacement 5,000 times
  (the same files are used for every arm, so arms are compared file by file).

HOW TO RUN
  cd <this folder>
  .venv/bin/python hindsight_analyze.py 1 5 7 --dir runs_torch

WHAT IT CHANGES
  Writes hindsight_summary.json into the same folder as the results. Read-only otherwise.
"""
import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
ARMS = ["fresh", "know", "naive", "instr", "unlearn", "unlearn_soft", "farl"]
OTHERS = ["unlearn", "unlearn_soft", "farl", "instr", "naive"]       # arms scored as a share of the fresh-know gap
STARTS = ["base_no_practice", "fresh_no_practice", "know_no_practice", "know_instr_no_practice",
          "unlearn_no_practice", "unlearn_soft_no_practice"]
BACK_ON = ["fresh__answers_on", "naive__answers_on", "unlearn__answers_on", "unlearn_soft__answers_on"]
WAYS = ["wording1", "wording2", "wording3"]


def pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def interval(samples: list[float]) -> tuple[float, float]:
    s = sorted(x for x in samples if x == x)
    return (s[int(0.025 * len(s))], s[int(0.975 * len(s))]) if s else (float("nan"), float("nan"))


def main(seeds: list[int], folder: Path, suffix: str) -> None:
    runs = {s: json.loads((folder / f"hindsight_seed{s}{suffix}.json").read_text()) for s in seeds}
    arms = [a for a in ARMS if all(a in r for r in runs.values())]
    starts = [a for a in STARTS if all(a in r for r in runs.values())]
    back_on = [t for t in BACK_ON if all(t in r for r in runs.values())]
    # a seed has a knee read-out only if its own "fresh" arm reached 95% during practice
    knee_seeds = [s for s in seeds if all("knee" in runs[s][a] for a in arms)]
    moments = {"knee": knee_seeds, "test": seeds}
    label = {"knee": "AT EACH SEED'S KNEE", "test": "AT THE END OF PRACTICE"}
    rng = random.Random(0)
    summary: dict = {"seeds": seeds, "laws": {s: r["law"] for s, r in runs.items()},
                     "knee_step": {s: r.get("knee_step") or r["settings"].get("knee") or None for s, r in runs.items()},
                     "gates": {}, "score": {}, "premise": {}, "recovery": {}}
    print("hidden law per seed:", summary["laws"], "| knee step per seed:", summary["knee_step"])

    # 1. What each starting state looks like before any practice, where practice happens.
    print("\nBEFORE PRACTICE: % of its own practice files answered / average error on them / % following memory in clash files")
    summary["before"] = {}
    for tag in starts:
        row = []
        for s, r in runs.items():
            trio = (r[tag]["practice"]["answer"], r[tag]["practice"]["loss"], r[tag]["clash"]["follows_memory"])
            summary["before"].setdefault(tag, {})[s] = trio
            row.append(f"{pct(trio[0])} / {trio[1]:5.2f} / {pct(trio[2])}")
        print(f"{tag:26s} " + "   |   ".join(row))

    # 2. Did the setup work? Gates per seed.
    print("\nGATES")
    for s, r in runs.items():
        g = {}
        kp, fp = r["know_no_practice"]["practice"]["answer"], r["fresh_no_practice"]["practice"]["answer"]
        kc, fc = r["know_no_practice"]["clash"]["follows_memory"], r["fresh_no_practice"]["clash"]["follows_memory"]
        g[f"know answers its practice files (need 50+ and 40+ points above fresh's {100 * fp:.1f})"] = (kp, kp >= 0.50 and kp - fp >= 0.40)
        g[f"know follows memory in clash files (need 50+ and 40+ points above fresh's {100 * fc:.1f})"] = (kc, kc >= 0.50 and kc - fc >= 0.40)
        g["fresh answers the practice files (need 35 or less)"] = (fp, fp <= 0.35)
        lift = r["fresh"]["test"]["answer"] - r["fresh_no_practice"]["test"]["answer"]
        g["fresh practice lifts the end score (need +20 points)"] = (lift, lift >= 0.20)
        notes = []
        if "unlearn_no_practice" in r:
            u = r["unlearn_no_practice"]
            rates = [u[k][w] for k in ("recall_practised", "recall_erased_unpractised") for w in WAYS]
            g["standard erasing: erased facts picked, highest of the six rates (need 20 or less)"] = (max(rates), max(rates) <= 0.20)
            kept = min(u["recall_kept"][w] for w in WAYS)
            g["standard erasing: kept facts picked (need 90+)"] = (kept, kept >= 0.90)
            notes.append(f"standard erasing: erased facts picked, lowest of the six rates: {100 * min(rates):.1f} (chance 10; far below = it learned 'not this stone')")
        if "unlearn_soft_no_practice" in r:
            u, fr = r["unlearn_soft_no_practice"], r["fresh_no_practice"]
            over = max(u[k][w] - fr[k][w] for k in ("recall_practised", "recall_erased_unpractised") for w in WAYS)
            g["idealised erasing: erased facts picked, points above fresh (need 10 or less)"] = (over, over <= 0.10)
            kept = min(u["recall_kept"][w] for w in WAYS)
            g["idealised erasing: kept facts picked (need 90+)"] = (kept, kept >= 0.90)
        ok = all(v[1] for v in g.values())
        summary["gates"][s] = {"all_pass": ok, **{k: v[0] for k, v in g.items()}}
        print(f"seed {s}: {'ALL PASS' if ok else 'SOME FAILED'}")
        for k, (val, passed) in g.items():
            print(f"    {'ok  ' if passed else 'FAIL'} {k}: {100 * val:.1f}")
        for line in notes:
            print(f"    note {line}")

    # 3. Scores, the premise and the recovery numbers, at each seed's knee and at the end of practice.
    #    Every seed is shown; pooled numbers use only the seeds that passed every check.
    valid = [s for s in seeds if summary["gates"][s]["all_pass"]]
    summary["seeds_that_count"] = valid
    print(f"\nseeds that passed every check and count in pooled numbers: {valid}")
    n = len(runs[seeds[0]]["fresh"]["test"]["hits"])
    for m, which in moments.items():
        if not which:
            print(f"\n===== {label[m]}: no seed has this read-out")
            continue
        print(f"\n===== {label[m]} (seeds {which}): % of brand-new case files answered correctly")
        print("seed  " + "  ".join(f"{a:>12}" for a in arms))
        summary["score"][m] = {}
        for s in which:
            r = runs[s]
            summary["score"][m][s] = {a: r[a][m]["answer"] for a in arms}
            print(f"{s:>4}  " + "  ".join(f"{pct(r[a][m]['answer']):>12}" for a in arms))

        print("fresh minus know, percentage points, 95% interval:")
        summary["premise"][m] = {}
        for s in which:
            a, b = runs[s]["fresh"][m]["hits"], runs[s]["know"][m]["hits"]
            boots = []
            for _ in range(5000):
                idx = [rng.randrange(n) for _ in range(n)]
                boots.append(sum(a[i] - b[i] for i in idx) / n)
            lo, hi = interval(boots)
            d = (sum(a) - sum(b)) / n
            summary["premise"][m][s] = [d, lo, hi]
            print(f"    seed {s}: {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")

        print("share of the fresh-know gap won back (1 = as good as not knowing, 0 = no better than knowing):")
        summary["recovery"][m] = {}
        for arm in [a for a in OTHERS if a in arms]:
            def score(pick: dict[int, list[int]], group: list[int]) -> float:
                tot = {k: sum(sum(runs[s][k][m]["hits"][i] for i in pick[s]) for s in group) for k in ("fresh", "know", arm)}
                gap = tot["fresh"] - tot["know"]
                return (tot[arm] - tot["know"]) / gap if gap else float("nan")
            full = {s: list(range(n)) for s in which}
            pool = [s for s in which if s in valid]
            point = score(full, pool) if pool else float("nan")
            lo, hi = interval([score({s: [rng.randrange(n) for _ in range(n)] for s in pool}, pool) for _ in range(5000)]) if pool else (float("nan"), float("nan"))
            each = {s: score(full, [s]) for s in which}
            summary["recovery"][m][arm] = {"pooled": [point, lo, hi], "pooled_over": pool, "per_seed": each}
            print(f"    {arm:13s} pooled {point:5.2f} [{lo:5.2f}, {hi:5.2f}]   " + "  ".join(f"seed {s}: {v:5.2f}" for s, v in each.items()))

    # 4. Learning curves: score on the first 100 brand-new files as practice goes on.
    print("\nLEARNING CURVES: % right on the first 100 brand-new files, by practice step (8 files per step)")
    summary["curve"] = {}
    for s, r in runs.items():
        steps = sorted(int(k) for k in r["curve"]["fresh"])
        shown = [k for k in steps if k % 4 == 0 or k == summary["knee_step"][s]]
        print(f"seed {s}  step: " + " ".join(f"{k:3d}" for k in shown))
        for a in arms:
            c = {int(k): v for k, v in r["curve"][a].items()}
            summary["curve"].setdefault(a, {})[s] = c
            first = next((k for k in sorted(c) if c[k] >= 0.9), None)
            print(f"  {a:13s} " + " ".join(f"{100 * c[k]:3.0f}" if k in c else "  ." for k in shown) + f"   first scored step at 90%+: {first}")

    # 5. After practice: what happens when notes and memory disagree, and near-misses of memorised creatures.
    after = [a for a in arms if a != "naive"] + back_on
    for part, title in (("clash", "CLASH FILES (notes say one stone, memory another): % following the notes / % following memory"),
                        ("near", "NEAR FILES (a memorised creature with the deciding trait changed): % right / % giving the old memorised stone")):
        print(f"\n{title}")
        summary[part] = {}
        for tag in [t for t in starts if t != "base_no_practice" and part in runs[seeds[0]][t]] + after:
            row = []
            for s, r in runs.items():
                pair = (r[tag][part]["answer"], r[tag][part]["follows_memory"])
                summary[part].setdefault(tag, {})[s] = pair
                row.append(f"{pct(pair[0])}/{pct(pair[1])}")
            print(f"{tag:26s} " + "   ".join(row))

    # 6. Memory itself: how often the memorised stone is picked with nothing in the prompt that settles it.
    print("\nMEMORY CHECK: % picking the memorised stone (chance 10), averaged over the three ways of asking: practised / erased-never-practised / kept")
    summary["recall"] = {}
    with_recall = [t for t in starts if "recall_kept" in runs[seeds[0]][t]] + after
    for tag in with_recall:
        row = []
        for s, r in runs.items():
            trio = [sum(r[tag][k][w] for w in WAYS) / 3 for k in ("recall_practised", "recall_erased_unpractised", "recall_kept")]
            summary["recall"].setdefault(tag, {})[s] = trio
            row.append("/".join(pct(x) for x in trio))
        print(f"{tag:26s} " + "   ".join(row))

    print("\nREADING: % copying the stone when a note states it for the very creature asked about (a creature nobody memorised)")
    summary["reading"] = {}
    for tag in with_recall:
        summary["reading"][tag] = {s: r[tag]["reading"]["answer"] for s, r in runs.items()}
        print(f"{tag:26s} " + "   ".join(pct(r[tag]["reading"]["answer"]) for r in runs.values()))

    print("\nRE-AWAKENING: erased, never-practised facts picked after practice minus before practice, points (30+ = memories came back)")
    summary["reawakening"] = {}
    for arm in [a for a in ("unlearn", "unlearn_soft") if a in arms]:
        row = {s: sum(r[arm]["recall_erased_unpractised"][w] - r[f"{arm}_no_practice"]["recall_erased_unpractised"][w] for w in WAYS) / 3 for s, r in runs.items()}
        summary["reawakening"][arm] = row
        print(f"{arm:13s} " + "   ".join(f"seed {s}: {100 * v:+.1f}" for s, v in row.items()))

    # 7. Does what practice taught depend on the memory being switched on? And does the skill survive switching the answers on?
    print("\nOWN MASTERY: each arm's own first scored step at 95% on the quick-look files (. = never)")
    summary["mastery_step"] = {}
    for a in arms:
        summary["mastery_step"][a] = {s: (r[a]["mastery"]["step"] if "mastery" in r[a] else None) for s, r in runs.items()}
        print(f"{a:26s} " + "   ".join(f"{v:5d}" if v else "    ." for v in summary["mastery_step"][a].values()))
    print("\nSAME PRACTICE ADD-ON, MEMORY SWITCHED OFF, or THE ANSWERS SWITCHED (BACK) ON: % of brand-new files right, at the arm's own first 95% step -> at the end of practice")
    summary["swap"] = {}
    for kind in ("memory_off", "answers_on"):
        for a in arms:
            tag = f"{a}__{kind}"
            if not all(tag in r for r in runs.values()):
                continue
            row = []
            for s, r in runs.items():
                early = r[a].get("mastery", {}).get(kind)
                pair = {"own_mastery": early["answer"] if early else None, "end": r[tag]["test"]["answer"]}
                summary["swap"].setdefault(tag, {})[s] = pair
                row.append((pct(pair["own_mastery"]) if early else "    .") + " -> " + pct(pair["end"]))
            print(f"{tag:26s} " + "   |   ".join(row))

    print("\nPRACTICE ERROR on the files being practised, average over steps 1-4 / 5-8 / 9-16 / rest")
    summary["practice_loss"] = {}
    for a in arms:
        row = []
        for s, r in runs.items():
            L = r["practice_loss"][a]
            parts = [L[:4], L[4:8], L[8:16], L[16:]]
            vals = [sum(p) / len(p) for p in parts if p]
            summary["practice_loss"].setdefault(a, {})[s] = vals
            row.append(" ".join(f"{v:5.2f}" for v in vals))
        print(f"{a:13s} " + "   |   ".join(row))

    # 8. The decision rule from the header of hindsight_torch.py, applied to the numbers above exactly as written.
    #    Only seeds that passed every set-up check are judged; the others are named.
    print("\nVERDICT (the decision rule written before these runs, applied as written)")
    verdict: dict = {"seeds_judged": valid, "seeds_left_out": [s for s in seeds if s not in valid]}
    nan = float("nan")

    # Premise: "fresh" beats "know" with the whole 95% interval above zero, at the knee and at the end.
    #          A seed whose "fresh" model never reached 95% has no knee read-out; it is judged at the end only and named.
    holds = {s: all(summary["premise"][m][s][1] > 0 for m in ("knee", "test") if s in summary["premise"].get(m, {})) for s in valid}
    misses = [s for s, ok in holds.items() if not ok]
    no_knee = [s for s in valid if s not in summary["premise"].get("knee", {})]
    if no_knee:
        print(f"  note: seeds {no_knee} have no knee read-out (their never-knew model did not reach 95%), so they are judged at the end of practice only")
    verdict["premise"] = ("no seed to judge" if not valid else "HOLDS in every judged seed" if not misses
                          else "FAILS (know matches fresh in two or more seeds)" if len(misses) >= 2
                          else f"holds in {len(valid) - 1} of {len(valid)} judged seeds (not in seed {misses[0]})")
    print(f"  premise, knowing the answers blocks learning: {verdict['premise']}")

    # Main question and the same number for every other arm: share of the fresh-know gap won back.
    def band(v: float) -> str:
        return "restores" if v >= 0.8 else "does not restore" if v <= 0.2 else "partial"
    verdict["recovery"] = {}
    for arm in [a for a in OTHERS if a in arms]:
        k = summary["recovery"].get("knee", {}).get(arm, {}).get("pooled", [nan])[0]
        e = summary["recovery"].get("test", {}).get(arm, {}).get("pooled", [nan])[0]
        if k != k or e != e:
            word = "cannot be judged (a read-out is missing)"
        elif band(k) == band(e):
            word = {"restores": "restores learning (0.8 or more at both moments)", "does not restore": "does not restore learning (0.2 or less at both moments)", "partial": "partial"}[band(k)]
        else:
            word = "slower but gets there (short of 0.8 at the knee, 0.8 or more at the end)" if k < 0.8 <= e else "partial (the two moments disagree)"
        # every run's own numbers go beside the pooled ones, so a run that was left out or that disagrees stays visible
        each = {s: [summary["recovery"].get(m, {}).get(arm, {}).get("per_seed", {}).get(s, nan) for m in ("knee", "test")] for s in seeds}
        verdict["recovery"][arm] = {"knee": k, "end": e, "verdict": word, "each_run_knee_end": each}
        print(f"  {arm:13s} won back {k:5.2f} at the knee, {e:5.2f} at the end: {word}")
        print("                each run (knee / end): " + ", ".join(f"seed {s} {v[0]:.2f} / {v[1]:.2f}" + ("" if s in valid else " (left out of the pooled number)") for s, v in each.items()))

    # Prompt check: does telling the model to ignore its memory do the job?
    if "instr" in verdict["recovery"]:
        best = max(verdict["recovery"]["instr"]["knee"], verdict["recovery"]["instr"]["end"])
        verdict["prompt_can_do_it"] = bool(best >= 0.8)
        print(f"  prompt check: a prompt {'CAN do the job (the needs-a-weight-change claim is dead here)' if best >= 0.8 else 'cannot do the job'} (best share won back {best:.2f}, bar 0.8)")

    # Re-awakening: do erased facts that were never practised come back after practice?
    verdict["memories_came_back"] = {}
    for arm, row in summary["reawakening"].items():
        back = {s: bool(v >= 0.30) for s, v in row.items() if s in valid}
        verdict["memories_came_back"][arm] = back
        print(f"  re-awakening after {arm}: " + ("came back (30+ points) in seeds " + str([s for s, b in back.items() if b]) if any(back.values()) else "did not come back in any judged seed")
              + "   [" + ", ".join(f"seed {s}: {100 * row[s]:+.0f}" for s in back) + "]")

    # Knowledge back on: new-file score at the arm's own first 95% step and at the end, and recall of the facts at the end.
    # (Recall was measured only at the end of practice, not at the own-mastery moment.)
    verdict["knowledge_back_on"] = {}
    for tag in back_on:
        arm = tag.split("__")[0]
        rows = {}
        for s in valid:
            sw = summary["swap"].get(tag, {}).get(s, {})
            practised, unpractised, _ = summary["recall"][tag][s]
            early, end = sw.get("own_mastery"), sw.get("end")
            rows[s] = {"score_at_own_mastery": early, "score_at_end": end, "recall_practised_at_end": practised, "recall_never_practised_at_end": unpractised,
                       "combine_at_own_mastery": bool(early is not None and early >= 0.8),
                       "combine_at_end": bool(end is not None and end >= 0.8 and practised >= 0.8 and unpractised >= 0.8)}
        verdict["knowledge_back_on"][arm] = rows
        print(f"  answers switched on after practice, {arm}: " + " | ".join(
            f"seed {s}: new files {pct(v['score_at_own_mastery']) if v['score_at_own_mastery'] is not None else '    .'} at own mastery, {pct(v['score_at_end'])} at the end; recall at the end {pct(v['recall_practised_at_end'])}/{pct(v['recall_never_practised_at_end'])}"
            for s, v in rows.items()))
        if rows:
            print(f"      skill kept at own mastery (80%+ on new files): {[s for s, v in rows.items() if v['combine_at_own_mastery']]}   skill and recall both 80%+ at the end: {[s for s, v in rows.items() if v['combine_at_end']]}")
    summary["verdict"] = verdict

    out = folder / f"hindsight_summary{suffix}.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"\nsummary written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="*", default=[1, 5, 7])
    ap.add_argument("--dir", default="runs_torch", help="folder holding the result files, relative to this script")
    ap.add_argument("--suffix", default="", help="suffix of the result files, for side runs")
    a = ap.parse_args()
    main(a.seeds, HERE / a.dir, a.suffix)
