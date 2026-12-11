"""
Hindsight diagnostics: the report. Applies the readings that were fixed BEFORE the runs (they are written in
the header of hindsight_diag.py) to the result files, and prints the verdicts in plain words.

WHY THIS EXISTS
  So the verdicts come from the rules written down in advance and not from a reading made up after seeing the
  numbers. Every threshold used here is quoted from that header.

HOW TO RUN
  cd <this folder>
  .venv/bin/python hindsight_diag_report.py              (reads runs_torch/diag_*.json, and runs_torch/diag_low/
                                                          for the controls run on the weak memory state)
  .venv/bin/python hindsight_diag_report.py some_folder  (reads another folder, e.g. a dry run)

WHAT IT CHANGES
  Read-only, except that it writes one small file, diag_summary.json, into the folder it read from.
  Places no orders and touches no accounts.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs_torch"
SEED = 5


def load(name: str) -> dict | None:
    """One result file, or None if that stage never ran."""
    path = SRC / name
    return json.loads(path.read_text()) if path.exists() else None


def pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def curve_at(curve: dict, step: int) -> float | None:
    """The score at the last scored step at or before `step` (curves are scored every few steps)."""
    done = [int(k) for k in curve if int(k) <= step]
    return curve[str(max(done))] if done else None


def swing_report(d: dict, label: str) -> dict:
    """The memorising recipe run several times from one identical saved state."""
    print(f"\n=== SWING ({label}): the 4 long memorising rounds, run {len(d['repeats'])} times from the identical saved state")
    out: dict = {"repeats": []}
    for i, rep in enumerate(d["repeats"], 1):
        gates = [(r["gate"]["practice_files"], r["gate"]["clash_follows_memory"]) for r in rep["rounds"] if "gate" in r]
        checks = [c["practice"]["answer"] for c in rep["checks"]]
        nearest = [c["practice"]["nearest"] for c in rep["checks"]]
        jumps = [abs(b - a) for a, b in zip(checks, checks[1:])]
        end = rep["rounds"][-1]["gate"]
        row = {"end_practice_files": end["practice_files"], "end_clash_follows_memory": end["clash_follows_memory"],
               "round_ends": gates, "checks": checks, "big_jumps": sum(j >= 0.30 for j in jumps),
               "largest_jump": max(jumps, default=0.0), "end_kinds": end["practice"], "end_new_file_kinds": end["test"]}
        out["repeats"].append(row)
        print(f"  repeat {i}: practice files answered from memory at the end of rounds 15-18: "
              + " ".join(pct(g[0]) for g in gates) + f" | follows memory in disagreement files at the end: {pct(end['clash_follows_memory'])}")
        if checks:
            print(f"     checked every {d['settings']['every']} long steps: " + " ".join(f"{100 * c:.0f}" for c in checks))
            print(f"     share copying the most similar note at those checks: " + " ".join(f"{100 * c:.0f}" for c in nearest))
            print(f"     jumps of 30+ points between neighbouring checks: {row['big_jumps']} (largest {100 * row['largest_jump']:.0f} points)")
        kinds = end["practice"]
        print(f"     kinds of answer on practice files at the end: right {pct(kinds['answer'])}, most similar note {pct(kinds['nearest'])},"
              f" another note {pct(kinds['other_note'])}, a stone not in the notes {pct(kinds['absent'])}")
        if "long_summary" in rep["rounds"][0]:
            first, bare = rep["rounds"][0]["long_summary"], rep["rounds"][0]["short_summary"]
            row["first_long_steps_moved"], row["bare_part_moved"] = first["moved_first_10_mean"], bare["moved_median"]
            print(f"     weights moved per step: first 10 long steps {first['moved_first_10_mean']:.3f}, long part median"
                  f" {first['moved_median']:.3f}, bare part median {bare['moved_median']:.3f}")
    ends = [r["end_practice_files"] for r in out["repeats"]]
    spread = max(ends) - min(ends) if ends else 0.0
    out["spread_of_ends"] = spread
    # the fixed rule: 30+ points between repeat ends, or 30+ point jumps between neighbouring checks at least twice in one repeat
    out["lottery"] = spread >= 0.30 or any(r["big_jumps"] >= 2 for r in out["repeats"])
    out["any_failed"] = any(e < 0.5 for e in ends)
    print(f"  ends: {[round(e, 3) for e in ends]}; furthest apart {100 * spread:.0f} points")
    print(f"  VERDICT by the rule fixed beforehand: {'LOTTERY' if out['lottery'] else 'not a lottery on these repeats'}"
          f" (30+ points between ends, or two 30+ point jumps inside one repeat)")
    if not out["any_failed"]:
        print("  No repeat failed the memory check (below 50%), so the 4% failure was NOT reproduced here and its cause stays unknown.")
    else:
        for i, r in enumerate(out["repeats"], 1):
            if r["end_practice_files"] < 0.5:
                hit = r["end_kinds"]["nearest"] >= 0.60
                print(f"  Failed repeat {i}: the failure named in advance (copies the most similar note on 60%+ of practice files) is"
                      f" {'CONFIRMED' if hit else 'NOT confirmed'} ({pct(r['end_kinds']['nearest'])}).")
    for part in d.get("where_repeats_part", []):
        print(f"  repeats {part['pair'][0]} and {part['pair'][1]} first differ in training error at long step: {part['first_step_with_gap_above']}")
        out.setdefault("first_split", []).append(part)
    return out


def practice_report(ctl: dict, wa: dict | None, label: str = "") -> dict:
    """The plain-method control: does 'knowing blocks learning' hold with SGD as well as with Adam?"""
    print(f"\n=== PLAIN TRAINING METHOD{label}: 'knows the answers' against 'never knew', with Adam and with plain SGD")
    out: dict = {}
    s = ctl["sgd_step_size_search"]
    print(f"  SGD step size, chosen on the model with no memories: {s['chosen_lr']:.4g} (x{s['chosen_multiple']:g} of the reference)."
          f" Tried: " + ", ".join(f"{k}: first 95% at step {v['first_step_at_95']}" for k, v in s["tried"].items()))
    arms = {"no memories (Adam)": ctl.get("naive_adam"), "never knew (Adam)": ctl.get("fresh_adam"),
            "knows (Adam)": (wa or {}).get("know_adam"), "never knew (SGD)": ctl.get("fresh_sgd"), "knows (SGD)": (wa or {}).get("know_sgd")}
    for name, a in arms.items():
        if a is None:
            print(f"  {name:<20} not run")
            continue
        first = a["practice_loss"][0]
        out[name] = {"first_step_at_95": a["first_step_at_95"], "end": a["end_new_files"]["answer"], "steps": a["steps"],
                     "first_error": first, "curve": a["curve"], "size": a["size"]["total"]}
        print(f"  {name:<20} first step at 95%: {str(a['first_step_at_95']):>4} | end on new files {pct(a['end_new_files']['answer'])}"
              f" after {a['steps']} steps | practice error at step 1: {first:6.2f} | add-on size {a['size']['total']:.2f}")
    for kind in ("Adam", "SGD"):
        fresh, know = out.get(f"never knew ({kind})"), out.get(f"knows ({kind})")
        if not fresh or not know:
            continue
        if fresh["first_step_at_95"] is None:
            verdict = "UNINFORMATIVE (never-knew did not reach 95%)"
            at = None
        else:
            at = curve_at(know["curve"], fresh["first_step_at_95"])
            # fixed rule: general if knows is at 30% or less at that step and at the end; artifact if knows reaches 80%+ of never-knew
            if at is not None and at <= 0.30 and know["end"] <= 0.30:
                verdict = "GENERAL: knowing blocks learning with this method too"
            elif know["end"] >= 0.8 * fresh["end"]:
                verdict = "ARTIFACT: the knows model learned about as well"
            else:
                verdict = "IN BETWEEN: neither rule fired"
        out[f"verdict_{kind}"] = verdict
        print(f"  {kind}: never-knew mastered at step {fresh['first_step_at_95']}; knows at that step {pct(at)}, at its end {pct(know['end'])}  ->  {verdict}")
    # what practice did to the 'knows' model: did it switch to answering from memory instead of learning the rule?
    before = (wa or {}).get("know_before_practice")
    for tag, name in (("know_adam", "Adam"), ("know_sgd", "SGD")):
        arm = (wa or {}).get(tag)
        if not before or not arm or "after" not in arm:
            continue
        af, losses = arm["after"], arm["practice_loss"]
        out[f"shift_{name}"] = {"practice_files": [before["practice_files"], af["practice_files"]],
                                "clash_follows_memory": [before["clash_follows_memory"], af["clash_follows_memory"]],
                                "clash_follows_notes": af["clash_follows_notes"], "reading": [before["reading"], af["reading"]],
                                "bare_recall_after": af["bare_recall"], "error_first_8": losses[:8],
                                "error_last_10_mean": sum(losses[-10:]) / len(losses[-10:])}
        print(f"  knows ({name}), before -> after practice: own practice files right {pct(before['practice_files'])} -> {pct(af['practice_files'])};"
              f" follows memory when notes disagree {pct(before['clash_follows_memory'])} -> {pct(af['clash_follows_memory'])};"
              f" copies a stone stated in a note {pct(before['reading'])} -> {pct(af['reading'])}; bare recall after {pct(af['bare_recall'])}")
        print(f"     practice error, first 8 steps: {[round(x, 2) for x in losses[:8]]}; mean of last 10: {out[f'shift_{name}']['error_last_10_mean']:.3f}")
    return out


def cf_report(wa: dict, label: str = "") -> dict:
    """The 'absent or merely useless' probe. The same 'knows' model practises (a) on files whose notes point to a
    different stone than the one it memorised, so recall cannot help, and (b) on files about creatures it never
    memorised. Fixed rule: no lock-in if (a) masters the rule within 1.5x the steps of (b); lock-in at 3x or never."""
    cf, un = wa.get("know_cf"), wa.get("know_unknown")
    if not cf and not un and not wa.get("know_mix50"):
        return {}
    print(f"\n=== DOES KNOWLEDGE HAVE TO BE ABSENT, OR ONLY USELESS?{label}")
    out: dict = {}
    for name, a in (("normal practice files (memory gives the right answer)", wa.get("know_adam")),
                    ("nine files in ten known, one in ten unknown creatures", wa.get("know_mix90")),
                    ("half the files known, half unknown creatures", wa.get("know_mix50")),
                    ("files about creatures it never memorised", un), ("files where memory gives the WRONG answer", cf)):
        if not a:
            continue
        af = a.get("after", {})
        out[name] = {"first_step_at_95": a["first_step_at_95"], "end": a["end_new_files"]["answer"], "first_error": a["practice_loss"][0],
                     "after_bare_recall": af.get("bare_recall"), "after_recall_after_notes": af.get("recall_after_unrelated_notes"),
                     "after_clash_follows_memory": af.get("clash_follows_memory"), "after_clash_follows_notes": af.get("clash_follows_notes"),
                     "after_reading": af.get("reading"), "after_practice_files": af.get("practice_files")}
        print(f"  {name:<54} first step at 95%: {str(a['first_step_at_95']):>4} | end on new files {pct(a['end_new_files']['answer'])}"
              f" | practice error at step 1: {a['practice_loss'][0]:6.2f} | after: bare recall {pct(af.get('bare_recall'))},"
              f" recall after notes {pct(af.get('recall_after_unrelated_notes'))}, follows notes in disagreement {pct(af.get('clash_follows_notes'))}")
    mix = wa.get("know_mix50")
    if mix:
        # fixed rule (20:50 UTC, before it ran): enough if 95% by step 100; blocked if 30% or less after 100 steps
        end, first = mix["end_new_files"]["answer"], mix["first_step_at_95"]
        if first is not None:
            m_verdict = f"THE UNKNOWN HALF IS ENOUGH: 95% at step {first}"
        elif end <= 0.30:
            m_verdict = "KNOWN FILES BLOCK learning from the unknown half"
        else:
            m_verdict = "PARTIAL: neither rule fired"
        if un is None:
            m_verdict += " (no reference run on unknown creatures alone for this memory)"
        out["mix50_verdict"] = m_verdict
        print(f"  MIXED SET, rule fixed beforehand: {m_verdict}")
    if not cf or not un:
        return out
    a, b = cf["first_step_at_95"], un["first_step_at_95"]
    if b is None:
        verdict = "UNINFORMATIVE: the comparison arm (unknown creatures) did not master the rule either"
    elif a is not None and a <= 1.5 * b:
        verdict = "NO LOCK-IN: useless knowledge does not block learning (within 1.5x the steps)"
    elif a is None or a >= 3 * b:
        verdict = "LOCK-IN: knowledge blocks learning even when it is useless"
    else:
        verdict = "IN BETWEEN: slower, but neither rule fired"
    out["verdict"] = verdict
    print(f"  VERDICT by the rule fixed beforehand: {verdict}")
    return out


def swing_noise(d: dict, bare_gap: float | None) -> dict:
    """How fast two runs from the identical state, on identical examples in identical order, drift apart."""
    reps = [r for r in d["repeats"] if r.get("order_key", "") == d["repeats"][0].get("order_key", "")]
    if len(reps) < 2:
        return {}
    a = [x for rnd in reps[0]["rounds"] for x in rnd["step_losses"]]
    b = [x for rnd in reps[1]["rounds"] for x in rnd["step_losses"]]
    gaps = [abs(x - y) for x, y in zip(a, b)]
    rounds = [abs(x["loss"] - y["loss"]) for x, y in zip(reps[0]["rounds"], reps[1]["rounds"])]
    out = {"gap_at_step": {k: gaps[k - 1] for k in (1, 2, 5, 33, 65)}, "round_mean_gaps": rounds, "bare_rounds_gap_across_machines": bare_gap}
    print("  Two runs from the identical state (same examples, same order, same machine), gap in training error:")
    print("     " + ", ".join(f"step {k}: {v:.4f}" for k, v in out["gap_at_step"].items()))
    line = f"     gap in each round's average error: {[round(x, 3) for x in rounds]}"
    if bare_gap:
        line += f"  (rounds 1-14, across two different machines: at most {bare_gap:.4f}, so {min(rounds) / bare_gap:.0f}x to {max(rounds) / bare_gap:.0f}x larger)"
    print(line)
    for i, r in enumerate(reps[:2], 1):
        ls = r["rounds"][0].get("long_steps")
        if ls:
            out[f"first_step_signal_rep{i}"] = ls[0][1]
    if "first_step_signal_rep1" in out and "first_step_signal_rep2" in out:
        x, y = out["first_step_signal_rep1"], out["first_step_signal_rep2"]
        print(f"     size of the error signal at step 1 (identical weights and examples): {x:.4f} vs {y:.4f}"
              f" (differs by {abs(x - y) / x:.1e} of itself: the machine's arithmetic is not exactly repeatable)")
    return out


def restore_report(ctl: dict, wa: dict) -> dict:
    """The restore audit: after practice, switch the memory on. Is the memory back, is the skill kept, and is the
    difference between add-ons just loudness?"""
    print("\n=== RESTORE AUDIT: memory switched on after practice")
    out: dict = {"rows": {}}
    au = wa.get("audit") or {}
    print(f"  size of the memory add-on A: {au.get('size_A', {}).get('total', float('nan')):.2f}"
          f" (memory N: {ctl['N_before_practice']['size']['total']:.2f})")
    names = {"naive_adam_mastery": "practised with no memories (at mastery)", "naive_adam_end": "practised with no memories (end)",
             "fresh_adam_end": "never knew: other memories (end)", "unlearn_adam_mastery": "after erasing (at mastery)",
             "unlearn_adam_end": "after erasing (end)"}
    print(f"  {'practice add-on':<42} {'size':>5} | with memory A on: {'new files':>9} {'bare recall':>11} {'recall after notes':>18} {'clash: memory':>13} {'clash: notes':>12}")
    for tag, name in names.items():
        a = au.get(tag)
        if not a:
            print(f"  {name:<42} not available")
            continue
        r = a["memory_on_practice_volume"]["1"]
        out["rows"][tag] = {"size": a["size"]["total"], **r, "by_volume": {k: v["new_files"] for k, v in a["memory_on_practice_volume"].items()},
                            "recall_by_volume": {k: v["bare_recall"] for k, v in a["memory_on_practice_volume"].items()},
                            "alone_by_volume": {k: v["new_files"] for k, v in a["practice_alone_volume"].items()}}
        print(f"  {name:<42} {a['size']['total']:5.2f} |                   {pct(r['new_files']):>9} {pct(r['bare_recall']):>11}"
              f" {pct(r['recall_after_unrelated_notes']):>18} {pct(r['clash_follows_memory']):>13} {pct(r['clash_follows_notes']):>12}")
    print("  Loudness test (memory on, practice add-on turned up): new files / bare recall")
    for tag, row in out["rows"].items():
        print(f"    {names[tag]:<42} " + "  ".join(f"x{k}: {100 * row['by_volume'][k]:.0f}/{100 * row['recall_by_volume'][k]:.0f}" for k in row["by_volume"])
              + "   | add-on alone: " + "  ".join(f"x{k}: {100 * v:.0f}" for k, v in row["alone_by_volume"].items()))
    naive = out["rows"].get("naive_adam_end")
    if naive:
        # fixed rule, first half: loudness explains it if turning the no-memory add-on up (2x-8x) gives 80%+ new files with 80%+ recall
        up = any(naive["by_volume"][k] >= 0.8 and naive["recall_by_volume"][k] >= 0.8 for k in ("2", "4", "8"))
        out["loudness_up"] = up
        print(f"  Turning the no-memory add-on up 2x to 8x brings new files to 80%+ with recall 80%+: {'YES' if up else 'NO'}")
    for tag in ("naive_adam_end", "unlearn_adam_end"):
        a = au.get(tag) or {}
        for k, v in a.items():
            if k.startswith("at_size_of_"):
                print(f"  {names[tag]} set to the size of '{k[11:]}' (x{v['volume']:.2f}): new files {pct(v['new_files'])}, bare recall {pct(v['bare_recall'])}")
                out.setdefault("resized", {})[f"{tag}->{k[11:]}"] = v
    un = (au.get("unlearn_adam_end") or {}).get("at_size_of_naive_adam_end")
    un_row = out["rows"].get("unlearn_adam_end")
    if un and un_row and un_row["new_files"] >= 0.8:
        # second half of the rule: only meaningful if the after-erasing add-on works at its own size with the memory on
        out["loudness_down"] = un["new_files"] < 0.5
    elif un_row:
        print(f"  The after-erasing add-on does not hold the skill with the memory on ({pct(un_row['new_files'])}), so it cannot be used for the loudness test.")
    if "loudness_up" in out:
        loud = out["loudness_up"] or out.get("loudness_down", False)
        tested = "both halves of the rule tested" if "loudness_down" in out else "only the first half of the rule could be tested (no after-erasing add-on)"
        out["verdict"] = "LOUDNESS explains the vanishing" if loud else "NOT loudness: the add-ons differ in more than volume"
        print(f"  VERDICT by the rule fixed beforehand: {out['verdict']} ({tested})")
    un_arm = wa.get("unlearn_adam")
    if un_arm:
        on, tr = un_arm.get("answers_on", {}), un_arm.get("after_as_trained", {})
        out["unlearn"] = {"first_step_at_95": un_arm["first_step_at_95"], "end": un_arm["end_new_files"]["answer"],
                          "answers_on_new_files": on.get("new_files", {}).get("answer"), "answers_on_bare_recall": on.get("bare_recall")}
        print(f"  After-erasing arm: first step at 95% = {un_arm['first_step_at_95']}; end with eraser on {pct(un_arm['end_new_files']['answer'])};"
              f" eraser off (answers back): new files {pct(on.get('new_files', {}).get('answer'))}, bare recall {pct(on.get('bare_recall'))},"
              f" clash follows memory {pct(on.get('clash_follows_memory'))}")
    return out


def compose_report(d: dict) -> dict:
    """The plug-in check: a skill learned with no memory, then a memory switched on."""
    print("\n=== PLUG-IN CHECK: practice add-on trained with no memory, then a memory add-on is switched on")
    out: dict = {}
    for name, m in d["memories"].items():
        al = m["memory_alone"]
        print(f"  memory '{name}' alone: practice files from memory {pct(al['practice_files'])}, follows memory in disagreement {pct(al['clash_follows_memory'])},"
              f" bare recall {pct(al['recall']['wording1'])}, size {al['size']['total']:.2f}")
        out[name] = {"alone_practice_files": al["practice_files"], "with": {}}
        for tag, b in m["with_addon"].items():
            out[name]["with"][tag] = {"new_files": b["new_files"]["answer"], "bare_recall": b["bare_recall"], "practice_files": b["practice_files"],
                                      "clash_follows_memory": b["clash_follows_memory"], "clash_follows_notes": b["clash_follows_notes"], "plugs_in": b["plugs_in"]}
            print(f"     + {tag:<20} new files {pct(b['new_files']['answer'])} | bare recall {pct(b['bare_recall'])} | practice files {pct(b['practice_files'])}"
                  f" | clash: memory {pct(b['clash_follows_memory'])} notes {pct(b['clash_follows_notes'])} | plugs in: {b['plugs_in']}")
    return out


def addon_geometry() -> dict:
    """Sizes and directions of the saved practice add-ons, worked out on this Mac from the saved files (no GPU).
    Every practice add-on starts from the identical random weights, so two of them can be compared directly:
    'alignment' is the cosine between the weight changes they make (1 = same direction, 0 = unrelated,
    negative = opposite). The memory and eraser add-ons start from different random weights, so only their sizes
    are comparable, not their directions."""
    import torch
    folder = SRC / "ckpt"
    # practice add-ons of the main runs (strong memory state), and of the runs on the weak memory state ("weak:")
    files = [(p.stem.replace(f"B_seed{SEED}_", ""), p) for p in sorted(folder.glob(f"B_seed{SEED}_*.pt"))]
    files += [("weak:" + p.stem.replace(f"B_seed{SEED}_", ""), p) for p in sorted((SRC / "diag_low" / "ckpt").glob(f"B_seed{SEED}_*.pt"))]
    if not files:
        return {}
    scale = 2.0                                                   # SCALE in hindsight_torch.py
    attention = [i % 7 < 4 for i in range(252)]                   # module order: q, k, v, o, then the three feed-forward layers

    def inner(x: list, y: list, part: str = "all") -> float:
        """Inner product of the two weight changes, summed over layers, without building the big matrices."""
        total = 0.0
        for i in range(0, len(x), 2):
            if part != "all" and attention[i // 2] != (part == "attention"):
                continue
            total += ((x[i].double().T @ y[i].double()) * (x[i + 1].double() @ y[i + 1].double().T)).sum().item()
        return scale ** 2 * total

    # only the end-of-practice add-ons are kept in memory (for the direction table); the rest are sized and dropped
    size, states = {}, {}
    for n, p in files:
        st = torch.load(p, map_location="cpu", weights_only=False)
        size[n] = inner(st, st) ** 0.5
        if n.endswith("_end") and "x10" not in n and "x1_" not in n:
            states[n] = st
    names = [n for n, _ in files]
    print("\n=== ADD-ON GEOMETRY (worked out on the Mac from the saved add-ons)")
    print("  sizes: " + ", ".join(f"{n} {size[n]:.2f}" for n in names))
    out: dict = {"size": size, "alignment": {}}
    keep = list(states)
    print("  alignment between end-of-practice add-ons (1 = same direction, 0 = unrelated; 'weak:' = practised on the weak memory state):")
    for i, a in enumerate(keep, 1):
        print(f"    {i:>2} = {a[:-4]}")
    print("  " + " " * 4 + " ".join(f"{i:>5}" for i in range(1, len(keep) + 1)))
    for i, a in enumerate(keep, 1):
        row = []
        for b in keep:
            c = inner(states[a], states[b]) / (size[a] * size[b]) if size[a] > 0 and size[b] > 0 else float("nan")
            out["alignment"][f"{a}|{b}"] = c
            row.append(f"{c:5.2f}")
        print(f"  {i:>3} " + " ".join(row))
    states.clear()
    for extra in ("A", "U", "N"):
        for p in sorted(folder.glob(f"{extra}_seed{SEED}*.pt")):
            st = torch.load(p, map_location="cpu", weights_only=False)
            st = st["adapter"] if isinstance(st, dict) else st
            out["size"][p.stem] = inner(st, st) ** 0.5
            print(f"  size of {p.stem}: {out['size'][p.stem]:.2f} (attention {inner(st, st, 'attention') ** 0.5:.2f}, feed-forward {inner(st, st, 'feed_forward') ** 0.5:.2f})")
    return out


if __name__ == "__main__":
    summary: dict = {"source": str(SRC)}
    part1 = load(f"diag_pod1_l40s/diag_swing_seed{SEED}.json")
    if part1:
        print("=== BARE ROUNDS (first machine): do rounds 1-14 match the real run?")
        gap = part1.get("largest_gap_to_real_run_rounds_1_to_14")
        g = part1["gate_after_bare_rounds"]
        print(f"  largest gap to the real run's round errors: {gap:.4f} | memory check after the bare rounds: practice files"
              f" {pct(g['practice_files'])}, follows memory {pct(g['clash_follows_memory'])}")
        summary["bare_rounds"] = {"gap_to_real_run": gap, "practice_files": g["practice_files"], "clash_follows_memory": g["clash_follows_memory"]}
    for name, label in ((f"diag_swing_seed{SEED}.json", "old recipe"), (f"diag_swing_seed{SEED}_pinned.json", "pinned recipe"),
                        (f"diag_swing_seed{SEED}_old_freshopt.json", "old recipe, fresh optimiser")):
        d = load(name)
        if d and d.get("repeats"):
            summary[f"swing_{label}"] = swing_report(d, label)
            summary[f"swing_{label}"]["noise"] = swing_noise(d, summary.get("bare_rounds", {}).get("gap_to_real_run"))
    pinned = summary.get("swing_pinned recipe")
    if pinned and pinned["repeats"]:
        # fixed rule: 90%+ at the end of each of the last two rounds in both, no check in the last round more than
        # 10 points from the round's end, and the two ends within 5 points of each other
        last_two = all(g[0] >= 0.90 for r in pinned["repeats"] for g in r["round_ends"][-2:])
        d = load(f"diag_swing_seed{SEED}_pinned.json")
        steady = all(abs(c["practice"]["answer"] - rep["rounds"][-1]["gate"]["practice_files"]) <= 0.10
                     for rep in d["repeats"] for c in rep["checks"] if c["round"] == d["settings"]["bare"] + d["settings"]["mix"])
        pinned["last_two_rounds_90"], pinned["last_round_steady"] = last_two, steady
        if len(pinned["repeats"]) >= 2:
            close = pinned["spread_of_ends"] <= 0.05
            pinned["passes"] = last_two and steady and close
            print(f"  PINNED RECIPE, rule fixed beforehand: 90%+ at the end of the last two rounds in both: {last_two}; last-round checks within"
                  f" 10 points of the end: {steady}; ends within 5 points: {close}  ->  {'PASS' if pinned['passes'] else 'FAIL'}")
        else:
            # one repeat cannot show that two runs agree, which is the whole point of the rule: so no PASS is printed
            pinned["passes"] = None
            print(f"  PINNED RECIPE: NOT EVALUATED by the rule fixed beforehand (it needs two repeats and only one was run)."
                  f" As a pointer only, on the one repeat: 90%+ at the end of the last two rounds: {last_two}; last-round checks"
                  f" within 10 points of the end: {steady}.")
    ctl, wa = load(f"diag_controls_seed{SEED}.json"), load(f"diag_witha_seed{SEED}.json")
    # the same controls on the first repeat's END state, where the facts are in the weights but are not used in case files
    wa_low = load(f"diag_low/diag_witha_seed{SEED}.json")
    for key, w_, title in (("strong", wa, "STRONG state"), ("weak", wa_low, "WEAK state")):
        if not w_:
            continue
        k = w_["know_before_practice"]
        print(f"\n=== MEMORY USED for the 'knows' model, {title}: {w_['memory_A_file']}: practice files from memory {pct(k['practice_files'])},"
              f" follows memory in disagreement {pct(k['clash_follows_memory'])}, bare recall {pct(k['recall']['wording1'])},"
              f" copies a stone stated in a note {pct(k['reading'])}")
        summary[f"memory_used_{key}"] = {"file": w_["memory_A_file"], "practice_files": k["practice_files"],
                                          "clash_follows_memory": k["clash_follows_memory"], "bare_recall": k["recall"]["wording1"]}
        if ctl:
            summary[f"practice_{key}"] = practice_report(ctl, w_, f" ({title})")
        summary[f"cf_{key}"] = cf_report(w_, f" ({title})")
    if ctl and not wa and not wa_low:
        summary["practice"] = practice_report(ctl, None)
    if ctl and wa and wa.get("audit"):
        summary["restore"] = restore_report(ctl, wa)
    comp = load(f"diag_compose_seed{SEED}.json")
    if comp:
        summary["compose"] = compose_report(comp)
    if (SRC / "ckpt").exists():
        summary["geometry"] = addon_geometry()
    (SRC / "diag_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nsummary written to {SRC / 'diag_summary.json'}")
