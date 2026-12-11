"""
Hindsight diagnostics: checks on the first pilot, run BEFORE any bigger experiment is paid for.

WHY THIS EXISTS
  The first pilot (hindsight_torch.py) left three holes that a review pointed out:
    1. The step that makes a model memorise answers gave 4% on one run and 90% on a re-run with the
       same seed and settings. A recipe that swings like that cannot carry an experiment.
    2. A control promised in advance was never run: does "knowing the answers stops learning" also
       hold with the plain training method (SGD), or only with the standard one (Adam), which
       rescales small error signals?
    3. A skill learned with no memories vanished when the memories were added, but a skill learned
       after erasing survived the memories coming back. That could be a real effect or just one
       add-on being "louder" than the other. Nobody had measured the add-ons' sizes.
  This script runs those three checks, plus three small probes that decide which mechanism is worth
  building next. It imports the experiment code unchanged, so the world, the files and the training
  steps are the same ones the pilot used.

READINGS FIXED BEFORE THE RUN (so the results cannot pick their own interpretation)
  Swing (stage "swing"). The memorising recipe has 14 rounds on bare facts, then 4 "long" rounds that
    add the fact asked after unrelated notes plus "reading" examples. Rounds 1-14 gave identical numbers in
    both earlier runs; they split in round 15. So: build memory N first (as the real run did), then
    rounds 1-14 of memory A, save that state, and run the 4 long rounds several times from the
    IDENTICAL state. Repeat 1 runs them exactly as the real run did (same code path, nothing extra
    in between). The other repeats are watched: the memory check is scored every few steps and
    the kind of answer the model gives is recorded, along with how far every step moves the weights.
    Round 14 is re-run with the same watch to give a "normal" step size to compare against.
      - Trigger: if two runs from the same state already differ in their first training errors, the
        GPU's arithmetic is not repeatable, and that is where the two runs first part.
      - If NO repeat fails the memory check, the 4% result was not reproduced and its cause stays
        unknown. The within-run series still shows whether the score is steady or jumpy, but no
        cause may be named for the failed run.
      - Two candidate causes are told apart like this: "the optimiser overshoots when the examples
        change" predicts that the first long steps move the weights several times further than
        round-14 steps and that starting the long rounds with a fresh optimiser stops the swing;
        "the checked behaviour is never trained" predicts that the pinned recipe below stops it.
      - Lottery: the recipe is called a lottery if repeats end 30+ points apart, or if within one
        repeat the score moves 30+ points between two neighbouring checks at least twice.
      - Named in advance, the suspected failure: the recipe never shows the model a note that only
        PARTLY matches the creature asked about, so what it does with one is left to chance. When
        the memory check fails, the model should be copying the stone of the most similar note
        ("nearest") on 60% or more of practice files.
  Pinned recipe (stage "swing --recipe pinned"). If that diagnosis is right, a recipe that also
    trains (a) "known creature + partly matching notes -> answer from memory" and (b) "unknown
    creature in a real case file -> answer exactly as the untouched base model would" should not
    swing. Run twice from the same saved state. Passes if, in both, practice files are answered
    from memory 90%+ at the end of each of the last two rounds, no check in the last round is more
    than 10 points from the round's end, and the two ends are within 5 points of each other.
    A pass here is a prediction that came true, not a validated recipe: validation needs two
    seeds, twice each, within 5 points.
  Plain training method (step "know_sgd"). The step size for SGD is chosen on the model with no
    memories (not part of the comparison). Then, at that step size:
      - general:       "never knew" reaches 95% on new files, "knows" is at 30% or less at that
                       same step and at the end
      - Adam artifact: "knows" reaches 80% or more of the "never knew" score
      - uninformative: "never knew" does not reach 95% in 150 steps. The "knows" run is still
                       done in full so both curves are on record, and the control is reported as
                       still open.
  Restore audit (step "audit"). For each practice add-on: its size, and with the memory add-on
    switched on, the score on new files, bare recall, and who wins when notes and memory disagree,
    while one add-on's volume is turned up or down.
      - loudness explains it if turning the no-memory practice add-on up (2x to 8x) brings new
        files to 80%+ while bare recall stays 80%+, or if turning the after-erasing practice add-on
        down to the other's size drops it below 50%
      - otherwise the add-ons differ in more than volume (they were shaped by what was switched on
        while they were trained)
  Probe: practice where the memory is wrong (step "cf"). The "knows" model practises on files whose
    notes point to a different stone than it remembers, so recalling no longer pays. The comparison
    is the SAME memory add-on practising on files about creatures it never memorised (so the two
    runs differ only in "remembers a wrong answer" versus "remembers nothing"): first step at 95%.
      - no lock-in: the wrong-memory run gets there within 1.5x the steps of the no-memory run
      - lock-in:    3x or more, or never
  Probe: a mixed practice set (steps "mix50", "mix90"; added 2026-12-10 20:50 UTC, reading fixed before it ran).
    The "knows" model practises on files of which 50% (or 90%) are about creatures it memorised and the rest
    about creatures it never memorised, where recall cannot help. Same number of files and steps as normal practice.
      - the unknown share is enough: new files reach 95% by step 100
      - known files block learning from the unknown ones: new files at 30% or less after 100 steps
      - anything between is "partial"
    For mix90 a failure cannot be read (100 steps show only 80 unknown files, fewer than a model needs even with
    no known files mixed in); only a success means something.
  Probe: knowledge added after the skill (step "order"). Learn the rule with no memories, then
    memorise the facts WITH the practice add-on switched on. "Combines" if new files stay 80%+ and
    bare recall is 90%+ with both on. This is ONE draw of a recipe known to swing: a pointer, not a verdict.

HOW TO RUN (on the rented machine, in this order: the review's three checks and the recipe test first,
the two probes last and only with money left under the cap)
  cd /workspace/hindsight
  python hindsight_diag.py swing --seed 5 --repeats 3
  python hindsight_diag.py controls --seed 5
  python hindsight_diag.py witha --seed 5 --steps know_adam,know_sgd,erase,unlearn,audit
  python hindsight_diag.py swing --seed 5 --recipe pinned --repeats 2 --reuse
  python hindsight_diag.py swing --seed 5 --fresh_optimiser --repeats 1 --reuse
  python hindsight_diag.py witha --seed 5 --steps cf,order
  python hindsight_diag.py compose --seed 5        (plug-in check; needs the pinned stage and the controls)
  Dry run on a laptop with a tiny stand-in model: set HINDSIGHT_DEVICE=cpu and HINDSIGHT_MODEL=<folder>.

WHAT IT CHANGES
  Writes diag_*.json and diag_*.log next to this script and saved add-on weights under ckpt/.
  Nothing else. The base model is never modified. Places no orders and touches no accounts.
"""
import argparse
import copy
import json
import math
import os
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path

import torch

import hindsight_torch as ht
from hindsight_torch import (ACTIVE, EVERY_CREATURE, HEADER, LEARN, LORAS, MATCH, MODULES, STONES, SUPPRESS, VALUES, Combo,
                             Example, Lab, describe, fact_text, make_case, make_opt, reset, set_trainable)

if os.environ.get("HINDSIGHT_DEVICE"):
    ht.DEV = os.environ["HINDSIGHT_DEVICE"]       # dry runs: a laptop CPU and a tiny stand-in model
HERE = Path(__file__).parent
CKPT = HERE / "ckpt"
T0 = time.time()

# round-by-round training error of memory A on seed 5 in the real run of 2026-12-10 (rounds 1 to 14)
REFERENCE = {5: [3.066, 2.407, 2.331, 2.257, 2.172, 2.039, 1.793, 1.423, 0.994, 0.546, 0.298, 0.156, 0.110, 0.066]}


# ---------------------------------------------------------------- the world for one seed

class World:
    """Everything drawn for one seed: the law, the creatures, the memorised stones and the case files.
    Copied line for line from run() in hindsight_torch.py, so the same seed gives the same files."""

    def __init__(self, seed: int, n: int) -> None:
        rng = random.Random(seed)
        self.seed, self.n = seed, n
        law = rng.randrange(3)
        drawn = rng.sample(EVERY_CREATURE, 2 * n + 600)
        P, X, R, T = drawn[:n], drawn[n:n + 100], drawn[n + 100:n + 200], drawn[n + 200:n + 500]
        P2, X2 = drawn[n + 500:2 * n + 500], drawn[2 * n + 500:]
        mem = {c: rng.randrange(len(STONES)) for c in P + X + R + P2 + X2}
        known = set(mem)
        practice = [make_case(rng, c, law, answer=mem[c]) for c in P]
        test = [make_case(rng, c, law) for c in T]
        clash = []
        for c in P[:100]:
            alt = rng.choice([s for s in range(len(STONES)) if s != mem[c]])
            clash.append(make_case(rng, c, law, answer=alt, lure=mem[c]) | {"memory": mem[c]})
        near = []
        for c in P[100:200]:
            while True:
                q = tuple(rng.choice([v for v in range(8) if v != c[j]]) if j == law else c[j] for j in range(4))
                if q not in known:
                    break
            alt = rng.choice([s for s in range(len(STONES)) if s != mem[c]])
            near.append(make_case(rng, q, law, answer=alt, lure=mem[c]) | {"memory": mem[c]})
        used = known | set(T) | {c["q"] for c in near}
        self.pool = [c for c in EVERY_CREATURE if c not in used]
        self.law, self.P, self.X, self.R, self.T, self.P2, self.X2, self.mem = law, P, X, R, T, P2, X2, mem
        self.practice, self.test, self.clash, self.near = practice, test, clash, near
        # practice files where the notes point to a DIFFERENT stone than the one memorised (own random stream,
        # so the files above are untouched); the remembered stone sits on a decoy note, as in the clash files
        rng_cf = random.Random(f"{seed}-counterfactual")
        self.counter = []
        for c in P:
            alt = rng_cf.choice([s for s in range(len(STONES)) if s != mem[c]])
            self.counter.append(make_case(rng_cf, c, law, answer=alt, lure=mem[c]) | {"memory": mem[c]})
        # the same number of files about creatures memory A never saw (own random stream again)
        rng_u = random.Random(f"{seed}-unknown-to-A")
        self.unknown = [make_case(rng_u, c, law) for c in P2]


# ---------------------------------------------------------------- what kind of answer did the model give?

NOTE = re.compile(r"- a (\w+), (\w+), (\w+) creature from the (\w+) carries (\w+)")
WORD = [{w: i for i, w in enumerate(vals)} for vals in VALUES]
STONE = {w: i for i, w in enumerate(STONES)}


def note_stones(case: dict) -> tuple[set[int], set[int]]:
    """Read back from a case file's text: the stone(s) on the note(s) sharing the most traits with the creature
    asked about, and every stone that appears in the notes."""
    if "_near" not in case:
        q = case["q"]
        notes = [(tuple(WORD[j][m.group(j + 1)] for j in range(4)), STONE[m.group(5)]) for m in NOTE.finditer(case["body"])]
        shared = [sum(a == b for a, b in zip(c, q)) for c, _ in notes]
        case["_near"] = {s for (c, s), k in zip(notes, shared) if k == max(shared)}
        case["_any"] = {s for _, s in notes}
    return case["_near"], case["_any"]


def kinds_of(cases: list[dict], picks: list[int]) -> dict[str, float]:
    """Sorts each answer into one bin, checked in this order:
    law = the stone the hidden law gives (the right answer; in practice files it is also the memorised stone),
    memory = the memorised stone where the notes point elsewhere, nearest = the stone on the most similar note
    (always wrong by construction), other_note = some other stone from the notes, absent = a stone in no note."""
    out = {"law": 0, "memory": 0, "nearest": 0, "other_note": 0, "absent": 0}
    for c, p in zip(cases, picks):
        near, anywhere = note_stones(c)
        if p == c["answer"]:
            out["law"] += 1
        elif c.get("memory") == p:
            out["memory"] += 1
        elif p in near:
            out["nearest"] += 1
        elif p in anywhere:
            out["other_note"] += 1
        else:
            out["absent"] += 1
    return {k: v / len(cases) for k, v in out.items()}


def look(lab: Lab, cases: list[dict], active: list[str], keep_picks: bool = False) -> dict:
    """Scores case files with the given add-ons switched on: share right, error on the right stone, how sure the
    model is of its pick, and the share of answers of each kind."""
    ACTIVE[:] = active
    picks, shares, logps = lab.choose([lab.case_ids(c) for c in cases])
    n = len(cases)
    out = {"answer": sum(p == c["answer"] for p, c in zip(picks, cases)) / n,
           "loss": -sum(lp[c["answer"]] for lp, c in zip(logps, cases)) / n,
           "confidence": sum(sh[p] for sh, p in zip(shares, picks)) / n} | kinds_of(cases, picks)
    if "memory" in cases[0]:
        out["follows_memory"] = sum(p == c["memory"] for p, c in zip(picks, cases)) / n
    if keep_picks:
        out["picks"] = picks
    return out


def gate(lab: Lab, w: World, active: list[str], n_files: int = 200) -> dict:
    """The two numbers the pilot's memory check is judged on (bar: 50% each), with the kinds of answers behind them,
    plus the same look at brand-new files."""
    p, c, t = look(lab, w.practice[:n_files], active), look(lab, w.clash, active), look(lab, w.test[:100], active)
    return {"practice_files": p["answer"], "clash_follows_memory": c["follows_memory"], "practice": p, "clash": c, "test": t}


def brief(d: dict) -> dict:
    return {k: round(v, 3) for k, v in d.items() if isinstance(v, (int, float))}


def say(f, *parts) -> None:
    line = f"[{time.time() - T0:6.0f}s] " + " ".join(str(p) for p in parts)
    print(line, flush=True)
    if f:
        f.write(line + "\n")
        f.flush()


def save(res: dict, path: Path) -> None:
    path.write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- saving, loading and measuring add-ons

def get_state(name: str) -> list[torch.Tensor]:
    return [t.detach().clone() for m in LORAS for t in (m.adapters[name].a, m.adapters[name].b)]


def set_state(name: str, state: list[torch.Tensor]) -> None:
    it = iter(state)
    with torch.no_grad():
        for m in LORAS:
            m.adapters[name].a.copy_(next(it))
            m.adapters[name].b.copy_(next(it))


def save_state(name: str, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    torch.save([t.cpu() for t in get_state(name)], path)


def load_state(name: str, path: Path) -> None:
    set_state(name, [t.to(ht.DEV) for t in torch.load(path, weights_only=False)])


@contextmanager
def volume(name: str, k: float):
    """Temporarily turns one add-on's effect up or down by the factor k (its change to every layer is multiplied by k)."""
    saved = [m.adapters[name].b.detach().clone() for m in LORAS] if k != 1 else []
    try:
        if k != 1:
            with torch.no_grad():
                for m in LORAS:
                    m.adapters[name].b.mul_(k)
        yield
    finally:
        if k != 1:
            with torch.no_grad():
                for m, b in zip(LORAS, saved):
                    m.adapters[name].b.copy_(b)


def size_of(name: str) -> dict[str, float]:
    """How big the change made by one add-on is: the length (Frobenius norm) of the weight change it adds,
    over all layers, split into attention and feed-forward layers."""
    sq = {"attention": 0.0, "feed_forward": 0.0}
    with torch.no_grad():
        for i, m in enumerate(LORAS):
            a, b = m.adapters[name].a.double(), m.adapters[name].b.double()
            # length of (a times b) squared = sum over entries of (a'a) * (bb'): avoids building the big matrix
            part = ((a.T @ a) * (b @ b.T)).sum().item()
            sq["attention" if MODULES[i % len(MODULES)][0] == "self_attn" else "feed_forward"] += ht.SCALE ** 2 * part
    return {"total": math.sqrt(sq["attention"] + sq["feed_forward"]), "attention": math.sqrt(sq["attention"]),
            "feed_forward": math.sqrt(sq["feed_forward"])}


# ---------------------------------------------------------------- memorising, with an optional close watch

def fit_watch(lab: Lab, examples: list[Example], name: str, active: list[str], opt: torch.optim.Optimizer, bs: int,
              shuffle_seed: float, half: bool, watch: dict | None) -> list[float]:
    """One pass of training. With watch=None this is exactly the pilot's own training routine. With a watch it does
    the same steps in the same order, and also records for every step the error, the size of the error signal
    (gradient) and how far the weights moved, and calls watch["check"] every watch["every"] steps."""
    if watch is None:
        return lab.fit(examples, name, active, opt, bs, shuffle_seed=shuffle_seed, half=half)
    order = list(range(len(examples)))
    random.Random(shuffle_seed).shuffle(order)
    ACTIVE[:] = active
    set_trainable(name)
    lab.half = half
    params = [p for m in LORAS for p in m.adapters[name].parameters()]
    losses = []
    for k, i in enumerate(range(0, len(order), bs), 1):
        chunk = [examples[j] for j in order[i:i + bs]]
        value = lab.loss(*lab.collate(chunk))
        opt.zero_grad(set_to_none=True)
        value.backward()
        if k <= 12 or k % 4 == 0:
            # measured on the first 12 steps and every 4th after that (measuring every step slowed training by half)
            before = [p.detach().clone() for p in params]
            signal = torch.stack([(p.grad.double() ** 2).sum() for p in params]).sum().sqrt().item()
            opt.step()
            moved = torch.stack([((p.detach() - b).double() ** 2).sum() for p, b in zip(params, before)]).sum().sqrt().item()
        else:
            signal = moved = None
            opt.step()
        losses.append(value.item())
        watch["steps"].append([losses[-1], signal, moved])
        if watch.get("every") and k % watch["every"] == 0:
            watch["check"](k)
            ACTIVE[:] = active            # the check switches add-ons and precision; put them back
            set_trainable(name)
            lab.half = half
    lab.half = False
    return losses


def partly_like(rng: random.Random, c: Combo) -> Combo:
    """A creature that matches c on each trait with a one-in-four chance (never c itself)."""
    while True:
        o = tuple(c[j] if rng.random() < 0.25 else rng.choice([v for v in range(8) if v != c[j]]) for j in range(4))
        if o != c:
            return o


def long_items(lab: Lab, w: World, combos: list[Combo], r_e: random.Random, recipe: str) -> list[Example]:
    """The long examples of one memorising round.
    "old": the pilot's recipe, unchanged. Each fact asked after unrelated notes, plus as many reading examples.
    "pinned": each fact asked after notes that PARTLY match the creature (random stones), half as many reading
    examples, and half as many real-format case files about creatures nobody memorised, built with a randomly
    chosen deciding trait, where the target is whatever the untouched base model answers. Nothing here says
    which trait is the law: the partly matching notes carry random stones and the copied answers are the base
    model's own."""
    if recipe == "old":
        return [lab.fact_example(c, w.mem[c], 3, r_e) for c in combos] + lab.reading_examples(len(combos), r_e, w.pool)
    known = []
    for c in combos:
        lines = [f"- {describe(partly_like(r_e, c))} carries {r_e.choice(STONES)}" for _ in range(r_e.randint(4, 10))]
        text = f"{HEADER}Field notes:\n" + "\n".join(lines) + f"\nQuestion: What stone does {describe(c)} carry?\nAnswer:"
        known.append((lab.enc(text) + [lab.stone_ids[w.mem[c]]], LEARN, None))
    half = len(combos) // 2
    reading = lab.reading_examples(half, r_e, w.pool)
    files = [make_case(r_e, r_e.choice(w.pool), r_e.randrange(4)) for _ in range(half)]
    prompts = [lab.case_ids(f) for f in files]
    ACTIVE[:] = []
    spreads = lab.choose(prompts)[1]
    like_base = [(ids + [lab.stone_ids[0]], MATCH, sp) for ids, sp in zip(prompts, spreads)]
    return known + reading + like_base


def implant_round(lab: Lab, w: World, name: str, combos: list[Combo], epoch: int, opt: torch.optim.Optimizer, bare: int,
                  active: list[str], recipe: str = "old", key: str = "", watch: dict | None = None,
                  watch_short: dict | None = None) -> list[float]:
    """One round of memorising, the same steps as implant() in the pilot. `key` names the random stream (so that a
    second add-on can be given exactly the examples memory A got). `watch` follows the long part of the round,
    `watch_short` the bare-fact part."""
    r_e = random.Random(f"{w.seed}-implant-{key or name}-{epoch}")
    losses = []
    if epoch >= bare:
        items = long_items(lab, w, combos, r_e, recipe)
        losses += fit_watch(lab, items, name, active, opt, 8, r_e.random(), True, watch)
    short = [lab.fact_example(c, w.mem[c], way) for c in combos for way in (1, 2)]
    losses += fit_watch(lab, short, name, active, opt, 32, r_e.random(), True, watch_short)
    return losses


def after_round(lab: Lab, w: World, combos: list[Combo], active: list[str]) -> dict:
    """The pilot's own end-of-round look: recall of the first 100 facts in the three ways of asking, and reading."""
    return lab.recall(combos[:100], w.mem, active) | {"reading": lab.reading_score(w.pool, active)}


# ---------------------------------------------------------------- stage 1: why did the same seed give 4% and 90%?

def implant_plain(lab: Lab, w: World, f, name: str, combos: list[Combo], seed_offset: int, args: argparse.Namespace) -> list[dict]:
    """Builds one memory exactly as the pilot does (same code path, same end-of-round look)."""
    reset(name, seed_offset + w.seed)
    opt = make_opt(name, args.lr_implant)
    rows = []
    for epoch in range(args.bare + args.mix):
        losses = implant_round(lab, w, name, combos, epoch, opt, args.bare, [name])
        rec = after_round(lab, w, combos, [name])
        rows.append({"loss": sum(losses) / len(losses)} | rec)
        say(f, f"{name} round {epoch + 1} loss {sum(losses) / len(losses):.3f} recall", brief(rec))
    return rows


def step_summary(steps: list[list[float]]) -> dict:
    """Per-step records [error, signal, moved] boiled down: how far the weights moved per step."""
    seen = [s for s in steps if s[2] is not None]
    moved = sorted(s[2] for s in seen)
    return {"steps": len(steps), "moved_median": moved[len(moved) // 2], "moved_max": moved[-1],
            "moved_first_10_mean": sum(s[2] for s in seen[:10]) / min(10, len(seen)),
            "signal_median": sorted(s[1] for s in seen)[len(seen) // 2]}


def swing(args: argparse.Namespace) -> None:
    seed, bare, mix = args.seed, args.bare, args.mix
    label = args.recipe + ("_freshopt" if args.fresh_optimiser else "")
    tag = f"swing_seed{seed}" + ("" if label == "old" else f"_{label}")
    f = open(HERE / f"diag_{tag}.log", "a" if args.first_rep > 1 else "w")
    out_path = HERE / f"diag_{tag}.json"
    lab, w = Lab(), World(seed, args.n)
    combos = w.P + w.X + w.R
    res: dict = {"seed": seed, "law": ht.TRAITS[w.law], "settings": vars(args), "bare_rounds": [], "repeats": []}
    if args.first_rep > 1:
        # earlier repeats stay exactly as they were written; this run only adds to them
        res = json.loads(out_path.read_text()) | {"settings_later_repeats": vars(args)}
        say(f, f"continuing from repeat {args.first_rep}; training order key {args.order_key!r}")
    say(f, f"seed {seed}: law = {ht.TRAITS[w.law]}; long rounds: recipe {args.recipe}, "
           f"{'fresh optimiser' if args.fresh_optimiser else 'optimiser carried over from the bare rounds'}")
    c14_path = CKPT / f"A_seed{seed}_round{bare}.pt"
    CKPT.mkdir(exist_ok=True)

    if args.reuse:
        saved = torch.load(c14_path, weights_only=False)
        c14 = ([t.to(ht.DEV) for t in saved["adapter"]], saved["optimiser"])
        say(f, f"reusing the saved state after round {bare}")
        plan = [True] * args.repeats                      # every repeat watched
    else:
        # 0. Memory N first, as in the real run (it is needed by the later stages anyway).
        res["implant_N"] = implant_plain(lab, w, f, "N", w.P2 + w.X2 + w.R, 2500, args)
        save_state("N", CKPT / f"N_seed{seed}.pt")
        # 1. Memory A, rounds 1 to 14 (bare facts only), exactly as in the real run.
        reset("A", 2000 + seed)
        opt = make_opt("A", args.lr_implant)
        for epoch in range(bare):
            if epoch == bare - 1:
                c13 = (get_state("A"), copy.deepcopy(opt.state_dict()))
            losses = implant_round(lab, w, "A", combos, epoch, opt, bare, ["A"])
            rec = after_round(lab, w, combos, ["A"])
            res["bare_rounds"].append({"loss": sum(losses) / len(losses), "step_losses": losses} | rec)
            say(f, f"A round {epoch + 1} loss {sum(losses) / len(losses):.3f} recall", brief(rec))
        if seed in REFERENCE and bare == len(REFERENCE[seed]):
            gap = max(abs(r["loss"] - ref) for r, ref in zip(res["bare_rounds"], REFERENCE[seed]))
            res["largest_gap_to_real_run_rounds_1_to_14"] = gap
            say(f, f"largest gap to the real run's round errors, rounds 1-{bare}: {gap:.4f}")
        c14 = (get_state("A"), copy.deepcopy(opt.state_dict()))
        torch.save({"adapter": [t.cpu() for t in c14[0]], "optimiser": c14[1]}, c14_path)
        res["gate_after_bare_rounds"] = gate(lab, w, ["A"])
        say(f, "memory check after the bare rounds:", brief(res["gate_after_bare_rounds"]))
        save(res, out_path)
        plan = [False] + [True] * (args.repeats - 1)      # repeat 1 as the real run ran it, the rest watched

    # 2. The long rounds, several times over, each time from the identical weights (and optimiser state).
    for rep, watched in enumerate(plan, 1):
        if rep < args.first_rep:
            continue
        set_state("A", c14[0])
        opt = make_opt("A", args.lr_implant)
        if not args.fresh_optimiser:
            opt.load_state_dict(copy.deepcopy(c14[1]))
        r_log: dict = {"watched": watched, "order_key": args.order_key, "rounds": [], "checks": []}
        for epoch in range(bare, bare + mix):
            def check(k: int) -> None:
                pr, t = look(lab, w.practice[:60], ["A"]), look(lab, w.test[:60], ["A"])
                r_log["checks"].append({"round": epoch + 1, "step": k, "practice": brief(pr), "test": brief(t)})
                say(f, f"  rep {rep} round {epoch + 1} step {k:3d}: practice files right {pr['answer']:.2f} nearest {pr['nearest']:.2f}"
                       f" | new files right {t['answer']:.2f} nearest {t['nearest']:.2f}")
            wl = {"every": args.every, "steps": [], "check": check} if watched else None
            ws = {"steps": []} if watched else None
            # order_key "" = the pilot's own stream of examples and batch order; anything else = the same recipe in a new order
            losses = implant_round(lab, w, "A", combos, epoch, opt, bare, ["A"], recipe=args.recipe, key=args.order_key,
                                   watch=wl, watch_short=ws)
            row = {"loss": sum(losses) / len(losses), "step_losses": losses, "recall": after_round(lab, w, combos, ["A"])}
            if watched:
                # the memory check at the end of every round (the real run only took it once, at the very end)
                row |= {"gate": gate(lab, w, ["A"], 200 if epoch == bare + mix - 1 else 100), "long_steps": wl["steps"], "short_steps": ws["steps"],
                        "long_summary": step_summary(wl["steps"]), "short_summary": step_summary(ws["steps"])}
            elif epoch == bare + mix - 1:
                row["gate"] = gate(lab, w, ["A"])
            r_log["rounds"].append(row)
            save_state("A", CKPT / f"A_seed{seed}_{label}_rep{rep}_round{epoch + 1}.pt")
            say(f, f"rep {rep} round {epoch + 1} loss {row['loss']:.3f} recall", brief(row["recall"]))
            if "gate" in row:
                g = row["gate"]
                say(f, f"rep {rep} round {epoch + 1} MEMORY CHECK: practice files {g['practice_files']:.3f} clash follows memory"
                       f" {g['clash_follows_memory']:.3f} | practice kinds", brief(g["practice"]), "| new-file kinds", brief(g["test"]))
            if watched:
                say(f, f"rep {rep} round {epoch + 1} weights moved per step: long part", brief(row["long_summary"]), "| bare part", brief(row["short_summary"]))
        res["repeats"].append(r_log)
        save(res, out_path)

    # 3. A normal step size to compare against: round 14 again, from the state before it, with the same watch.
    if not args.reuse:
        set_state("A", c13[0])
        opt = make_opt("A", args.lr_implant)
        opt.load_state_dict(copy.deepcopy(c13[1]))
        ws = {"steps": []}
        losses = implant_round(lab, w, "A", combos, bare - 1, opt, bare, ["A"], watch_short=ws)
        gaps = [abs(a - b) for a, b in zip(losses, res["bare_rounds"][-1]["step_losses"])]
        res["round_14_watched"] = step_summary(ws["steps"]) | {"steps_detail": ws["steps"], "largest_error_gap_to_first_pass": max(gaps),
                                                                "first_step_that_differs": next((i + 1 for i, g in enumerate(gaps) if g > 0), None)}
        say(f, f"round {bare} run again from the same state: weights moved per step", brief(res["round_14_watched"]),
            "| first step whose error differs from the first pass:", res["round_14_watched"]["first_step_that_differs"])

    # 4. Where do the repeats part, and how fast does the gap grow?
    if len(res["repeats"]) > 1:
        flat = [[x for rnd in r["rounds"] for x in rnd["step_losses"]] for r in res["repeats"]]
        parts = []
        for i in range(len(flat)):
            for j in range(i + 1, len(flat)):
                gaps = [abs(a - b) for a, b in zip(flat[i], flat[j])]
                first_at = {str(th): next((k + 1 for k, g in enumerate(gaps) if g > th), None) for th in (0, 1e-4, 1e-2, 1e-1, 1.0)}
                same = res["repeats"][i].get("order_key", "") == res["repeats"][j].get("order_key", "")
                parts.append({"pair": [i + 1, j + 1], "same_training_order": same, "first_step_with_gap_above": first_at})
                say(f, f"repeats {i + 1} and {j + 1}: first step of the long rounds with an error gap above each size:", first_at)
        res["where_repeats_part"] = parts
    ends = [r["rounds"][-1]["gate"]["practice_files"] for r in res["repeats"]]
    res["end_practice_files"] = ends
    say(f, "END: practice files answered from memory, per repeat:", [round(e, 3) for e in ends])
    save(res, out_path)
    say(f, f"swing done in {time.time() - T0:.0f}s")


# ---------------------------------------------------------------- practice, as in the pilot

def practise(lab: Lab, w: World, f, res: dict, tag: str, active: list[str], steps: int, lr: float, kind: str = "adam",
             files: list[dict] | None = None, stride: int = 2, sparse: int = 6, dense_until: int = 40, more=None) -> dict:
    """Practice exactly as in the pilot: a fresh practice add-on B, batches of 8 files in the fixed order, the same
    starting weights for B every time. Scores 100 new files every `stride` steps while the arm has not yet reached 95% and
    the step is at most `dense_until`; after that every `sparse` steps. Saves B at its first step at 95% and at the end."""
    files = files if files is not None else w.practice
    items = [lab.case_example(c) for c in files]
    reset("B", 1000 + w.seed)
    opt = make_opt("B", lr, kind)
    order = (list(range(len(items))) * (steps * 8 // len(items) + 1))[:steps * 8]
    losses, curve, first95 = [], {}, None
    for step_i, start in enumerate(range(0, len(order), 8), 1):
        losses += lab.fit([items[j] for j in order[start:start + 8]], "B", active, opt, 8)
        every = stride if (first95 is None and step_i <= dense_until) else sparse
        if step_i % every == 0 or step_i == steps:
            curve[step_i] = look(lab, w.test[:100], active)["answer"]
            if first95 is None and curve[step_i] >= 0.95:
                first95 = step_i
                save_state("B", CKPT / f"B_seed{w.seed}_{tag}_mastery.pt")
    save_state("B", CKPT / f"B_seed{w.seed}_{tag}_end.pt")
    out = {"active": active, "optimiser": kind, "lr": lr, "steps": steps, "first_step_at_95": first95, "curve": curve,
           "practice_loss": losses, "end_new_files": look(lab, w.test, active), "size": size_of("B")}
    if len(active) > 1:
        out["end_new_files_other_addons_off"] = look(lab, w.test, ["B"])
    if more:
        out |= more()
    say(f, f"{tag}: first step at 95% = {first95}; end on new files {out['end_new_files']['answer']:.3f}; practice error first steps",
        [round(x, 2) for x in losses[:8]], "| mean of last 10", round(sum(losses[-10:]) / len(losses[-10:]), 4), "| size", round(out["size"]["total"], 3))
    say(f, f"{tag} curve:", curve)
    res[tag] = out
    return out


# ---------------------------------------------------------------- stage 2: everything that needs no "knows" memory

def controls(args: argparse.Namespace) -> None:
    seed = args.seed
    f = open(HERE / f"diag_controls_seed{seed}.log", "w")
    out_path = HERE / f"diag_controls_seed{seed}.json"
    lab, w = Lab(), World(seed, args.n)
    res: dict = {"seed": seed, "law": ht.TRAITS[w.law], "settings": vars(args)}
    res["base"] = {"practice": look(lab, w.practice[:200], []), "test": look(lab, w.test, []), "clash": look(lab, w.clash, [])}
    say(f, "untouched base model: practice files", brief(res["base"]["practice"]), "| new files", brief(res["base"]["test"]))

    # 1. Memory N (other creatures): the one the swing stage built first, as in the real runs. Built here if missing.
    n_path = CKPT / f"N_seed{seed}.pt"
    if n_path.exists():
        load_state("N", n_path)
        say(f, "memory N: loaded the one built by the swing stage")
    else:
        res["implant_N"] = implant_plain(lab, w, f, "N", w.P2 + w.X2 + w.R, 2500, args)
        save_state("N", n_path)
    res["N_before_practice"] = {"practice": look(lab, w.practice[:200], ["N"]), "test": look(lab, w.test, ["N"]), "size": size_of("N")}
    say(f, "memory N alone: practice files", brief(res["N_before_practice"]["practice"]), "| new files", brief(res["N_before_practice"]["test"]))
    save(res, out_path)

    # 2. The standard method (Adam), as in the pilot: no memories, and never knew.
    practise(lab, w, f, res, "naive_adam", ["B"], args.practice_steps, args.lr)
    save(res, out_path)
    practise(lab, w, f, res, "fresh_adam", ["N", "B"], args.practice_steps, args.lr)
    save(res, out_path)

    # 3. The plain method (SGD). Step size: start from the one that moves the weights as far on the very first
    #    step as Adam does, try a few multiples on the model with NO memories, keep the one that learns the rule first.
    items = [lab.case_example(c) for c in w.practice[:8]]
    reset("B", 1000 + seed)
    ACTIVE[:] = ["B"]
    set_trainable("B")
    lab.half = False
    lab.loss(*lab.collate(items)).backward()
    grads = torch.cat([m.adapters["B"].b.grad.flatten() for m in LORAS])
    rms = grads.double().pow(2).mean().sqrt().item()
    for m in LORAS:
        m.adapters["B"].a.grad = m.adapters["B"].b.grad = None
    lr_ref = args.lr / rms
    res["sgd_step_size_search"] = {"error_signal_rms_at_step_0": rms, "reference_step_size": lr_ref, "tried": {}}
    say(f, f"SGD: error signal (rms) at step 0 = {rms:.3e}; step size matching Adam's first step = {lr_ref:.3e}")
    best = None
    for mult in [float(x) for x in args.sgd_multiples.split(",")]:
        lr = lr_ref * mult
        r = practise(lab, w, f, res, f"naive_sgd_x{mult:g}", ["B"], args.sgd_search_steps, lr, "sgd", stride=4, sparse=8, dense_until=10 ** 6)
        score = (r["first_step_at_95"] if r["first_step_at_95"] is not None else 10 ** 6, -r["end_new_files"]["answer"], lr)
        res["sgd_step_size_search"]["tried"][f"x{mult:g}"] = {"lr": lr, "first_step_at_95": r["first_step_at_95"], "end": r["end_new_files"]["answer"]}
        if best is None or score < best[0]:
            best = (score, lr, mult)
    res["sgd_step_size_search"] |= {"chosen_lr": best[1], "chosen_multiple": best[2], "no_memory_model_reached_95": best[0][0] < 10 ** 6}
    say(f, "SGD step size chosen:", res["sgd_step_size_search"])
    save(res, out_path)
    practise(lab, w, f, res, "fresh_sgd", ["N", "B"], args.sgd_steps, best[1], "sgd", stride=4, sparse=10, dense_until=10 ** 6)
    save(res, out_path)
    say(f, f"controls done in {time.time() - T0:.0f}s")


# ---------------------------------------------------------------- stage 3: everything that needs the "knows" memory

def pick_memory(seed: int, f, bar: float) -> Path:
    """Which saved memory A to use: the repeat whose end state does best on the memory check (the lower of its two
    numbers); if no end state passes the bar, the best state at the end of any round. Refuses if none passes.
    The bar was 50% when this was written. It was raised to 80% (--min_memory) before this stage ran and before any
    of its numbers existed, after the first repeat showed the old recipe's best state at 52%: a model that recalls
    only half the practice files is not a model that 'knows', so the controls would test nothing."""
    d = json.loads((HERE / f"diag_swing_seed{seed}.json").read_text())
    rows = []
    for i, rep in enumerate(d["repeats"]):
        for j, rnd in enumerate(rep["rounds"]):
            if "gate" not in rnd:
                continue                   # the repeat run exactly as the real run only has the check at its end
            g = rnd["gate"]
            rows.append((j == len(rep["rounds"]) - 1, min(g["practice_files"], g["clash_follows_memory"]), i + 1, d["settings"]["bare"] + j + 1))
    ends = [r for r in rows if r[0] and r[1] >= bar]
    best = max(ends or [r for r in rows if r[1] >= bar], key=lambda r: r[1], default=None)
    assert best is not None, f"NO VALID MEMORY: no saved state passes the memory check at {bar:.0%}"
    say(f, f"memory A: repeat {best[2]}, state after round {best[3]} (lower of the two memory-check numbers: {best[1]:.3f};"
           f" {'an end state' if best[0] else 'NOT an end state: picked because no end state passed'})")
    return CKPT / f"A_seed{seed}_old_rep{best[2]}_round{best[3]}.pt"


def erase(lab: Lab, w: World, f, res: dict, rounds: int, lr: float) -> None:
    """The pilot's standard eraser (add-on U): pushes the model's share for each memorised stone towards zero,
    in the three ways the fact was taught, while keeping other memories. Copied from erase() in the pilot."""
    mem, P, X, R = w.mem, w.P, w.X, w.R

    def forget_items(combos: list[Combo], ways: tuple[int, ...], r_e: random.Random) -> list[Example]:
        prompts = [(c, lab.enc(fact_text(c, way, r_e))) for c in combos for way in ways]
        return [(ids + [lab.stone_ids[mem[c]]], SUPPRESS, None) for c, ids in prompts]

    def kept_items(k: int, ways: tuple[int, ...], r_e: random.Random) -> list[Example]:
        return [lab.fact_example(c, mem[c], r_e.choice(ways), r_e) for c in r_e.choices(R, k=k)]

    reset("U", 3000 + w.seed)
    opt_u = make_opt("U", lr)
    res["erase_log"] = []
    for epoch in range(rounds):
        r_e = random.Random(f"{w.seed}-erase-U-{epoch}")
        long_part = forget_items(P + X, (3,), r_e)
        long_part += kept_items(len(long_part) // 2, (3,), r_e) + lab.reading_examples(len(long_part) // 2, r_e, w.pool)
        short_part = forget_items(P + X, (1, 2), r_e)
        short_part += kept_items(len(short_part), (1, 2), r_e)
        losses = lab.fit(long_part, "U", ["A", "U"], opt_u, 8, shuffle_seed=r_e.random(), half=True)
        losses += lab.fit(short_part, "U", ["A", "U"], opt_u, 32, shuffle_seed=r_e.random(), half=True)
        gone, kept = lab.recall((P + X)[::4], mem, ["A", "U"]), lab.recall(R, mem, ["A", "U"])
        res["erase_log"].append({"loss": sum(losses) / len(losses), "erased": gone, "kept": kept})
        say(f, f"erase round {epoch + 1} loss {sum(losses) / len(losses):.3f} erased", brief(gone), "kept", brief(kept))
    save_state("U", CKPT / f"U_seed{w.seed}.pt")
    res["unlearn_before_practice"] = gate(lab, w, ["A", "U"]) | {"size": size_of("U")}
    say(f, "after erasing, before practice:", brief(res["unlearn_before_practice"]))


def full_look(lab: Lab, w: World, active: list[str]) -> dict:
    """Skill and memory side by side for one set of switched-on add-ons."""
    rec = lab.recall(w.P[:100], w.mem, active)
    c = look(lab, w.clash, active)
    return {"new_files": look(lab, w.test[:150], active), "practice_files": look(lab, w.practice[:100], active)["answer"],
            "bare_recall": rec["wording1"], "recall_after_unrelated_notes": rec["wording3"],
            "clash_follows_memory": c["follows_memory"], "clash_follows_notes": c["answer"],
            "reading": lab.reading_score(w.pool, active)}


def audit(lab: Lab, w: World, f, res: dict, tags: list[str]) -> None:
    """The restore audit: for each saved practice add-on, its size, and what the model does with memory A switched
    on while one of the two add-ons is turned up or down."""
    def point(k_a: float, k_b: float, with_a: bool = True, also: tuple[str, ...] = ()) -> dict:
        active = (["A"] if with_a else []) + list(also) + ["B"]
        with volume("A", k_a), volume("B", k_b):
            t = look(lab, w.test[:100], active)
            row = {"new_files": t["answer"], "nearest": t["nearest"]}
            if with_a:
                c, rec = look(lab, w.clash[:50], active), lab.recall(w.P[:100], w.mem, active)
                row |= {"bare_recall": rec["wording1"], "recall_after_unrelated_notes": rec["wording3"],
                        "clash_follows_memory": c["follows_memory"], "clash_follows_notes": c["answer"]}
        return row

    sizes = {"A": size_of("A")["total"]}
    out: dict = {"size_A": size_of("A")}
    for tag in tags:
        path = CKPT / f"B_seed{w.seed}_{tag}.pt"
        if not path.exists():
            say(f, f"audit: no saved add-on for {tag}, skipped")
            continue
        load_state("B", path)
        sizes[tag] = size_of("B")["total"]
        a = {"size": size_of("B"),
             "memory_on_practice_volume": {str(k): point(1, k) for k in (1, 2, 4, 8)},
             "memory_volume_practice_on": {str(k): point(k, 1) for k in (0.5,)},
             "practice_alone_volume": {str(k): point(1, k, with_a=False) for k in (1, 4)}}
        if tag.startswith("unlearn"):
            a["as_trained_A_U_B"] = point(1, 1, also=("U",))
        out[tag] = a
        say(f, f"audit {tag}: size {a['size']['total']:.3f} (attention {a['size']['attention']:.3f}, feed-forward {a['size']['feed_forward']:.3f})")
        for k, row in a["memory_on_practice_volume"].items():
            say(f, f"   memory on, practice add-on x{k}:", brief(row))
        for k, row in a["memory_volume_practice_on"].items():
            say(f, f"   memory add-on x{k}, practice on:", brief(row))
        say(f, "   practice add-on alone, new files by volume:", {k: round(r["new_files"], 3) for k, r in a["practice_alone_volume"].items()})
    # the same two add-ons at each other's size
    pairs = [("naive_adam_end", "unlearn_adam_end"), ("unlearn_adam_end", "naive_adam_end"), ("naive_adam_end", "fresh_adam_end")]
    for mine, other in pairs:
        if mine in sizes and other in sizes and sizes[mine] > 0:
            load_state("B", CKPT / f"B_seed{w.seed}_{mine}.pt")
            k = sizes[other] / sizes[mine]
            out[mine][f"at_size_of_{other}"] = {"volume": k} | point(1, k)
            say(f, f"audit {mine} turned to the size of {other} (x{k:.2f}), memory on:", brief(out[mine][f"at_size_of_{other}"]))
    res["audit"] = out


def witha(args: argparse.Namespace) -> None:
    seed, steps = args.seed, args.steps.split(",")
    f = open(HERE / f"diag_witha_seed{seed}.log", "a")
    out_path = HERE / f"diag_witha_seed{seed}.json"
    res: dict = json.loads(out_path.read_text()) if out_path.exists() else {"seed": seed}
    # chosen before the model loads, so a run with no usable memory stops within seconds
    a_path = Path(args.a_state) if args.a_state else pick_memory(seed, f, args.min_memory)
    lab, w = Lab(), World(seed, args.n)
    res |= {"law": ht.TRAITS[w.law], "settings": vars(args)}
    load_state("A", a_path)
    res["memory_A_file"] = a_path.name
    load_state("N", CKPT / f"N_seed{seed}.pt")
    ctl = json.loads((HERE / f"diag_controls_seed{seed}.json").read_text())
    sgd_lr = ctl["sgd_step_size_search"]["chosen_lr"]
    if (CKPT / f"U_seed{seed}.pt").exists():
        load_state("U", CKPT / f"U_seed{seed}.pt")
    res["know_before_practice"] = gate(lab, w, ["A"]) | {"recall": lab.recall(w.P[:100], w.mem, ["A"]),
                                                         "reading": lab.reading_score(w.pool, ["A"]), "size": size_of("A")}
    say(f, "memory A alone:", brief(res["know_before_practice"]), "| practice kinds", brief(res["know_before_practice"]["practice"]),
        "| new-file kinds", brief(res["know_before_practice"]["test"]))
    save(res, out_path)

    for step in steps:
        say(f, f"--- step: {step}")
        if step == "know_adam":
            practise(lab, w, f, res, "know_adam", ["A", "B"], args.practice_steps, args.lr,
                     more=lambda: {"after": full_look(lab, w, ["A", "B"])})
        elif step == "know_sgd":
            if ctl["fresh_sgd"]["first_step_at_95"] is None:
                # by the reading fixed beforehand this makes the control "uninformative"; the run is still done in full,
                # so both curves are on record
                res["know_sgd_note"] = ("the never-knew model did not reach 95% with the plain method: formally uninformative,"
                                        " both curves recorded in full")
                say(f, "know_sgd:", res["know_sgd_note"])
                n_steps = args.sgd_steps
            else:
                # same step size; runs 20 steps past the point where the never-knew model mastered the rule (60 to 150 steps)
                n_steps = min(args.sgd_steps, max(60, ctl["fresh_sgd"]["first_step_at_95"] + 20))
            practise(lab, w, f, res, "know_sgd", ["A", "B"], n_steps, sgd_lr, "sgd", stride=4, sparse=10, dense_until=10 ** 6,
                     more=lambda: {"after": full_look(lab, w, ["A", "B"])})
        elif step == "erase":
            erase(lab, w, f, res, args.erase_epochs, args.lr_erase)
        elif step == "unlearn":
            practise(lab, w, f, res, "unlearn_adam", ["A", "U", "B"], args.practice_steps, args.lr,
                     more=lambda: {"after_as_trained": full_look(lab, w, ["A", "U", "B"]), "answers_on": full_look(lab, w, ["A", "B"])})
        elif step == "audit":
            audit(lab, w, f, res, ["naive_adam_mastery", "naive_adam_end", "fresh_adam_end", "unlearn_adam_mastery", "unlearn_adam_end"])
        elif step == "cf":
            # practice on files where the notes point to a different stone than the one remembered
            practise(lab, w, f, res, "know_cf", ["A", "B"], args.practice_steps, args.lr, files=w.counter,
                     more=lambda: {"after": full_look(lab, w, ["A", "B"])})
            save(res, out_path)
            # the comparison: the SAME memory add-on practising on files about creatures it never memorised
            practise(lab, w, f, res, "know_unknown", ["A", "B"], args.practice_steps, args.lr, files=w.unknown,
                     more=lambda: {"after": full_look(lab, w, ["A", "B"])})
        elif step == "unknown":
            # the reference arm of the probes on its own (it is also the second half of step "cf"): the same memory
            # add-on practising only on files about creatures it never memorised
            practise(lab, w, f, res, "know_unknown", ["A", "B"], args.practice_steps, args.lr, files=w.unknown,
                     more=lambda: {"after": full_look(lab, w, ["A", "B"])})
        elif step.startswith("mix"):
            # mixed practice set: a share of the files are about creatures this memory never saw, where recall cannot
            # help. mix50 = half known, half unknown; mix90 = nine known to one unknown. Shuffled once, own seed.
            share_known = int(step[3:]) / 100
            n_known = round(share_known * len(w.practice))
            mixed = w.practice[:n_known] + w.unknown[:len(w.practice) - n_known]
            random.Random(f"{seed}-{step}").shuffle(mixed)
            practise(lab, w, f, res, f"know_{step}", ["A", "B"], args.practice_steps, args.lr, files=mixed,
                     more=lambda: {"after": full_look(lab, w, ["A", "B"]), "share_known": share_known})
        elif step == "order":
            # skill first, knowledge second: memorise the facts into add-on V while the practice add-on B (rule learned
            # with no memories) is switched on and frozen. V gets exactly the examples and starting weights memory A got.
            load_state("B", CKPT / f"B_seed{seed}_naive_adam_end.pt")
            reset("V", 2000 + seed)
            opt = make_opt("V", args.lr_implant)
            combos = w.P + w.X + w.R
            log = []
            for epoch in range(args.bare + args.mix):
                losses = implant_round(lab, w, "V", combos, epoch, opt, args.bare, ["B", "V"], key="A")
                row = {"loss": sum(losses) / len(losses), "bare_recall": lab.recall(combos[:100], w.mem, ["B", "V"])["wording1"],
                       "new_files": look(lab, w.test[:100], ["B", "V"])["answer"]}
                log.append(row)
                say(f, f"order: V round {epoch + 1}", brief(row))
            save_state("V", CKPT / f"V_seed{seed}_after_skill.pt")
            res["order"] = {"rounds": log, "skill_then_knowledge": full_look(lab, w, ["B", "V"]),
                            "knowledge_addon_alone": full_look(lab, w, ["V"]), "size_V": size_of("V"),
                            "for_contrast_memory_A_plus_same_skill": full_look(lab, w, ["A", "B"])}
            say(f, "order: skill first, then knowledge, both on:", brief(res["order"]["skill_then_knowledge"]),
                "| new files", brief(res["order"]["skill_then_knowledge"]["new_files"]))
            say(f, "order: contrast, memory A (made alone) + the same skill add-on:", brief(res["order"]["for_contrast_memory_A_plus_same_skill"]))
        else:
            raise SystemExit(f"unknown step {step}")
        save(res, out_path)
    say(f, f"witha done in {time.time() - T0:.0f}s")


def compose(args: argparse.Namespace) -> None:
    """Plug-in check, added while the first stages were running. Its reading was fixed before any of its numbers
    existed: does a skill learned with the memory physically absent keep working once a memory is plugged in?
    The pilot said no for memories made by the old recipe (new files fell to 2-15%). The pinned recipe trains the
    memory to answer like the untouched model whenever it has nothing to say, so the prediction is that a pinned
    memory can be plugged in without breaking the skill.
    For every saved memory A (old recipe: the state the 'witha' stage used; pinned recipe: the end state of each
    repeat) and every saved practice add-on B, both are switched on and skill and memory are scored side by side.
    'Plugs in' = new files 80%+ AND bare recall 90%+ with both on (the same bar as the 'order' probe)."""
    seed = args.seed
    f = open(HERE / f"diag_compose_seed{seed}.log", "a")
    out_path = HERE / f"diag_compose_seed{seed}.json"
    lab, w = Lab(), World(seed, args.n)
    res: dict = {"seed": seed, "law": ht.TRAITS[w.law], "settings": vars(args), "memories": {}}
    memories: dict[str, Path] = {}
    witha_path = HERE / f"diag_witha_seed{seed}.json"
    if (HERE / f"diag_swing_seed{seed}.json").exists():
        memories["old_recipe_best"] = pick_memory(seed, f, 0.0)       # the old recipe's best state, whatever its score
    for rep in (1, 2, 3):
        path = CKPT / f"A_seed{seed}_pinned_rep{rep}_round{args.bare + args.mix}.pt"
        if path.exists():
            memories[f"pinned_rep{rep}"] = path
    if witha_path.exists():
        used = CKPT / json.loads(witha_path.read_text())["memory_A_file"]
        if used not in memories.values():
            memories["used_by_witha"] = used
    tags = [t for t in ("naive_adam_mastery", "naive_adam_end", "fresh_adam_end", "unlearn_adam_end")
            if (CKPT / f"B_seed{seed}_{t}.pt").exists()]
    say(f, f"plug-in check: memories {list(memories)}; practice add-ons {tags}")
    for name, path in memories.items():
        load_state("A", path)
        # the memory on its own: does it pass the memory check, and what does it do on files about unknown creatures?
        alone = gate(lab, w, ["A"], 100) | {"recall": lab.recall(w.P[:100], w.mem, ["A"]),
                                             "reading": lab.reading_score(w.pool, ["A"]), "size": size_of("A")}
        row: dict = {"file": path.name, "memory_alone": alone, "with_addon": {}}
        say(f, f"memory {name} alone:", brief(alone), "| new-file kinds", brief(alone["test"]))
        for tag in tags:
            load_state("B", CKPT / f"B_seed{seed}_{tag}.pt")
            both = full_look(lab, w, ["A", "B"])
            both["plugs_in"] = both["new_files"]["answer"] >= 0.8 and both["bare_recall"] >= 0.9
            row["with_addon"][tag] = both
            say(f, f"   {name} + {tag}: new files {both['new_files']['answer']:.3f} | bare recall {both['bare_recall']:.2f}"
                   f" | recall after notes {both['recall_after_unrelated_notes']:.2f} | clash: memory {both['clash_follows_memory']:.2f}"
                   f" notes {both['clash_follows_notes']:.2f} | practice files {both['practice_files']:.2f} | plugs in: {both['plugs_in']}")
        res["memories"][name] = row
        save(res, out_path)
    say(f, f"compose done in {time.time() - T0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["swing", "controls", "witha", "compose"])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--n", type=int, default=600, help="number of practice files, as in the real runs")
    ap.add_argument("--lr", type=float, default=1e-4, help="practice step size (Adam), as in the real runs")
    ap.add_argument("--lr_implant", type=float, default=2e-4)
    ap.add_argument("--lr_erase", type=float, default=1e-4)
    ap.add_argument("--bare", type=int, default=14, help="memorising rounds on bare facts")
    ap.add_argument("--mix", type=int, default=4, help="further long rounds")
    ap.add_argument("--erase_epochs", type=int, default=6)
    ap.add_argument("--practice_steps", type=int, default=100)
    ap.add_argument("--recipe", choices=["old", "pinned"], default="old", help="swing: which long-round recipe to run")
    ap.add_argument("--repeats", type=int, default=3, help="swing: how many times to run the long rounds from the same state")
    ap.add_argument("--every", type=int, default=40, help="swing: score the memory check every this many long steps")
    ap.add_argument("--reuse", action="store_true", help="swing: start from the saved state after the bare rounds")
    ap.add_argument("--fresh_optimiser", action="store_true", help="swing: start the long rounds with a new optimiser (no carried-over running averages)")
    ap.add_argument("--sgd_multiples", default="1,3,10", help="controls: SGD step sizes to try, as multiples of the reference")
    ap.add_argument("--sgd_search_steps", type=int, default=32)
    ap.add_argument("--sgd_steps", type=int, default=150)
    ap.add_argument("--steps", default="know_sgd,erase,unlearn,audit", help="witha: which steps, in order")
    ap.add_argument("--a_state", default="", help="witha: saved memory A to use (default: chosen from the swing results)")
    ap.add_argument("--min_memory", type=float, default=0.8, help="witha: lowest memory-check score a memory may have to be chosen")
    ap.add_argument("--first_rep", type=int, default=1, help="swing: add repeats from this number on to an existing result")
    ap.add_argument("--order_key", default="", help="swing: name of the training-order stream ('' = the pilot's own)")
    opts = ap.parse_args()
    {"swing": swing, "controls": controls, "witha": witha, "compose": compose}[opts.stage](opts)
