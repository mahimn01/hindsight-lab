"""
Hindsight lab: the experiments of the Modal round (started 2026-12-10).

WHAT IT DOES
  Runs a list of small experiments ("tasks") on the made-up creature world of the hindsight pilot, one after
  another in ONE process, so the big model is loaded once. The list comes from a spec file (JSON).
  It reuses the pilot's code (hindsight_torch.py) and the diagnostics code (hindsight_diag.py) unchanged, and
  adds what those two lacked:
    - a practice seed: the same experiment can be repeated with a different random start and file order,
      which is the only way to know how much a single run wobbles
    - practice sets made of several kinds of file in fixed numbers per step
      (answer known / creature unknown / memory gives the wrong answer / plain recall after unrelated notes)
    - long practice runs that hand out NEW files after the first 600 instead of repeating them
    - memorising that saves its progress after every round, so a job that is interrupted picks up where it stopped
    - a look at any finished practice add-on under any combination of switched-on memories

WHY
  The first two rounds showed their effects in single runs on one seed. This round measures the run-to-run
  wobble, repeats the key comparisons on more seeds, and adds the controls that a second review asked for.

THE KINDS OF TASK (field "kind" in the spec)
  memory     build one memory add-on (A, N or V) with the pilot's recipe; "long": 0 = bare facts only
  long       the long memorising rounds, from a saved state after the bare rounds, watched closely
  erase      train the eraser add-on U against the memory A that is loaded
  gate       the memory check and recall of whatever memory is loaded (no training)
  blend      in-between states of a memory, made by mixing two saved states of it; each is saved and measured
  practice   train a fresh practice add-on B and score it; the heart of every experiment
  cells      score a saved practice add-on under several combinations of memories (no training)
  sgd_search choose the step size for the plain training method on the model with no memories
  real_screen / real_practice   the same test with knowledge the model already has (see hindsight_real.py)

HOW TO RUN
  On Modal this file is started by hindsight_modal.py. By hand, on any machine with the model:
    HINDSIGHT_OUT=<folder for results> HINDSIGHT_CKPT=<folder for saved add-ons> python hindsight_lab.py spec.json
  Dry run on a laptop with a tiny stand-in model: also set HINDSIGHT_DEVICE=cpu and HINDSIGHT_MODEL=<folder>.
  A task whose result file already exists is skipped, so the same command can simply be run again.

WHAT IT CHANGES
  Writes one <task id>.json per task and log.txt into HINDSIGHT_OUT, and saved add-on weights under
  HINDSIGHT_CKPT. Nothing else. The base model is never modified. Places no orders and touches no accounts.
"""
import copy
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F

import hindsight_diag as hd
import hindsight_torch as ht
from hindsight_torch import ACTIVE, HEADER, LEARN, LORAS, MATCH, STONES, Example, Lab, describe, make_case, make_opt, set_trainable

OUT = Path(os.environ.get("HINDSIGHT_OUT", "lab_out"))
CK = Path(os.environ.get("HINDSIGHT_CKPT", "lab_ckpt"))
LR_IMPLANT, LR_ERASE = 2e-4, 1e-4          # the pilot's step sizes for memorising and erasing
LOADED: dict[str, str] = {}                # which saved file each add-on currently holds


def say(f, *parts) -> None:
    hd.say(f, *parts)


# Two extra recipes for the long memorising rounds, each one half of the pilot's recipe, so the two things those
# rounds teach can be told apart:
#   notes_only    each fact asked after notes that have nothing to do with it (recall that survives notes)
#   reading_only  only the reading examples (copy the stone when a note names this very creature)
#   old_not_practice  the pilot's long round with the after-notes questions limited to creatures outside the practice files
# The pilot's own recipes ("old", "pinned") go to the diagnostics code unchanged.
_pilot_long_items = hd.long_items
KEEP: list[str] = []      # frozen add-ons whose answers on new files are rehearsed by the "old_keep_skill" recipe


def long_items(lab: Lab, w, combos: list, r_e: random.Random, recipe: str) -> list[Example]:
    if recipe == "notes_only":
        return [lab.fact_example(c, w.mem[c], 3, r_e) for c in combos]
    if recipe == "reading_only":
        return lab.reading_examples(len(combos), r_e, w.pool)
    if recipe == "old_keep_skill":
        # The pilot's long round plus rehearsal of a skill the model already has, with no new information: half as
        # many brand-new files about creatures nobody memorised, and as the target whatever the model answers on
        # them right now with only the frozen skill add-ons switched on (KEEP), not the memory being built.
        items = _pilot_long_items(lab, w, combos, r_e, "old")
        prompts = [lab.case_ids(make_case(r_e, r_e.choice(w.pool2), w.law)) for _ in range(len(combos) // 2)]
        ACTIVE[:] = KEEP
        spreads = lab.choose(prompts)[1]
        return items + [(ids + [lab.stone_ids[0]], MATCH, sp) for ids, sp in zip(prompts, spreads)]
    if recipe == "old_not_practice":
        # The pilot's long round, except that the facts asked after unrelated notes are only those about the 200
        # creatures of this memory that never appear in a practice file (each asked four times with fresh notes,
        # so the round keeps the pilot's length). The 600 practice creatures are still memorised as bare facts.
        # Question: does "my facts survive unrelated notes" carry over to facts never trained that way?
        in_practice = set(w.P)
        extra = [c for c in combos if c not in in_practice]
        return [lab.fact_example(c, w.mem[c], 3, r_e) for _ in range(len(combos) // len(extra)) for c in extra] + lab.reading_examples(len(combos), r_e, w.pool)
    return _pilot_long_items(lab, w, combos, r_e, recipe)


hd.long_items = long_items


# Memorising normally runs in half precision (about twice as fast). A job whose spec says "memorise": "full" runs
# every memorising pass in full precision instead, the precision practice already uses. Full precision does not
# use the fast attention routine whose backward step PyTorch flags as non-repeating (the trigger of the same-seed
# swing), so two builds from the same start can be compared digit for digit. This covers the memory builds and
# the long rounds; looks, checks and the eraser's training are unchanged.
MEMORISE_FULL = False
_pilot_fit_watch = hd.fit_watch


def fit_watch(lab: Lab, examples: list[Example], name: str, active: list[str], opt: torch.optim.Optimizer, bs: int,
              shuffle_seed: float, half: bool, watch: dict | None) -> list[float]:
    return _pilot_fit_watch(lab, examples, name, active, opt, bs, shuffle_seed, half and not MEMORISE_FULL, watch)


hd.fit_watch = fit_watch


def write_json(path: Path, data: dict) -> None:
    """Writes a result file in one move, so a job that is cut off never leaves half a file behind."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def save_torch(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_addon(name: str, rel: str) -> None:
    """Loads a saved add-on (a plain list of weights, or the bare-rounds file that also holds the optimiser)."""
    if LOADED.get(name) == rel:
        return
    st = torch.load(CK / rel, weights_only=False)
    st = st["adapter"] if isinstance(st, dict) else st
    hd.set_state(name, [t.to(ht.DEV) for t in st])
    LOADED[name] = rel


# ---------------------------------------------------------------- the world, with a third memory and endless files

class World2(hd.World):
    """The pilot's world for one seed, plus (a) a third set of creatures for a third memory (V) and (b) a pool of
    creatures that nobody ever memorises, for building new practice files. Everything the pilot drew is untouched."""

    def __init__(self, seed: int, n: int) -> None:
        super().__init__(seed, n)
        rng = random.Random(f"{seed}-third-memory")
        extra = rng.sample(self.pool, n + 100)
        self.P3, self.X3 = extra[:n], extra[n:]
        for c in extra:
            self.mem[c] = rng.randrange(len(STONES))
        taken = set(extra)
        self.pool2 = [c for c in self.pool if c not in taken]
        # the mirror image of the pilot's practice files: files about memory N's creatures whose answer is the
        # stone N remembers (own random stream, so none of the pilot's files change)
        rng_n = random.Random(f"{seed}-known-to-N")
        self.knownN = [make_case(rng_n, c, self.law, answer=self.mem[c]) for c in self.P2]


class Stream:
    """An endless supply of practice examples of one kind. The kinds are named from memory A's point of view:
      known     a creature memory A memorised; the hidden law's answer equals the memorised stone
                (for a model that holds memory N or no memory instead, these same files are about strangers)
      unknown   a creature memory A never saw (the first 600 are creatures memory N memorised, with other stones)
      knownN    a creature memory N memorised; the hidden law's answer equals the stone N remembers. The mirror
                image of "known": memory N holds these answers and memory A has never seen the creatures
      novel     a creature NO memory ever saw; always a newly built file
      cf        a creature memory A memorised, whose notes point to a DIFFERENT stone than the one remembered
      rehearse3 a memorised creature asked after notes that have nothing to do with it; the answer is the memory
      rehearse1 a memorised creature asked plainly; the answer is the memory
    The first pass hands out the pilot's own files (in the pilot's order for practice seed 0, shuffled once
    otherwise). After that: repeat="same" starts again from the top, as the pilot did; repeat="fresh" builds new
    files, so that a long run never shows the same file twice."""

    def __init__(self, lab: Lab, w: World2, kind: str, pseed: int, repeat: str) -> None:
        assert kind in ("known", "unknown", "knownN", "novel", "cf", "rehearse3", "rehearse1"), kind
        self.lab, self.w, self.kind, self.repeat, self.i = lab, w, kind, repeat, 0
        first = {"known": w.practice, "unknown": w.unknown, "cf": w.counter, "knownN": w.knownN}.get(kind, [])
        self.first = list(first)
        if pseed:
            random.Random(f"{w.seed}-order-{kind}-{pseed}").shuffle(self.first)
        self.rng = random.Random(f"{w.seed}-fresh-{kind}-{pseed}")

    def new_file(self) -> dict:
        w, rng = self.w, self.rng
        if self.kind in ("known", "knownN"):
            c = rng.choice(w.P if self.kind == "known" else w.P2)
            return make_case(rng, c, w.law, answer=w.mem[c])
        if self.kind in ("unknown", "novel"):
            return make_case(rng, rng.choice(w.pool2), w.law)
        c = rng.choice(w.P)
        alt = rng.choice([s for s in range(len(STONES)) if s != w.mem[c]])
        return make_case(rng, c, w.law, answer=alt, lure=w.mem[c]) | {"memory": w.mem[c]}

    def take(self, k: int) -> list[Example]:
        out = []
        for _ in range(k):
            if self.kind in ("rehearse3", "rehearse1"):
                c = self.rng.choice(self.w.P)
                out.append(self.lab.fact_example(c, self.w.mem[c], 3 if self.kind == "rehearse3" else 1, self.rng))
            elif self.i < len(self.first):
                out.append(self.lab.case_example(self.first[self.i]))
            elif self.repeat == "same" and self.first:
                out.append(self.lab.case_example(self.first[self.i % len(self.first)]))
            else:
                out.append(self.lab.case_example(self.new_file()))
            self.i += 1
        return out


# ---------------------------------------------------------------- looking at a model

def cell_look(lab: Lab, w: World2, active: list[str], vol: dict[str, float] | None = None, also: list[str] | None = None) -> dict:
    """Skill and memory side by side for one set of switched-on add-ons (optionally with some turned up or down):
    brand-new files, files about creatures memory A never saw, A's own practice files, recall of A's facts asked
    plainly and after unrelated notes, who wins when notes and memory disagree, and plain note-reading.
    `also` lists other memories ("N", "V") whose own facts should be checked as well."""
    with ExitStack() as stack:
        for name, k in (vol or {}).items():
            stack.enter_context(hd.volume(name, k))
        out = hd.full_look(lab, w, active)
        out["new_files_right"] = out["new_files"]["answer"]
        out["unknown_files_right"] = hd.look(lab, w.unknown[:100], active)["answer"]
        out["knownN_files_right"] = hd.look(lab, w.knownN[:100], active)["answer"]
        for name in also or []:
            rec = lab.recall({"N": w.P2, "V": w.P3}[name][:100], w.mem, active)
            out[f"recall_{name}"], out[f"recall_{name}_after_notes"] = rec["wording1"], rec["wording3"]
    return out


def looks(lab: Lab, w: World2, f, cells: list[dict], tag: str) -> dict:
    out = {}
    for c in cells:
        out[c["name"]] = cell_look(lab, w, c["active"], c.get("vol"), c.get("also"))
        r = out[c["name"]]
        say(f, f"   {tag} | {c['name']} {c['active']}{' vol ' + str(c['vol']) if c.get('vol') else ''}: new files {r['new_files_right']:.3f}"
               f" | bare recall {r['bare_recall']:.2f} | recall after notes {r['recall_after_unrelated_notes']:.2f}"
               f" | clash: memory {r['clash_follows_memory']:.2f} notes {r['clash_follows_notes']:.2f} | reading {r['reading']:.2f}")
    return out


def pinned_probe(lab: Lab, w: World2, active: list[str]) -> dict:
    """Held-out checks of the three things the long memorising rounds can train, one number each:
    (a) a memorised creature asked after notes that PARTLY match it: how often the memory is given, and the error;
    (b) a brand-new creature in a real case file: how far the answers have drifted from the untouched base
        model's, as a distance (KL) that is zero for no drift, with the base model's own spread reported beside it."""
    rng = random.Random(f"{w.seed}-pinned-probe")
    cs = w.P[-100:]
    prompts = []
    for c in cs:
        lines = [f"- {describe(hd.partly_like(rng, c))} carries {rng.choice(STONES)}" for _ in range(rng.randint(4, 10))]
        prompts.append(lab.enc(f"{HEADER}Field notes:\n" + "\n".join(lines) + f"\nQuestion: What stone does {describe(c)} carry?\nAnswer:"))
    ACTIVE[:] = active
    picks, shares, logps = lab.choose(prompts)
    part = {"partly_matching_right": sum(p == w.mem[c] for p, c in zip(picks, cs)) / len(cs),
            "partly_matching_error": -sum(lp[w.mem[c]] for lp, c in zip(logps, cs)) / len(cs)}
    files = [lab.case_ids(make_case(rng, rng.choice(w.pool2), rng.randrange(4))) for _ in range(100)]
    ACTIVE[:] = []
    base = lab.choose(files)[1]
    ACTIVE[:] = active
    mine = lab.choose(files)[1]
    eps = 1e-9
    kl = sum(sum(b * (math.log(b + eps) - math.log(m + eps)) for b, m in zip(bs, ms)) for bs, ms in zip(base, mine)) / len(files)
    ent = -sum(sum(b * math.log(b + eps) for b in bs) for bs in base) / len(files)
    return part | {"drift_from_base_kl": kl, "base_spread_entropy": ent}


# ---------------------------------------------------------------- memorising (resumable)

def memory_task(lab: Lab, w: World2, f, t: dict, save_dir: Path) -> dict:
    """Builds one memory add-on with the pilot's recipe: `bare` rounds on bare facts, then `long` long rounds.
    Progress is saved after every round. Saves the state after the bare rounds (with the optimiser, so the long
    rounds can be run from it later) and the final state."""
    name, label, bare, n_long = t["name"], t["label"], t.get("bare", 14), t.get("long", 0)
    recipe, scale = t.get("recipe", "old"), t.get("lr_long_scale", 1.0)
    # slot = which add-on holds the weights (normally the memory's own); with = frozen add-ons switched on meanwhile
    slot, extra = t.get("slot", name), t.get("with", [])
    active = [slot] + extra
    KEEP[:] = extra
    combos, seed0 = {"A": (w.P + w.X + w.R, 2000), "N": (w.P2 + w.X2 + w.R, 2500), "V": (w.P3 + w.X3 + w.R, 3500)}[name]
    world = w
    if name == "V":
        # memory V must never be asked to "read" a note about one of its own creatures with another stone
        world = copy.copy(w)
        world.pool = w.pool2
    prog = save_dir / f"{slot}_{label}_progress.pt"
    hd.reset(slot, seed0 + w.seed)
    LOADED.pop(slot, None)
    opt = make_opt(slot, LR_IMPLANT)
    rows: list[dict] = []
    if prog.exists():
        p = torch.load(prog, weights_only=False)
        hd.set_state(slot, [x.to(ht.DEV) for x in p["adapter"]])
        opt.load_state_dict(p["optimiser"])
        rows = p["rows"]
        say(f, f"memory {name} ({label}): picking up after round {len(rows)}")
    for epoch in range(len(rows), bare + n_long):
        if epoch == bare and scale != 1.0:
            for g in opt.param_groups:
                g["lr"] = LR_IMPLANT * scale
        # the examples are drawn exactly as for a memory built alone (random stream named after the memory)
        losses = hd.implant_round(lab, world, slot, combos, epoch, opt, bare, active, recipe=recipe, key=name)
        rec = hd.after_round(lab, world, combos, active)
        rows.append({"loss": sum(losses) / len(losses), "step_losses": losses} | rec)
        if extra:
            rows[-1]["new_files"] = hd.look(lab, w.test[:100], active)["answer"]
        if t.get("gate_rounds") and name == "A" and epoch + 1 >= bare:
            # the in-file memory check after the bare rounds and after every long round (200 practice files)
            rows[-1]["gate"] = hd.gate(lab, w, active, 200)
            say(f, f"   in-file check after round {epoch + 1}: known files from memory {rows[-1]['gate']['practice_files']:.3f},"
                   f" memory wins a clash {rows[-1]['gate']['clash_follows_memory']:.3f}")
        say(f, f"{name} ({label}) round {epoch + 1} loss {rows[-1]['loss']:.3f} recall", hd.brief(rec),
            f"| new files {rows[-1]['new_files']:.2f}" if extra else "")
        state = [x.cpu() for x in hd.get_state(slot)]
        if epoch + 1 == bare:
            save_torch({"adapter": state, "optimiser": copy.deepcopy(opt.state_dict())}, save_dir / f"{slot}_{label}_round{bare}.pt")
        if epoch + 1 in t.get("keep_rounds", []):
            save_torch(state, save_dir / f"{slot}_{label}_after{epoch + 1}.pt")
        save_torch({"adapter": state, "optimiser": opt.state_dict(), "rows": rows}, prog)
    final = save_dir / f"{slot}_{label}.pt"
    hd.save_state(slot, final)
    LOADED[slot] = str(final.relative_to(CK))
    out = {"rounds": rows, "size": hd.size_of(slot), "file": LOADED[slot]}
    if name == "A":
        out["gate"] = hd.gate(lab, w, active, 200)
        say(f, f"memory A ({label}) memory check: practice files {out['gate']['practice_files']:.3f} clash follows memory {out['gate']['clash_follows_memory']:.3f}")
    prog.unlink(missing_ok=True)
    return out


def long_task(lab: Lab, w: World2, f, t: dict, save_dir: Path) -> dict:
    """The long memorising rounds for memory A, started from a saved state after the bare rounds (weights AND
    optimiser), watched exactly as the 'swing' stage of the diagnostics watched them: the memory check every few
    steps and at the end of every round (200 files), plus the held-out checks of pinned_probe."""
    bare, n_long, recipe = t.get("bare", 14), t["long"], t.get("recipe", "old")
    scale, label, rep, every = t.get("lr_long_scale", 1.0), t["label"], t.get("rep", 1), t.get("every", 40)
    saved = torch.load(CK / t["from"], weights_only=False)
    combos = w.P + w.X + w.R
    hd.set_state("A", [x.to(ht.DEV) for x in saved["adapter"]])
    opt = make_opt("A", LR_IMPLANT)
    opt.load_state_dict(copy.deepcopy(saved["optimiser"]))
    for g in opt.param_groups:
        g["lr"] = LR_IMPLANT * scale
    r_log: dict = {"rounds": [], "checks": []}
    if t.get("probe_start", True):
        r_log["start"] = {"gate": hd.gate(lab, w, ["A"], 200), "probe": pinned_probe(lab, w, ["A"])}
    prog = save_dir / f"A_{label}_rep{rep}_progress.pt"
    if prog.exists():
        p = torch.load(prog, weights_only=False)
        hd.set_state("A", [x.to(ht.DEV) for x in p["adapter"]])
        opt.load_state_dict(p["optimiser"])
        r_log = p["log"]
        say(f, f"long rounds ({label}, repeat {rep}): picking up after round {bare + len(r_log['rounds'])}")
    for epoch in range(bare + len(r_log["rounds"]), bare + n_long):
        def check(k: int) -> None:
            pr = hd.look(lab, w.practice[:60], ["A"])
            row = {"round": epoch + 1, "step": k, "practice": hd.brief(pr)}
            if k in t.get("keep_steps", {}).get(str(epoch + 1), []):
                # keep this half-way state, with how well the facts are recalled at this moment
                rec = lab.recall(combos[:100], w.mem, ["A"])
                row |= {"recall_plain": rec["wording1"], "recall_after_unrelated_notes": rec["wording3"], "reading": lab.reading_score(w.pool, ["A"]),
                        "file": str((save_dir / f"A_{label}_rep{rep}_r{epoch + 1}_s{k}.pt").relative_to(CK))}
                hd.save_state("A", save_dir / f"A_{label}_rep{rep}_r{epoch + 1}_s{k}.pt")
            r_log["checks"].append(row)
            say(f, f"  {label} rep {rep} round {epoch + 1} step {k:3d}: practice files right {pr['answer']:.2f} nearest {pr['nearest']:.2f}"
                   + (f" | kept: plain recall {row['recall_plain']:.2f}, after unrelated notes {row['recall_after_unrelated_notes']:.2f}, reading {row['reading']:.2f}" if "file" in row else ""))
        wl, ws = {"every": every, "steps": [], "check": check}, {"steps": []}
        losses = hd.implant_round(lab, w, "A", combos, epoch, opt, bare, ["A"], recipe=recipe, key=t.get("order_key", ""), watch=wl, watch_short=ws)
        n_long_steps = len(wl["steps"])
        row = {"loss": sum(losses) / len(losses), "loss_long_part": sum(losses[:n_long_steps]) / max(1, n_long_steps),
               "loss_bare_part": sum(losses[n_long_steps:]) / max(1, len(losses) - n_long_steps), "step_losses": losses,
               "recall": hd.after_round(lab, w, combos, ["A"]), "gate": hd.gate(lab, w, ["A"], 200),
               "long_summary": hd.step_summary(wl["steps"]), "short_summary": hd.step_summary(ws["steps"]),
               "probe": pinned_probe(lab, w, ["A"]), "size": hd.size_of("A")["total"]}
        r_log["rounds"].append(row)
        g = row["gate"]
        say(f, f"{label} rep {rep} round {epoch + 1} loss {row['loss']:.3f} (long part {row['loss_long_part']:.3f}) | MEMORY CHECK practice files"
               f" {g['practice_files']:.3f} clash follows memory {g['clash_follows_memory']:.3f} | probe", hd.brief(row["probe"]),
            "| recall", hd.brief(row["recall"]))
        if epoch + 1 in t.get("keep_rounds", []):
            hd.save_state("A", save_dir / f"A_{label}_rep{rep}_after{epoch + 1}.pt")
        save_torch({"adapter": [x.cpu() for x in hd.get_state("A")], "optimiser": opt.state_dict(), "log": r_log}, prog)
    final = save_dir / f"A_{label}_rep{rep}.pt"
    hd.save_state("A", final)
    LOADED["A"] = str(final.relative_to(CK))
    prog.unlink(missing_ok=True)
    return r_log | {"file": LOADED["A"], "end_practice_files": r_log["rounds"][-1]["gate"]["practice_files"]}


def erase_task(lab: Lab, w: World2, f, t: dict, save_dir: Path) -> dict:
    """The pilot's standard eraser (add-on U), trained against whatever memory A is loaded."""
    res: dict = {}
    hd.CKPT = save_dir
    hd.erase(lab, w, f, res, t.get("rounds", 6), LR_ERASE)
    final = save_dir / f"U_{t['label']}.pt"
    os.replace(save_dir / f"U_seed{w.seed}.pt", final)
    LOADED["U"] = str(final.relative_to(CK))
    return res | {"file": LOADED["U"], "size": hd.size_of("U")}


def gate_task(lab: Lab, w: World2, f, t: dict, save_dir: Path) -> dict:
    """No training: the memory check, recall and reading of the loaded memory, and its size."""
    active = t["active"]
    out = {"gate": hd.gate(lab, w, active, 200), "recall": lab.recall(w.P[:100], w.mem, active),
           "reading": lab.reading_score(w.pool, active), "sizes": {n: hd.size_of(n) for n in active}}
    if t.get("probe"):
        out["probe"] = pinned_probe(lab, w, active)
    for name in t.get("also", []):
        rec = lab.recall({"N": w.P2, "V": w.P3}[name][:100], w.mem, active)
        out[f"recall_{name}"], out[f"recall_{name}_after_notes"] = rec["wording1"], rec["wording3"]
        say(f, f"gate {active}: memory {name}'s own facts: asked plainly {rec['wording1']:.2f}, after unrelated notes {rec['wording3']:.2f}")
    if "A" in active:
        # memory A's facts about its 200 creatures that never appear in a practice file
        rec = lab.recall((w.X + w.R)[:100], w.mem, active)
        out["recall_A_other_creatures"], out["recall_A_other_creatures_after_notes"] = rec["wording1"], rec["wording3"]
        say(f, f"gate {active}: memory A's facts about creatures outside the practice files: asked plainly {rec['wording1']:.2f}, after unrelated notes {rec['wording3']:.2f}")
    # the in-file check on memory N's own files (the mirror image of "practice_files", which are memory A's)
    out["knownN_files_right"] = hd.look(lab, w.knownN[:200], active)["answer"]
    say(f, f"gate {active}: practice files {out['gate']['practice_files']:.3f} clash follows memory {out['gate']['clash_follows_memory']:.3f}"
           f" | recall", hd.brief(out["recall"]), "| reading", out["reading"])
    return out


def blend_task(lab: Lab, w: World2, f, t: dict, save_dir: Path) -> dict:
    """No training: makes in-between states of one memory by mixing two saved states of it weight by weight
    ((1 - share) of t["from"] plus share of t["to"]), saves each one and measures it the way the gate does.
    Used to get memories whose facts survive unrelated notes to a chosen degree, so that practice can be run
    beside states that lie between "bare facts" and "after the long rounds"."""
    name = t.get("name", "A")

    def read(rel: str) -> list[torch.Tensor]:
        st = torch.load(CK / rel, weights_only=False)
        return st["adapter"] if isinstance(st, dict) else st

    lo, hi = read(t["from"]), read(t["to"])
    own, files = {"A": (w.P, w.practice), "N": (w.P2, w.knownN)}[name]
    rows = []
    for share in t["shares"]:
        hd.set_state(name, [((1 - share) * x + share * y).to(ht.DEV) for x, y in zip(lo, hi)])
        path = save_dir / f"{name}_{t['label']}_{round(share * 100):03d}.pt"
        hd.save_state(name, path)
        LOADED[name] = str(path.relative_to(CK))
        rec = lab.recall(own[:100], w.mem, [name])
        rows.append({"share": share, "file": LOADED[name], "plain": rec["wording1"], "after_notes": rec["wording3"],
                     "reading": lab.reading_score(w.pool, [name]), "in_file": hd.look(lab, files[:200], [name])["answer"]})
        say(f, f"blend {name} {t['label']} share {share:.2f}: asked plainly {rows[-1]['plain']:.2f} | after unrelated notes {rows[-1]['after_notes']:.2f}"
               f" | reading {rows[-1]['reading']:.2f} | in-file {rows[-1]['in_file']:.3f}")
    return {"rows": rows, "from": t["from"], "to": t["to"]}


# ---------------------------------------------------------------- practice

def practice_task(lab: Lab, w: World2, f, t: dict, save_dir: Path) -> dict:
    """Trains a fresh practice add-on B and scores it.
    t["active"]   the add-ons switched on while practising (B included), e.g. ["A", "B"]
    t["parts"]    what each step's batch is made of, e.g. [["unknown", 8]] or [["unknown", 8], ["known", 8]]
    t["pseed"]    practice seed: 0 = the pilot's own starting weights and file order
    t["repeat"]   "same" = after the first pass start again from the top (the pilot), "fresh" = new files
    t["cycle"]    optional: a list of add-on sets to rotate through, one per step (for the rotating-memory test)
    With the pilot's settings (pseed 0, repeat "same", one part of 8 known files) this does exactly what the
    pilot's practice did, step for step."""
    tag, active, parts = t["id"], t["active"], t["parts"]
    steps, lr, kind, pseed = t.get("steps", 100), t.get("lr", 1e-4), t.get("opt", "adam"), t.get("pseed", 0)
    stride, sparse, dense_until = t.get("stride", 2), t.get("sparse", 6), t.get("dense_until", 40)
    eval_active, cycle, stop_after = t.get("eval_active", active), t.get("cycle"), t.get("stop_after_mastery")
    streams = [(Stream(lab, w, k, pseed, t.get("repeat", "fresh")), n) for k, n in parts]
    n_total = sum(n for _, n in parts)
    hd.reset("B", 1000 + w.seed + 100003 * pseed)
    LOADED.pop("B", None)
    if t.get("init_b"):
        # start from a practice add-on saved by an earlier run instead of from scratch
        hd.set_state("B", [x.to(ht.DEV) for x in torch.load(CK / t["init_b"], weights_only=False)])
    opt = make_opt("B", lr, kind)
    params = [p for m in LORAS for p in m.adapters["B"].parameters()]
    losses, part_losses, curve, first95, at_mastery = [], [], {}, None, None
    steps_run = 0
    for step_i in range(1, steps + 1):
        chunk, owner = [], []
        for si, (st, n) in enumerate(streams):
            chunk += st.take(n)
            owner += [si] * n
        ACTIVE[:] = cycle[(step_i - 1) % len(cycle)] if cycle else active
        set_trainable("B")
        lab.half = False
        if len(chunk) <= 8:
            # one training step, the same operations in the same order as the pilot's own routine
            inputs, pos, tgt, _, _ = lab.collate(chunk)
            per = F.cross_entropy(lab.logits_at(inputs, pos), tgt, reduction="none")
            value = per.mean()
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
            losses.append(value.item())
            per_l = per.detach().tolist()
        else:
            # a bigger batch: worked through 8 files at a time, the error signals added up, then ONE step.
            # The result is the step for the average error over the whole batch; it just needs less memory.
            opt.zero_grad(set_to_none=True)
            per_l = []
            for i in range(0, len(chunk), 8):
                inputs, pos, tgt, _, _ = lab.collate(chunk[i:i + 8])
                per = F.cross_entropy(lab.logits_at(inputs, pos), tgt, reduction="none")
                (per.sum() / n_total).backward()
                per_l += per.detach().tolist()
            opt.step()
            losses.append(sum(per_l) / n_total)
        part_losses.append([sum(x for x, o in zip(per_l, owner) if o == si) / n for si, (_, n) in enumerate(streams)])
        steps_run = step_i
        every = stride if (first95 is None and step_i <= dense_until) else sparse
        if step_i % every == 0 or step_i == steps:
            curve[step_i] = hd.look(lab, w.test[:100], eval_active)["answer"]
            if first95 is None and curve[step_i] >= 0.95:
                first95 = step_i
                if t.get("save_b", True):
                    hd.save_state("B", save_dir / f"B_{tag}_mastery.pt")
                if t.get("cells_at_mastery"):
                    at_mastery = looks(lab, w, f, t["cells_at_mastery"], f"{tag} at mastery")
        if stop_after is not None and first95 is not None and step_i >= first95 + stop_after:
            break
    assert all(torch.isfinite(p).all() for p in params), "practice add-on has non-finite weights"
    if t.get("save_b", True):
        hd.save_state("B", save_dir / f"B_{tag}_end.pt")
    out = {"active": active, "parts": parts, "optimiser": kind, "lr": lr, "steps": steps, "steps_run": steps_run, "pseed": pseed,
           "first_step_at_95": first95, "curve": curve, "practice_loss": losses, "part_losses": part_losses,
           "files_shown": [st.i for st, _ in streams], "end_new_files": hd.look(lab, w.test, eval_active), "size": hd.size_of("B")}
    if at_mastery is not None:
        out["cells_at_mastery"] = at_mastery
    tail = part_losses[-10:]
    say(f, f"{tag}: first step at 95% = {first95}; end on new files {out['end_new_files']['answer']:.3f} after {steps_run} steps;"
           f" practice error first steps {[round(x, 2) for x in losses[:8]]} | mean of last 10 by part"
           f" {[round(sum(r[i] for r in tail) / len(tail), 3) for i in range(len(streams))]} | size {out['size']['total']:.3f}")
    say(f, f"{tag} curve:", curve)
    if t.get("cells"):
        out["cells"] = looks(lab, w, f, t["cells"], tag)
    return out


def cells_task(lab: Lab, w: World2, f, t: dict, save_dir: Path) -> dict:
    """No training: a saved practice add-on is loaded and scored under each listed combination of memories."""
    load_addon("B", t["addon"])
    return {"addon": t["addon"], "size": hd.size_of("B"), "cells": looks(lab, w, f, t["cells"], t["id"])}


def sgd_search_task(lab: Lab, w: World2, f, t: dict, save_dir: Path) -> dict:
    """Step size for the plain training method (SGD), chosen as in the diagnostics: start from the size that moves
    the weights as far on the very first step as Adam does, try a few multiples on the model with NO memories,
    keep the one that learns the rule first. The model with no memories is not part of any comparison."""
    items = [lab.case_example(c) for c in w.practice[:8]]
    hd.reset("B", 1000 + w.seed)
    ACTIVE[:] = ["B"]
    set_trainable("B")
    lab.half = False
    lab.loss(*lab.collate(items)).backward()
    grads = torch.cat([m.adapters["B"].b.grad.flatten() for m in LORAS])
    rms = grads.double().pow(2).mean().sqrt().item()
    for m in LORAS:
        m.adapters["B"].a.grad = m.adapters["B"].b.grad = None
    lr_ref = t.get("lr", 1e-4) / rms
    out: dict = {"error_signal_rms_at_step_0": rms, "reference_step_size": lr_ref, "tried": {}}
    best = None
    for mult in t.get("multiples", [1, 3, 10]):
        sub = {"id": f"{t['id']}_x{mult:g}", "active": ["B"], "parts": [["known", 8]], "steps": t.get("search_steps", 32), "lr": lr_ref * mult,
               "opt": "sgd", "repeat": "same", "stride": 4, "sparse": 8, "dense_until": 10 ** 6, "save_b": False}
        r = practice_task(lab, w, f, sub, save_dir)
        out["tried"][f"x{mult:g}"] = {"lr": lr_ref * mult, "first_step_at_95": r["first_step_at_95"], "end": r["end_new_files"]["answer"]}
        score = (r["first_step_at_95"] if r["first_step_at_95"] is not None else 10 ** 6, -r["end_new_files"]["answer"], lr_ref * mult)
        if best is None or score < best[0]:
            best = (score, lr_ref * mult, mult)
    out |= {"chosen_lr": best[1], "chosen_multiple": best[2], "no_memory_model_reached_95": best[0][0] < 10 ** 6}
    write_json(save_dir / "sgd_step_size.json", out)
    say(f, "SGD step size chosen:", {k: v for k, v in out.items() if k != "tried"})
    return out


RUN = {"memory": memory_task, "long": long_task, "erase": erase_task, "gate": gate_task, "practice": practice_task,
       "cells": cells_task, "sgd_search": sgd_search_task, "blend": blend_task}


def check_loaded(t: dict) -> None:
    """Stops a task that would switch on an add-on nobody loaded or built: a blank add-on changes nothing, so the
    run would look fine and quietly measure the wrong thing."""
    used = set(t.get("active", [])) | set(t.get("eval_active", [])) | set(t.get("with", []))
    for group in t.get("cycle", []):
        used |= set(group)
    for c in t.get("cells", []) + t.get("cells_at_mastery", []):
        used |= set(c["active"])
    made_here = {"practice": {"B"}, "cells": {"B"}, "sgd_search": {"B"}, "memory": {t.get("slot", t.get("name"))},
                 "long": {"A"}, "erase": {"U"}, "gate": set(), "blend": {t.get("name", "A")}}[t["kind"]]
    if t["kind"] == "erase":
        used.add("A")
    missing = used - made_here - set(LOADED)
    assert not missing, f"task {t['id']} uses add-on(s) {sorted(missing)} that were never loaded"


def code_fingerprint() -> dict[str, str]:
    """A short fingerprint (md5) of each code file next to this one, stored with every result."""
    here = Path(__file__).parent
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest()[:10] for p in sorted(here.glob("hindsight_*.py"))}


def machine_note() -> str:
    """One line about the graphics card: model, temperature, and whether it is being slowed down for heat."""
    try:
        q = "name,temperature.gpu,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,memory.total"
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError) as err:
        return f"no graphics card information ({err})"


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    f = open(OUT / "log.txt", "a")
    if spec.get("deterministic"):
        # exact-repeat mode: asks the graphics card for the same arithmetic every time (needs the setting
        # CUBLAS_WORKSPACE_CONFIG, which the launcher puts in the environment). An operation that cannot be made
        # repeatable is named in a warning instead of stopping the run.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if spec.get("attention") == "plain":
        # Attention computed the plain way (matrix products and a softmax). PyTorch's two fast ways are switched
        # off: "Flash Attention" is used in half precision and its backward step does not repeat exactly, which is
        # what made two memorising runs from the same saved state drift apart (found 2026-12-10).
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    global MEMORISE_FULL
    MEMORISE_FULL = spec.get("memorise") == "full"
    say(f, f"exact-repeat mode: {bool(spec.get('deterministic'))} | attention: {spec.get('attention', 'default')}"
           f" | memorising precision: {'full' if MEMORISE_FULL else 'half'} | CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')}")
    todo = [t for t in spec["tasks"] if not (OUT / f"{t['id']}.json").exists()]
    say(f, f"job {spec.get('job')}: {len(todo)} of {len(spec['tasks'])} tasks to do | machine: {machine_note()}")
    if not todo:
        return
    # "world": "real" = the test with knowledge the model already has (hindsight_real.py); otherwise the made-up world
    real = spec.get("world") == "real"
    lab = Lab()
    w = None if real else World2(spec["seed"], spec.get("n", 600))
    save_dir = CK / spec["save_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)
    for t in spec["tasks"]:
        path = OUT / f"{t['id']}.json"
        if path.exists():
            continue
        say(f, f"--- task {t['id']} ({t['kind']})")
        t_start = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if real:
            import hindsight_real as hr
            # a task may name its own seed, so that one job (one model load) can cover several seeds
            res = {"real_screen": hr.screen_task, "real_practice": hr.practice_task, "real_survival": hr.survival_task, "real_tune": hr.tune_task,
                   "real_look": hr.look_task, "real_probe": hr.probe_task}[t["kind"]](lab, f, t, CK, t.get("seed", spec["seed"]))
        else:
            for name, rel in (spec.get("load", {}) | t.get("load", {})).items():
                load_addon(name, rel)
            check_loaded(t)
            res = RUN[t["kind"]](lab, w, f, t, save_dir) | {"law": ht.TRAITS[w.law]}
        peak = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None
        write_json(path, res | {"task": t, "seed": t.get("seed", spec["seed"]), "loaded": dict(LOADED), "code": code_fingerprint(),
                                "model": ht.MODEL, "pool": os.environ.get("HINDSIGHT_POOL", "colours"),
                                "deterministic": bool(spec.get("deterministic")), "attention": spec.get("attention", "default"),
                                "memorise": "full" if MEMORISE_FULL else "half", "peak_gpu_gb": peak,
                                "seconds": round(time.time() - t_start, 1), "machine": machine_note()})
        say(f, f"task {t['id']} took {time.time() - t_start:.0f}s; peak graphics memory {peak} GB")
    say(f, f"job {spec.get('job')} done in {time.time() - hd.T0:.0f}s")


if __name__ == "__main__":
    main()
