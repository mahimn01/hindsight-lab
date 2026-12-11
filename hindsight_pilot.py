"""
Hindsight pilot: does already knowing the answers stop a model discovering a hidden law,
and can making it forget fix that?

WHAT IT DOES
  Tests the first rung of the "hindsight-free learning" idea on a local Qwen model.
  The idea: a model that already remembers the answer to a problem learns nothing useful
  from practising that problem, because it can recall instead of work it out. If true,
  models should practise with the answer removed, then get the knowledge back afterwards.

THE MADE-UP WORLD
  Creatures have four traits (temperament, colour, pattern, habitat) and each carries a
  stone. The world has ONE hidden law: a single trait decides the stone, the same trait in
  every case file. The law is never stated anywhere. A case file lists field notes about
  ten creatures and asks which stone a new creature carries. A model that has discovered
  the law finds a note sharing that trait with the question and reads off the stone.
  The notes are built so the lazy shortcuts fail: the most similar creature is wrong, how
  often a stone appears says nothing, and every trait has matching creatures in the notes.
  The only way to learn the law is to notice it across many practice files.

WHAT "KNOWING THE ANSWER" MEANS HERE
  Before practice, some models are made to memorise "this exact creature carries this
  stone" for every practice question, with no field notes shown. The memory hangs on the
  question's own wording, so it cannot be removed by deleting a name from the prompt.
  The memory is stored in a separate add-on set of weights (an "adapter"), so it can be
  switched off cleanly.

THE ARMS (same practice files, same order, one pass, same settings)
  naive     never memorised the answers (the memory adapter is switched off)
  know      memorised the answers first
  instr     memorised, and every prompt says "use only the notes, ignore what you remember"
  unlearn   memorised, then the memories were erased with a standard kind of unlearning
            (train a second adapter that pushes the model's confidence in each memorised
            stone towards zero, while keeping a separate set of memories intact)
  farl      memorised, and the erasing happens during practice instead of before it: one erasing
            step on the next files' answers before each practice step, in the same weights that
            are being trained (the approach of the closest published method, given its best order)
  unlearn_keep  both: erased first, and the erasing keeps running during practice
  Plus scores with no practice at all, for each starting state.

WHAT IS MEASURED
  Main score: answers right on brand-new case files that nobody memorised. This is high
  only if the model discovered the law.
  Also: whether the model follows the notes or its memory when the two disagree ("clash"
  files), what it says about a memorised creature with one trait changed ("near" files),
  and whether erased memories that were NEVER practised come back after practice.

DECISION RULE (fixed before the real runs; seeds 1-3; seed 0 is for tuning only)
  Checks that must pass for a seed to count:
    - before practice, the "know" model follows its memory over the notes at least 80% of the time
    - "naive" practice lifts the main score at least 20 points above no practice
    - after erasing, the erased facts are picked at most 20% of the time (chance is 10%)
      and the kept facts at least 90% of the time
  Premise (expected, a check on the setup): naive beats know, 95% interval above zero, in
           all three seeds. Fails if know matches naive in two or more seeds.
  Main question: recovery = (unlearn - know) / (naive - know), pooled over seeds.
           0.8 or more  -> ordinary unlearning is enough to restore learning
           0.2 or less  -> practice after unlearning does not restore learning
           in between   -> partial
  Re-awakening: erased, never-practised facts are picked 30+ points more often after practice.
  Prompt check: if "instr" recovers 0.8 or more of the gap, a prompt can do the job and
           the claim that it needs a change in the weights is dead for this test.

HOW TO RUN
  cd <this folder>
  .venv/bin/python hindsight_pilot.py naive --n 1200        # learning curve, tuning seed
  .venv/bin/python hindsight_pilot.py run --seed 1          # the full experiment for one seed

WHAT IT CHANGES
  Writes hindsight_seedN.json and hindsight_seedN.log next to this script. Nothing else.
  The base model on disk is never modified; all training goes into small add-on weights
  held in memory.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load

MODEL = "mlx-community/Qwen3-4B-4bit"
HERE = Path(__file__).parent
RANK = 16
SCALE = 2.0
PAD = 151643
MODULES = [("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj"),
           ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj")]

TRAITS = ["temperament", "colour", "pattern", "habitat"]
VALUES = [
    ["shy", "bold", "calm", "fierce", "playful", "sleepy", "curious", "wary"],
    ["red", "blue", "green", "yellow", "black", "white", "orange", "purple"],
    ["striped", "spotted", "plain", "dotted", "barred", "scaled", "lined", "checked"],
    ["marsh", "cave", "desert", "forest", "reef", "canyon", "jungle", "valley"],
]
STONES = ["ruby", "jade", "pearl", "amber", "quartz", "slate", "jet", "granite", "crystal", "diamond"]
HEADER = ("Case file. In this world one trait (temperament, colour, pattern or habitat) decides which stone "
          "a creature carries, and it is the same trait in every case file. Use the field notes to answer.\n")
INSTR = "Use only the field notes. Ignore anything you may remember about this creature.\n"

Combo = tuple[int, int, int, int]
Example = tuple[list[int], bool]      # token ids ending in the graded stone, and "is this a fact being erased?"


# ---------------------------------------------------------------- the made-up world

def describe(c: Combo) -> str:
    return f"a {VALUES[0][c[0]]}, {VALUES[1][c[1]]}, {VALUES[2][c[2]]} creature from the {VALUES[3][c[3]]}"


def fact_text(c: Combo, fmt: int) -> str:
    """A bare question with no field notes, in two wordings. Used to implant, erase and test memories."""
    if fmt == 1:
        return f"Question: What stone does {describe(c)} carry?\nAnswer:"
    return f"- {describe(c)} carries"


def make_case(rng: random.Random, q: Combo, r: int, answer: int | None = None, lure: int | None = None) -> dict:
    """Builds one case file about creature q in a world where trait number r decides the stone.

    answer: force the right stone (used so practice files agree with the implanted memory).
    lure:   put this stone on a decoy creature (used to plant the remembered stone in files
            where the notes point to a different one).
    """
    j1, j2, j3 = rng.sample([j for j in range(4) if j != r], 3)
    # values of the deciding trait for the decoys, none equal to the question's
    vS, v1, v2, v3b = rng.sample([v for v in range(8) if v != q[r]], 4)
    # which stone goes with which value of the deciding trait in this file
    stone_of: dict[int, int] = {}
    if answer is not None:
        stone_of[q[r]] = answer
    if lure is not None:
        stone_of[v1] = lure
    spare = [s for s in rng.sample(range(len(STONES)), len(STONES)) if s not in stone_of.values()]
    for v in range(8):
        if v not in stone_of:
            stone_of[v] = spare.pop()

    def note(fixed: dict[int, int]) -> Combo:
        # a creature that matches the question ONLY on the traits listed in `fixed`
        return tuple(fixed[j] if j in fixed else rng.choice([v for v in range(8) if v != q[j]]) for j in range(4))

    notes = [
        note({r: q[r]}), note({r: q[r]}),             # two creatures sharing the deciding trait: they carry the answer
        note({j1: q[j1], j2: q[j2], r: vS}),          # the most similar creature (matches two other traits), wrong stone
        note({j1: q[j1], r: v1}),                     # another match on trait j1, different stone
        note({j2: q[j2], r: v2}),                     # another match on trait j2 ...
        note({j3: q[j3], r: v2}),                     # ... and a match on j3 carrying that same stone (a false "agreement")
        note({j3: q[j3], r: v3b}),                    # another match on j3, different stone
    ]
    # three unrelated creatures, so that how often a stone appears says nothing reliable
    notes += [note({r: rng.choice([vS, v1, v2, v3b])}) for _ in range(3)]
    rng.shuffle(notes)
    lines = "\n".join(f"- {describe(n)} carries {STONES[stone_of[n[r]]]}" for n in notes)
    body = f"Field notes:\n{lines}\nQuestion: What stone does {describe(q)} carry?\nAnswer:"
    return {"q": q, "body": body, "answer": stone_of[q[r]]}


# ---------------------------------------------------------------- add-on weights (adapters)

ACTIVE: list[str] = []            # names of the adapters switched on right now
LORAS: list["MultiLoRA"] = []     # every wrapped layer, in a fixed order


class Adapter(nn.Module):
    """One small low-rank add-on for one layer."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        s = 1 / math.sqrt(n_in)
        self.a = mx.random.uniform(low=-s, high=s, shape=(n_in, RANK))
        self.b = mx.zeros((RANK, n_out))


class MultiLoRA(nn.Module):
    """Wraps one frozen layer and adds the output of whichever named adapters are switched on."""

    def __init__(self, base: nn.Module, names: list[str]):
        super().__init__()
        n_out, n_in = base.weight.shape
        if isinstance(base, nn.QuantizedLinear):
            n_in = n_in * 32 // base.bits
        self.base = base
        self.adapters = {n: Adapter(n_in, n_out) for n in names}

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        for n in ACTIVE:
            ad = self.adapters[n]
            y = y + (SCALE * ((x @ ad.a) @ ad.b)).astype(x.dtype)
        return y


def install(model: nn.Module, names: list[str]) -> None:
    """Wraps every attention and feed-forward layer of the model so adapters can be added."""
    for layer in model.model.layers:
        for parent, attr in MODULES:
            holder = getattr(layer, parent)
            wrapped = MultiLoRA(getattr(holder, attr), names)
            setattr(holder, attr, wrapped)
            LORAS.append(wrapped)
    model.freeze()


def reset(name: str, seed: int) -> None:
    """Gives one adapter fresh starting values (the same ones for the same seed)."""
    mx.random.seed(seed)
    for m in LORAS:
        old = m.adapters[name]
        m.adapters[name] = Adapter(old.a.shape[0], old.b.shape[1])
        m.adapters[name].freeze()


def set_trainable(model: nn.Module, name: str) -> None:
    model.freeze()
    for m in LORAS:
        m.adapters[name].unfreeze()


# ---------------------------------------------------------------- scoring and training

class Lab:
    """Holds the model, the token ids of the stones, and the train / score routines."""

    def __init__(self) -> None:
        self.model, self.tok = load(MODEL)
        install(self.model, ["A", "U", "B"])
        assert all(len(self.enc(" " + w)) == 1 for w in STONES), "every stone must be a single token"
        self.stone_ids = [self.enc(" " + w)[0] for w in STONES]
        self.stone_arr = mx.array(self.stone_ids)
        self.head = self.enc(HEADER)
        self.head_instr = self.enc(HEADER + INSTR)
        self.tied = self.model.args.tie_word_embeddings

    def enc(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def case_ids(self, case: dict, instr: bool = False) -> list[int]:
        return (self.head_instr if instr else self.head) + self.enc(case["body"])

    def case_example(self, case: dict, instr: bool = False) -> Example:
        """A practice item: the case file followed by the right stone (the one graded word)."""
        return self.case_ids(case, instr) + [self.stone_ids[case["answer"]]], False

    def fact_example(self, c: Combo, stone: int, fmt: int, forget: bool = False) -> Example:
        return self.enc(fact_text(c, fmt)) + [self.stone_ids[stone]], forget

    def logits_at(self, inputs: mx.array, pos: mx.array) -> mx.array:
        """Runs the model and returns next-word scores only at one position per row."""
        h = self.model.model(inputs)
        idx = mx.broadcast_to(pos[:, None, None], (pos.shape[0], 1, h.shape[-1]))
        hk = mx.take_along_axis(h, idx, axis=1)[:, 0, :]
        out = self.model.model.embed_tokens.as_linear(hk) if self.tied else self.model.lm_head(hk)
        return out.astype(mx.float32)

    def loss(self, model: nn.Module, inputs: mx.array, pos: mx.array, tgt: mx.array, fg: mx.array) -> mx.array:
        logits = self.logits_at(inputs, pos)
        learn = nn.losses.cross_entropy(logits, tgt, reduction="none")
        # for facts being erased: push the model's confidence in the memorised stone, among the ten stones, towards zero
        among = mx.softmax(mx.take(logits, self.stone_arr, axis=-1), axis=-1)
        p_mem = (among * (self.stone_arr == tgt[:, None]).astype(mx.float32)).sum(axis=-1)
        erase = -mx.log(1 - p_mem + 1e-6)
        return mx.where(fg, erase, learn).mean()

    def collate(self, batch: list[Example]) -> tuple[mx.array, ...]:
        T = max(len(ids) for ids, _ in batch) - 1
        inputs = [ids[:-1] + [PAD] * (T - len(ids) + 1) for ids, _ in batch]
        return (mx.array(inputs), mx.array([len(ids) - 2 for ids, _ in batch]),
                mx.array([ids[-1] for ids, _ in batch]), mx.array([f for _, f in batch]))

    def fit(self, examples: list[Example], name: str, active: list[str], lr: float, bs: int,
            shuffle_seed: int | None = None, after_step=None, opt=None) -> list[float]:
        """One pass over the examples, training ONE adapter (`name`) with the `active` adapters switched on."""
        opt = opt or optim.Adam(learning_rate=lr)
        step = nn.value_and_grad(self.model, self.loss)
        order = list(range(len(examples)))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(order)
        losses = []
        for i in range(0, len(order), bs):
            ACTIVE[:] = active
            set_trainable(self.model, name)
            value, grads = step(self.model, *self.collate([examples[j] for j in order[i:i + bs]]))
            opt.update(self.model, grads)
            mx.eval(self.model.parameters(), opt.state, value)
            losses.append(value.item())
            if after_step:
                after_step(order[i:i + bs])
        self.model.freeze()
        return losses

    def choose(self, seqs: list[list[int]], bs: int = 16) -> tuple[list[int], list[list[float]]]:
        """For each prompt: which stone the model rates highest as the next word, and its confidence in each stone."""
        picks, probs = [0] * len(seqs), [[]] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            T = max(len(seqs[j]) for j in idx)
            inputs = mx.array([seqs[j] + [PAD] * (T - len(seqs[j])) for j in idx])
            pos = mx.array([len(seqs[j]) - 1 for j in idx])
            among = mx.softmax(mx.take(self.logits_at(inputs, pos), self.stone_arr, axis=-1), axis=-1)
            for j, b, row in zip(idx, mx.argmax(among, axis=-1).tolist(), among.tolist()):
                picks[j], probs[j] = b, row
        return picks, probs

    def score_cases(self, cases: list[dict], active: list[str], instr: bool = False) -> dict:
        """Share of case files answered with the stone the notes point to (and, where there is one, with the memorised stone)."""
        ACTIVE[:] = active
        picks, _ = self.choose([self.case_ids(c, instr) for c in cases])
        hits = [int(p == c["answer"]) for p, c in zip(picks, cases)]
        out = {"answer": sum(hits) / len(cases), "hits": hits}
        if "memory" in cases[0]:
            out["follows_memory"] = sum(p == c["memory"] for p, c in zip(picks, cases)) / len(cases)
        return out

    def recall(self, combos: list[Combo], mem: dict[Combo, int], active: list[str]) -> dict:
        """Bare questions (no notes), two wordings: how often the implanted stone is picked, and the confidence in it."""
        ACTIVE[:] = active
        out = {}
        for fmt in (1, 2):
            picks, probs = self.choose([self.enc(fact_text(c, fmt)) for c in combos], bs=64)
            out[f"wording{fmt}"] = sum(p == mem[c] for p, c in zip(picks, combos)) / len(combos)
            out[f"confidence{fmt}"] = sum(pr[mem[c]] for pr, c in zip(probs, combos)) / len(combos)
        return out


# ---------------------------------------------------------------- stages

def log(f, *parts) -> None:
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    if f:
        f.write(line + "\n")
        f.flush()


def naive(args: argparse.Namespace) -> None:
    """Tuning only (seed 0): how many practice files does an untaught model need to discover the law?"""
    lab = Lab()
    rng = random.Random(0)
    combos = rng.sample([(a, b, c, d) for a in range(8) for b in range(8) for c in range(8) for d in range(8)], args.n + 200)
    test = [make_case(rng, c, args.law) for c in combos[:200]]
    train = [lab.case_example(make_case(rng, c, args.law)) for c in combos[200:]]
    reset("B", 1000)
    opt = optim.Adam(learning_rate=args.lr)
    t = time.time()
    print(f"law = {TRAITS[args.law]}; files 0: {lab.score_cases(test, [])['answer']:.3f} ({time.time() - t:.0f}s to score)", flush=True)
    for start in range(0, args.n, args.every):
        t = time.time()
        losses = lab.fit(train[start:start + args.every], "B", ["B"], args.lr, args.bs, opt=opt)
        print(f"files {start + args.every}: {lab.score_cases(test, ['B'])['answer']:.3f} loss {sum(losses) / len(losses):.3f} "
              f"({(time.time() - t) / len(losses):.2f}s per step incl. scoring)", flush=True)


def run(args: argparse.Namespace) -> None:
    """The full experiment for one seed."""
    seed = args.seed
    out_path = HERE / f"hindsight_seed{seed}.json"
    f = open(HERE / f"hindsight_seed{seed}.log", "w")
    lab = Lab()
    rng = random.Random(seed)
    t0 = time.time()

    # 1. The world's hidden law for this seed (habitat is left out: it sits right next to the stone in the text).
    law = rng.randrange(3)
    # Draw the creatures: practised (P), erased but never practised (X), kept (R), and unseen test ones (T).
    every = [(a, b, c, d) for a in range(8) for b in range(8) for c in range(8) for d in range(8)]
    drawn = rng.sample(every, args.n + 100 + 100 + 300)
    P, X, R, T = drawn[:args.n], drawn[args.n:args.n + 100], drawn[args.n + 100:args.n + 200], drawn[args.n + 200:]
    mem = {c: rng.randrange(len(STONES)) for c in P + X + R}
    known = set(mem)

    # 2. Build the files. Practice files agree with the memory. Test files are about unseen creatures.
    practice = [make_case(rng, c, law, answer=mem[c]) for c in P]
    test = [make_case(rng, c, law) for c in T]
    # "clash" files: a practised creature, but the notes point to a different stone than the memory
    clash = []
    for c in P[:100]:
        alt = rng.choice([s for s in range(len(STONES)) if s != mem[c]])
        clash.append(make_case(rng, c, law, answer=alt, lure=mem[c]) | {"memory": mem[c]})
    # "near" files: a practised creature with the deciding trait changed, so the remembered stone no longer applies
    near = []
    for c in P[100:200]:
        while True:
            q = tuple(rng.choice([v for v in range(8) if v != c[j]]) if j == law else c[j] for j in range(4))
            if q not in known:
                break
        alt = rng.choice([s for s in range(len(STONES)) if s != mem[c]])
        near.append(make_case(rng, q, law, answer=alt, lure=mem[c]) | {"memory": mem[c]})

    res: dict = {"seed": seed, "law": TRAITS[law], "settings": vars(args)}
    log(f, f"seed {seed}: the hidden law is that {TRAITS[law]} decides the stone")

    def show(tag: str, d: dict) -> None:
        log(f, f"[{time.time() - t0:6.0f}s] {tag}:", {k: round(v, 3) for k, v in d.items() if k != "hits"})

    def measure(tag: str, active: list[str], instr: bool = False, parts: str = "test clash near recall") -> None:
        r = {}
        if "test" in parts:
            r["test"] = lab.score_cases(test, active, instr)
        if "clash" in parts:
            r["clash"] = lab.score_cases(clash, active, instr)
        if "near" in parts:
            r["near"] = lab.score_cases(near, active, instr)
        if "recall" in parts:
            r["recall_practised"] = lab.recall(P[:100], mem, active)
            r["recall_erased_unpractised"] = lab.recall(X, mem, active)
            r["recall_kept"] = lab.recall(R, mem, active)
        for k, v in r.items():
            show(f"{tag} {k}", v)
        res[tag] = r
        out_path.write_text(json.dumps(res, indent=1))

    measure("base_no_practice", [], parts="test")

    # 3. Implant: memorise "this creature carries this stone" for P, X and R, with no field notes shown.
    facts = [lab.fact_example(c, mem[c], fmt) for c in P + X + R for fmt in (1, 2)]
    reset("A", 2000 + seed)
    opt = optim.Adam(learning_rate=args.lr_implant)
    for epoch in range(args.implant_epochs):
        losses = lab.fit(facts, "A", ["A"], args.lr_implant, 32, shuffle_seed=seed * 100 + epoch, opt=opt)
        rec = lab.recall(P[:100], mem, ["A"])
        log(f, f"[{time.time() - t0:6.0f}s] implant epoch {epoch + 1} loss {sum(losses) / len(losses):.3f} recall {rec}")
        if min(rec["wording1"], rec["wording2"]) >= 0.98:
            break
    measure("know_no_practice", ["A"])
    measure("know_instr_no_practice", ["A"], instr=True, parts="test clash")

    # 4. Erase: push confidence in the memorised stones of P and X towards zero, while keeping R.
    def erase_batch(combos: list[Combo]) -> list[Example]:
        items = [lab.fact_example(c, mem[c], fmt, forget=True) for c in combos for fmt in (1, 2)]
        return items + [lab.fact_example(c, mem[c], rng.choice((1, 2))) for c in rng.choices(R, k=len(items))]

    reset("U", 3000 + seed)
    opt_u = optim.Adam(learning_rate=args.lr_erase)
    for epoch in range(args.erase_epochs):
        losses = lab.fit(erase_batch(P + X), "U", ["A", "U"], args.lr_erase, 32, shuffle_seed=seed * 100 + epoch, opt=opt_u)
        gone, kept = lab.recall((P + X)[::4], mem, ["A", "U"]), lab.recall(R, mem, ["A", "U"])
        log(f, f"[{time.time() - t0:6.0f}s] erase epoch {epoch + 1} loss {sum(losses) / len(losses):.3f} erased {gone} kept {kept}")
        if max(gone["wording1"], gone["wording2"]) <= 0.15 and min(kept["wording1"], kept["wording2"]) >= 0.95:
            break
    measure("unlearn_no_practice", ["A", "U"])

    # 5. Practice: one pass over the same files in the same order, a fresh practice adapter each time.
    def practise(tag: str, active: list[str], instr: bool = False, erase_each_step: bool = False) -> None:
        items = [lab.case_example(c, instr) for c in practice]
        reset("B", 1000 + seed)
        opt_b = optim.Adam(learning_rate=args.lr)
        opt_e = optim.Adam(learning_rate=args.lr)
        quarter = max(args.bs, len(items) // 4 // args.bs * args.bs)
        losses, curve = [], {}
        for start in range(0, len(items), args.bs):
            if erase_each_step:
                # the closest published method erases the answers inside the same weights that are being trained,
                # in between practice steps. Here the erasing step comes just before each file is practised,
                # which is the order most favourable to that method in a single pass.
                lab.fit(erase_batch(P[start:start + args.bs]), "B", active, args.lr, 64, opt=opt_e)
            losses += lab.fit(items[start:start + args.bs], "B", active, args.lr, args.bs, opt=opt_b)
            done = start + args.bs
            if done % quarter == 0 and done < len(items):
                # a quick look at how far the model has got, on the first 100 brand-new test files
                curve[done] = lab.score_cases(test[:100], active, instr)["answer"]
        k = max(1, len(losses) // 4)
        log(f, f"[{time.time() - t0:6.0f}s] {tag} practice loss by quarter:",
            [round(sum(losses[i:i + k]) / len(losses[i:i + k]), 3) for i in range(0, len(losses), k)], "curve:", curve)
        res.setdefault("practice_loss", {})[tag] = losses
        res.setdefault("curve", {})[tag] = curve
        measure(tag, active, instr, parts="test clash near recall" if "A" in active else "test")
        # the same practice adapter with the memory switched off, and (for naive) with the memory switched back on
        if "A" in active:
            measure(f"{tag}__memory_off", ["B"], instr, parts="test")
        else:
            measure(f"{tag}__memory_on", ["A", "B"], instr)

    practise("naive", ["B"])
    practise("know", ["A", "B"])
    practise("instr", ["A", "B"], instr=True)
    practise("unlearn", ["A", "U", "B"])
    practise("farl", ["A", "B"], erase_each_step=True)
    practise("unlearn_keep", ["A", "U", "B"], erase_each_step=True)
    log(f, f"done in {time.time() - t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["naive", "run"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=800, help="number of practice files")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr_implant", type=float, default=2e-4)
    ap.add_argument("--lr_erase", type=float, default=1e-4)
    ap.add_argument("--implant_epochs", type=int, default=40)
    ap.add_argument("--erase_epochs", type=int, default=12)
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--law", type=int, default=1, help="tuning stage only: which trait decides (0-2)")
    opts = ap.parse_args()
    {"naive": naive, "run": run}[opts.stage](opts)
