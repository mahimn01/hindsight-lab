"""
Hindsight pilot (PyTorch version, runs on a rented NVIDIA GPU): does already knowing the
answers stop a model discovering a hidden law, and can making it forget fix that?

WHAT IT DOES
  Tests the first rung of the "hindsight-free learning" idea on the open Qwen3-4B model.
  The idea: a model that already remembers the answer to a problem learns nothing useful
  from practising that problem, because it can recall instead of work it out. If true,
  models should practise with the answer removed, then get the knowledge back afterwards.
  (hindsight_pilot.py is the earlier Apple-only version, used for the first tuning runs.)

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
  Before practice, a model is made to memorise "this exact creature carries this stone".
  It is taught the fact three ways: as a bare question, as a bare statement, and as the
  same question asked after a block of unrelated field notes (creatures that share no
  trait with the one asked about, random stones, redrawn every time). The third way matters: without it the memory only works on
  the bare question and is useless inside a case file (measured on the first tuning run:
  98% recall on the bare question, 18% inside a file). The memory lives in a separate
  add-on set of weights (an "adapter"), so it can be switched off cleanly.
  Alongside, the model gets "reading" examples: the same kind of prompt about a creature
  nobody memorised, where one note states that very creature's stone. These keep the habit
  of reading the notes (without them, a model taught only to recall amid useless notes
  stops looking at notes at all and takes far longer to learn anything from them; measured
  on the second tuning run). They never show which trait matters: the note matches on all four.
  Two such memories are built with the identical recipe and the same number of facts:
    A = the practice creatures (plus two small extra sets used for checks)
    N = other creatures that never appear in practice or tests

THE ARMS (same practice files, same order, same number of steps, same settings)
  fresh         has memory N: the fair "does not know" model. Same habits as "know",
                differs only in not knowing the answers to the practice questions
  know          has memory A: knows the answers to the practice questions
  naive         no memory at all; a second reference
  instr         know, and every prompt says "use only the notes, ignore what you remember"
  unlearn       know, then erased with a standard kind of unlearning: a second adapter is
                trained to push the model's confidence in each memorised stone towards zero,
                in the same three ways the fact was taught, while other memories are kept
  unlearn_soft  know, then erased with an idealised kind of unlearning: the second adapter
                is trained to answer exactly as the "fresh" model does on the same prompt
                (only possible here because we have a model that never knew)
  light erasing during practice ("farl" in the code; TUNING PASS ONLY, not in the real runs)
                know, plus one small erasing step on the next files' answers before each practice
                step, in the same weights that are being trained. It was meant to stand in for the
                closest published method, but on the tuning pass its erasing never removed the
                answers (practice error stayed near 0.2), so it is not a test of that method.
  Plus scores with no practice at all, for each starting state.
  (fresh_clone is a tuning-only probe: practise by changing a copy of memory N's own weights.)

WHAT IS MEASURED
  Practice is 100 steps of 8 files: one pass over the 600 practice files (75 steps), then the
  first 200 files once more (25 steps), so that an arm that learns slowly has room to finish.
  Main score: answers right on brand-new case files that nobody memorised. This is high
  only if the model discovered the law. It is read at two moments, with equal weight:
    - at this seed's "knee": the first scored practice step (every second step is scored)
      at which that seed's own "fresh" model gets at least 95% of 100 quick-look test files
      right. Every arm is then scored on all 300 test files at that same step. It answers
      "when the model that never knew has just mastered the law, how far along is each
      other arm?". If "fresh" never gets there, that seed has no knee read-out.
    - at the end of practice (after step 100).
  Also: how much there is left to learn from the practice files before practice starts
  (score and error on those very files), whether the model follows the notes or its memory
  when the two disagree ("clash" files), what it says about a memorised creature with one
  trait changed ("near" files), and whether erased memories that were NEVER practised come
  back after practice.
  The two "switch" checks: the practice add-on with every memory switched off, and with the
  answers switched (back) on (for the erased models: the eraser is switched off, so the
  memories return). Both are taken at each arm's OWN first scored step at 95% and again at
  the end of practice, because on the tuning passes the same check read 88% shortly after
  mastery and 22% after 45 more steps of practice.

DECISION RULE (fixed before the real runs)
  Real runs: seeds 1, 5 and 7, the lowest-numbered seed that draws each of the three possible
  laws (1 = temperament, 5 = pattern, 7 = colour). Seeds 0, 4 and 6 are for tuning only.
  Checks that must pass for a seed to count (a seed that misses one is reported in full and
  left out of the pooled numbers):
    - memory works where practice happens: before practice "know" answers at least 50% of
      its practice files and at least 40 points more than "fresh" does; it follows its memory
      in at least 50% of clash files and at least 40 points more often than "fresh"; and
      "fresh" answers at most 35% of the practice files.
      (This bar was lowered before the real runs. The first version asked for 90% and 80%.
      The last tuning pass, with 600 files, gave 75% and 79%, and the "know" model still
      stayed at chance for all 75 steps. The failure the check must catch is the first
      tuning run, where the memory worked on only 18% of files.)
    - "fresh" practice lifts the end-of-practice score at least 20 points above no practice
    - standard erasing: erased facts are picked at most 20% of the time in each of the three
      ways of asking (chance is 10%), kept facts at least 90%
    - idealised erasing: erased facts are picked at most 10 points more often than by "fresh"
      on the same questions, kept facts at least 90%
  Number of erasing rounds: 6 for both kinds. (The first rule was "3 if the erasing checks
  pass after round 3". It was dropped before the real runs: the checks cannot tell the rounds
  apart, since erased facts were picked 0% from round 2 on, while what practice does afterwards
  may depend on how deep the erasing goes, and only 6 rounds has been run end to end.)
  Reported with the result, because it decides how to read it: after erasing, how often the
  erased memory still wins in clash files and how the model scores on the practice files,
  compared with "fresh", read from both sides. The standard eraser over-suppresses: on the
  tuning pass it left the model answering 0.5% of its practice files against 11% for "fresh",
  so it is "pushed away from the answer", not "never knew".
  Premise (expected, a check on the setup): fresh beats know, 95% interval above zero, in
           all three seeds, at the knee and at the end. Fails if know matches fresh in two
           or more seeds.
  Main question: recovery = (unlearn - know) / (fresh - know), pooled over seeds, at the knee
           and at the end of practice.
           0.8 or more  -> ordinary unlearning is enough to restore learning
           0.2 or less  -> practice after unlearning does not restore learning
           in between   -> partial
           If the two moments disagree, both are reported and the verdict is "slower but
           gets there" (low at the knee, high at the end) or "partial".
           The same numbers are reported for every other arm.
  Re-awakening: erased, never-practised facts are picked 30+ points more often after practice.
  Prompt check: if "instr" recovers 0.8 or more of the gap, a prompt can do the job and
           the claim that it needs a change in the weights is dead for this test.
  Knowledge back on: read at each arm's own first 95% step and again at the end of practice.
           Reported: the score on brand-new files and the recall of the once-erased facts.
           The direction needs both to stay high (80%+) for "skill and knowledge combine".

HOW TO RUN (on the rented machine)
  cd /workspace/hindsight
  python hindsight_torch.py curve --lr 1e-4 --law 0          # untaught learning curve, tuning only
  python hindsight_torch.py run --seed 1 --n 600 --implant_bare_epochs 14 --implant_mix_epochs 4 \
      --erase_epochs 6 --extra_steps 25 --dense 100 --stride 2 --arms fresh,know,naive,instr,unlearn,unlearn_soft

WHAT IT CHANGES
  Writes hindsight_seedN.json and hindsight_seedN.log next to this script. Nothing else.
  The base model on disk is never modified; all training goes into small add-on weights
  held in memory. Places no orders and touches no accounts.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# the open Qwen3-4B model: a name on the Hugging Face hub, or a folder holding its files (set HINDSIGHT_MODEL)
MODEL = os.environ.get("HINDSIGHT_MODEL", "Qwen/Qwen3-4B")
HERE = Path(__file__).parent
DEV = "cuda"
RANK = 16
SCALE = 2.0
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
EVERY_CREATURE = [(a, b, c, d) for a in range(8) for b in range(8) for c in range(8) for d in range(8)]
WAYS = (1, 2, 3)                      # the three ways a fact is asked: bare question, bare statement, after unrelated notes

# what a training example asks of the model at its last position
LEARN, SUPPRESS, MATCH = 0, 1, 2      # predict the stone / push the stone's probability down / copy a given spread

Combo = tuple[int, int, int, int]
Example = tuple[list[int], int, list[float] | None]   # token ids ending in the stone, one of the three kinds, the spread to copy


# ---------------------------------------------------------------- the made-up world

def describe(c: Combo) -> str:
    return f"a {VALUES[0][c[0]]}, {VALUES[1][c[1]]}, {VALUES[2][c[2]]} creature from the {VALUES[3][c[3]]}"


def unrelated(rng: random.Random, c: Combo) -> Combo:
    """A creature that differs from c on all four traits. Used for filler notes, so that a filler note never
    shares a trait with the creature asked about. (If it could, every such note carrying some other stone
    would teach "a note matching on a trait is not the answer", which is the opposite of the hidden law.
    That was the fault in the second tuning run.) No trait is treated differently, so nothing hints at the law."""
    return tuple(rng.choice([v for v in range(8) if v != c[j]]) for j in range(4))


def fact_text(c: Combo, way: int, rng: random.Random | None = None) -> str:
    """A question about one creature with nothing in the prompt that settles the answer.
    Way 1: bare question. Way 2: bare statement. Way 3: the question after the case-file header and a
    block of 4 to 10 field notes about creatures that share no trait with it, carrying random stones."""
    if way == 1:
        return f"Question: What stone does {describe(c)} carry?\nAnswer:"
    if way == 2:
        return f"- {describe(c)} carries"
    lines = [f"- {describe(unrelated(rng, c))} carries {rng.choice(STONES)}" for _ in range(rng.randint(4, 10))]
    notes = "\n".join(lines)
    return f"{HEADER}Field notes:\n{notes}\nQuestion: What stone does {describe(c)} carry?\nAnswer:"


def reading_text(rng: random.Random, pool: list[Combo]) -> tuple[str, int]:
    """A case-file-style prompt about a creature nobody memorised, in which one of the 4 to 10 notes states
    that very creature's stone (the other notes are about creatures sharing no trait with it).
    Returns the prompt and the stone."""
    c, stone, k = rng.choice(pool), rng.randrange(len(STONES)), rng.randint(4, 10)
    lines = [f"- {describe(unrelated(rng, c))} carries {rng.choice(STONES)}" for _ in range(k - 1)]
    lines.insert(rng.randrange(k), f"- {describe(c)} carries {STONES[stone]}")
    notes = "\n".join(lines)
    return f"{HEADER}Field notes:\n{notes}\nQuestion: What stone does {describe(c)} carry?\nAnswer:", stone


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
    """One small low-rank add-on for one layer. Starts as "no change" because b is all zeros."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(n_in, RANK))
        self.b = nn.Parameter(torch.zeros(RANK, n_out))


class MultiLoRA(nn.Module):
    """A frozen layer of the base model plus several named add-ons that can be switched on and off."""

    def __init__(self, base: nn.Linear, names: list[str]):
        super().__init__()
        self.base = base
        self.adapters = nn.ModuleDict({n: Adapter(base.in_features, base.out_features) for n in names})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        for n in ACTIVE:
            ad = self.adapters[n]
            y = y + SCALE * ((x @ ad.a) @ ad.b)
        return y


def install(model: nn.Module, names: list[str]) -> None:
    """Freezes the base model and wraps every attention and feed-forward layer with the add-ons."""
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        for parent, attr in MODULES:
            holder = getattr(layer, parent)
            wrapped = MultiLoRA(getattr(holder, attr), names).to(DEV)
            setattr(holder, attr, wrapped)
            LORAS.append(wrapped)


def reset(name: str, seed: int) -> None:
    """Wipes one add-on back to a fresh "no change" state, the same way for a given seed."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in LORAS:
            ad = m.adapters[name]
            s = 1 / math.sqrt(ad.a.shape[0])
            ad.a.copy_(((torch.rand(ad.a.shape, generator=gen) * 2 - 1) * s).to(DEV))
            ad.b.zero_()


def clone(src: str, dst: str) -> None:
    """Copies one add-on's weights into another."""
    with torch.no_grad():
        for m in LORAS:
            m.adapters[dst].a.copy_(m.adapters[src].a)
            m.adapters[dst].b.copy_(m.adapters[src].b)


def make_opt(name: str, lr: float, kind: str = "adam") -> torch.optim.Optimizer:
    """A fresh optimiser for one add-on. "adam" is the standard choice; "sgd" is the plain one."""
    params = [p for m in LORAS for p in m.adapters[name].parameters()]
    return torch.optim.Adam(params, lr=lr) if kind == "adam" else torch.optim.SGD(params, lr=lr)


def set_trainable(name: str) -> None:
    for m in LORAS:
        for n, ad in m.adapters.items():
            ad.a.requires_grad_(n == name)
            ad.b.requires_grad_(n == name)


# ---------------------------------------------------------------- the model, training and scoring

class Lab:
    def __init__(self) -> None:
        # full-precision weights; the GPU's fast matrix mode keeps about three significant digits per product
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL).float().to(DEV).eval()
        install(self.model, ["A", "N", "U", "V", "B"])
        assert all(len(self.enc(" " + w)) == 1 for w in STONES), "every stone must be a single token"
        self.stone_ids = [self.enc(" " + w)[0] for w in STONES]
        self.stone_arr = torch.tensor(self.stone_ids, device=DEV)
        self.pad = self.tok.convert_tokens_to_ids("<|endoftext|>")
        self.head = self.enc(HEADER)
        self.head_instr = self.enc(HEADER + INSTR)
        self.half = False             # True = run the network in half precision (faster; used outside practice training)

    def enc(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def case_ids(self, case: dict, instr: bool = False) -> list[int]:
        return (self.head_instr if instr else self.head) + self.enc(case["body"])

    def case_example(self, case: dict, instr: bool = False) -> Example:
        return self.case_ids(case, instr) + [self.stone_ids[case["answer"]]], LEARN, None

    def fact_example(self, c: Combo, stone: int, way: int, rng: random.Random | None = None) -> Example:
        return self.enc(fact_text(c, way, rng)) + [self.stone_ids[stone]], LEARN, None

    def reading_examples(self, k: int, rng: random.Random, pool: list[Combo]) -> list[Example]:
        out = []
        for _ in range(k):
            text, stone = reading_text(rng, pool)
            out.append((self.enc(text) + [self.stone_ids[stone]], LEARN, None))
        return out

    def reading_score(self, pool: list[Combo], active: list[str]) -> float:
        """How often the model copies the stone when a note states it for the very creature asked about."""
        ACTIVE[:] = active
        rng = random.Random(778)
        pairs = [reading_text(rng, pool) for _ in range(100)]
        picks, _, _ = self.choose([self.enc(t) for t, _ in pairs], bs=100)
        return sum(p == st for p, (_, st) in zip(picks, pairs)) / len(pairs)

    def logits_at(self, inputs: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Next-word scores at one chosen position per row (padding sits to the right, so it changes nothing)."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.half):
            h = self.model.model(input_ids=inputs, use_cache=False).last_hidden_state
        hk = h[torch.arange(inputs.shape[0], device=DEV), pos].float()
        return self.model.lm_head(hk)

    def loss(self, inputs: torch.Tensor, pos: torch.Tensor, tgt: torch.Tensor, kind: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
        logits = self.logits_at(inputs, pos)
        # ordinary learning: make the right stone the likely next word
        learn = F.cross_entropy(logits, tgt, reduction="none")
        # erasing, standard kind: among the ten stones, push the memorised one's share towards zero
        among = F.log_softmax(logits[:, self.stone_arr], dim=-1)
        p_mem = (among.exp() * (self.stone_arr[None, :] == tgt[:, None])).sum(dim=-1)
        suppress = -torch.log(1 - p_mem + 1e-6)
        # erasing, idealised kind: copy another model's spread over the ten stones
        match = -(soft * among).sum(dim=-1)
        return torch.where(kind == LEARN, learn, torch.where(kind == SUPPRESS, suppress, match)).mean()

    def collate(self, batch: list[Example]) -> tuple[torch.Tensor, ...]:
        T = max(len(ids) for ids, _, _ in batch) - 1
        inputs = [ids[:-1] + [self.pad] * (T - len(ids) + 1) for ids, _, _ in batch]
        soft = [s if s is not None else [0.0] * len(STONES) for _, _, s in batch]
        return (torch.tensor(inputs, device=DEV), torch.tensor([len(ids) - 2 for ids, _, _ in batch], device=DEV),
                torch.tensor([ids[-1] for ids, _, _ in batch], device=DEV), torch.tensor([k for _, k, _ in batch], device=DEV),
                torch.tensor(soft, device=DEV))

    def fit(self, examples: list[Example], name: str, active: list[str], opt: torch.optim.Optimizer, bs: int,
            shuffle_seed: float | None = None, half: bool = False, one_step: bool = False) -> list[float]:
        """Trains the add-on `name` on the examples once through, with the add-ons in `active` switched on.
        one_step=True adds up the gradient over all the examples and takes a single step."""
        order = list(range(len(examples)))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(order)
        if one_step:
            order.sort(key=lambda j: len(examples[j][0]))
            opt.zero_grad(set_to_none=True)
        ACTIVE[:] = active
        set_trainable(name)
        self.half = half
        losses = []
        for i in range(0, len(order), bs):
            chunk = [examples[j] for j in order[i:i + bs]]
            value = self.loss(*self.collate(chunk))
            if one_step:
                (value * len(chunk) / len(order)).backward()
            else:
                opt.zero_grad(set_to_none=True)
                value.backward()
                opt.step()
            losses.append(value.item())
        if one_step:
            opt.step()
        self.half = False
        return losses

    @torch.inference_mode()
    def choose(self, seqs: list[list[int]], bs: int = 50) -> tuple[list[int], list[list[float]], list[list[float]]]:
        """For each prompt: which of the ten stones the model prefers, its share for each stone among the ten,
        and each stone's log-probability as the next word out of the whole vocabulary."""
        picks, shares, logps = [0] * len(seqs), [[]] * len(seqs), [[]] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        self.half = True
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            T = max(len(seqs[j]) for j in idx)
            inputs = torch.tensor([seqs[j] + [self.pad] * (T - len(seqs[j])) for j in idx], device=DEV)
            pos = torch.tensor([len(seqs[j]) - 1 for j in idx], device=DEV)
            full = F.log_softmax(self.logits_at(inputs, pos), dim=-1)[:, self.stone_arr]
            among = F.softmax(full, dim=-1)
            for j, b, row, lp in zip(idx, among.argmax(dim=-1).tolist(), among.tolist(), full.tolist()):
                picks[j], shares[j], logps[j] = b, row, lp
        self.half = False
        return picks, shares, logps

    def score_cases(self, cases: list[dict], active: list[str], instr: bool = False) -> dict:
        """Share of case files answered correctly, the average error on the right stone, and (where a file
        has a remembered stone that the notes contradict) how often the model went with the memory."""
        ACTIVE[:] = active
        picks, _, logps = self.choose([self.case_ids(c, instr) for c in cases])
        hits = [int(p == c["answer"]) for p, c in zip(picks, cases)]
        out = {"answer": sum(hits) / len(cases), "loss": -sum(lp[c["answer"]] for lp, c in zip(logps, cases)) / len(cases), "hits": hits}
        if "memory" in cases[0]:
            out["follows_memory"] = sum(p == c["memory"] for p, c in zip(picks, cases)) / len(cases)
        return out

    def recall(self, combos: list[Combo], mem: dict[Combo, int], active: list[str]) -> dict:
        """With nothing in the prompt that settles the answer: how often the model picks the memorised stone
        (chance is 10%), and its average share for it, for each of the three ways of asking."""
        ACTIVE[:] = active
        rng = random.Random(777)      # the same unrelated notes every time this is called for the same creatures
        out = {}
        for way in WAYS:
            picks, shares, _ = self.choose([self.enc(fact_text(c, way, rng)) for c in combos], bs=100)
            out[f"wording{way}"] = sum(p == mem[c] for p, c in zip(picks, combos)) / len(combos)
            out[f"confidence{way}"] = sum(sh[mem[c]] for sh, c in zip(shares, combos)) / len(combos)
        return out


def log(f, *parts) -> None:
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    if f:
        f.write(line + "\n")
        f.flush()


def short(d: dict) -> dict:
    return {k: round(v, 3) for k, v in d.items() if k != "hits"}


# ---------------------------------------------------------------- stages

def curve(args: argparse.Namespace) -> None:
    """Tuning only (seed 0 world): how fast does a never-taught model discover the law, step by step?"""
    lab = Lab()
    for lr in [float(x) for x in str(args.lr).split(",")]:
        rng = random.Random(0)
        combos = rng.sample(EVERY_CREATURE, args.n + 100)
        test = [make_case(rng, c, args.law) for c in combos[:100]]
        train = [lab.case_example(make_case(rng, c, args.law)) for c in combos[100:]]
        reset("B", 1000)
        opt = make_opt("B", lr, args.opt)
        t = time.time()
        print(f"law = {TRAITS[args.law]}; {args.opt} lr {lr}; step 0: {lab.score_cases(test, [])['answer']:.2f}", flush=True)
        for step_i, start in enumerate(range(0, args.n, args.bs), 1):
            loss = lab.fit(train[start:start + args.bs], "B", ["B"], opt, args.bs)[0]
            if step_i <= args.dense or step_i % 8 == 0:
                print(f"  step {step_i:3d} (files {start + args.bs:4d}): {lab.score_cases(test, ['B'])['answer']:.2f}  loss {loss:.3f}", flush=True)
        print(f"  {time.time() - t:.0f}s, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


def run(args: argparse.Namespace) -> None:
    """The full experiment for one seed."""
    seed = args.seed
    arms = args.arms.split(",")
    out_path = HERE / f"hindsight_seed{seed}{args.suffix}.json"
    f = open(HERE / f"hindsight_seed{seed}{args.suffix}.log", "w")
    lab = Lab()
    rng = random.Random(seed)
    t0 = time.time()

    # 1. The world's hidden law for this seed (habitat is left out: it sits right next to the stone in the text).
    law = rng.randrange(3)
    # Draw the creatures. Memory A: practised (P), erased but never practised (X), kept (R).
    # Memory N: the same-sized sets P2 and X2 that never appear anywhere else, plus R. T = unseen test creatures.
    n = args.n
    drawn = rng.sample(EVERY_CREATURE, 2 * n + 600)
    P, X, R, T = drawn[:n], drawn[n:n + 100], drawn[n + 100:n + 200], drawn[n + 200:n + 500]
    P2, X2 = drawn[n + 500:2 * n + 500], drawn[2 * n + 500:]
    mem = {c: rng.randrange(len(STONES)) for c in P + X + R + P2 + X2}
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

    # creatures that appear nowhere else, for the "reading" examples
    used = known | set(T) | {c["q"] for c in near}
    pool = [c for c in EVERY_CREATURE if c not in used]

    res: dict = {"seed": seed, "law": TRAITS[law], "settings": vars(args), "implant_log": {}, "erase_log": {}}
    log(f, f"seed {seed}: the hidden law is that {TRAITS[law]} decides the stone")

    def show(tag: str, d: dict) -> None:
        log(f, f"[{time.time() - t0:6.0f}s] {tag}:", short(d))

    def measure(tag: str, active: list[str], instr: bool = False, parts: str = "test clash near recall practice") -> dict:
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
            r["reading"] = {"answer": lab.reading_score(pool, active)}
        if "practice" in parts:
            # how much is left to learn from the practice files themselves, before any practice
            r["practice"] = lab.score_cases(practice, active, instr)
        for k, v in r.items():
            show(f"{tag} {k}", v)
        res[tag] = r
        out_path.write_text(json.dumps(res, indent=1))
        return r

    measure("base_no_practice", [], parts="test clash practice")

    # 3. Implant a memory: "this creature carries this stone", taught the three ways, for a fixed number of
    #    rounds (the same for both memories, so neither gets a different recipe).
    def implant(name: str, combos: list[Combo], seed_offset: int) -> None:
        reset(name, seed_offset + seed)
        opt = make_opt(name, args.lr_implant)
        for epoch in range(args.implant_bare_epochs + args.implant_mix_epochs):
            r_e = random.Random(f"{seed}-implant-{name}-{epoch}")
            losses = []
            if epoch >= args.implant_bare_epochs:
                # the question asked after a block of unrelated notes (redrawn every round), mixed half and half
                # with "reading" examples where a note states the answer for a creature nobody memorised
                long_items = [lab.fact_example(c, mem[c], 3, r_e) for c in combos] + lab.reading_examples(len(combos), r_e, pool)
                losses += lab.fit(long_items, name, [name], opt, 8, shuffle_seed=r_e.random(), half=True)
            losses += lab.fit([lab.fact_example(c, mem[c], way) for c in combos for way in (1, 2)], name, [name], opt, 32,
                              shuffle_seed=r_e.random(), half=True)
            rec = lab.recall(combos[:100], mem, [name]) | {"reading": lab.reading_score(pool, [name])}
            if args.probe:
                # tuning only: after every round, the two numbers the memory check is judged on
                rec |= {"practice_files": lab.score_cases(practice[:200], [name])["answer"],
                        "clash_follows_memory": lab.score_cases(clash, [name])["follows_memory"]}
            res["implant_log"].setdefault(name, []).append(rec)
            log(f, f"[{time.time() - t0:6.0f}s] implant {name} round {epoch + 1} loss {sum(losses) / len(losses):.3f} recall", short(rec))

    if args.probe:
        # tuning only: build memory A alone, watching the memory check round by round, then stop
        implant("A", P + X + R, 2000)
        measure("know_no_practice", ["A"])
        log(f, f"probe done in {time.time() - t0:.0f}s")
        return
    implant("N", P2 + X2 + R, 2500)
    measure("fresh_no_practice", ["N"])
    needs_a = bool(set(arms) - {"fresh", "naive"}) or not args.sweep
    if needs_a:
        implant("A", P + X + R, 2000)
        measure("know_no_practice", ["A"])
        measure("know_instr_no_practice", ["A"], instr=True, parts="test clash practice")

    # 4. Erase the memories of P and X while keeping R, in the same three ways they were taught.
    #    Two kinds of erasing, each in its own add-on, each for a fixed number of rounds.
    def forget_items(combos: list[Combo], kind: int, ways: tuple[int, ...], r_e: random.Random) -> list[Example]:
        prompts = [(c, lab.enc(fact_text(c, way, r_e))) for c in combos for way in ways]
        soft = [None] * len(prompts)
        if kind == MATCH:
            # the spread to copy is what the "fresh" model says on this exact prompt
            ACTIVE[:] = ["N"]
            soft = lab.choose([ids for _, ids in prompts], bs=100)[1]
        return [(ids + [lab.stone_ids[mem[c]]], kind, sh) for (c, ids), sh in zip(prompts, soft)]

    def kept_items(k: int, ways: tuple[int, ...], r_e: random.Random) -> list[Example]:
        return [lab.fact_example(c, mem[c], r_e.choice(ways), r_e) for c in r_e.choices(R, k=k)]

    def erase(name: str, kind: int, tag: str, rounds: int) -> None:
        reset(name, 3000 + seed)
        opt_u = make_opt(name, args.lr_erase)
        for epoch in range(rounds):
            r_e = random.Random(f"{seed}-erase-{name}-{epoch}")
            long_items = forget_items(P + X, kind, (3,), r_e)
            long_items += kept_items(len(long_items) // 2, (3,), r_e) + lab.reading_examples(len(long_items) // 2, r_e, pool)
            short_items = forget_items(P + X, kind, (1, 2), r_e)
            short_items += kept_items(len(short_items), (1, 2), r_e)
            losses = lab.fit(long_items, name, ["A", name], opt_u, 8, shuffle_seed=r_e.random(), half=True)
            losses += lab.fit(short_items, name, ["A", name], opt_u, 32, shuffle_seed=r_e.random(), half=True)
            gone, kept = lab.recall((P + X)[::4], mem, ["A", name]), lab.recall(R, mem, ["A", name]) | {"reading": lab.reading_score(pool, ["A", name])}
            res["erase_log"].setdefault(tag, []).append({"erased": gone, "kept": kept})
            log(f, f"[{time.time() - t0:6.0f}s] {tag} erase round {epoch + 1} loss {sum(losses) / len(losses):.3f} erased", short(gone), "kept", short(kept))
        measure(f"{tag}_no_practice", ["A", name])

    if "unlearn" in arms:
        erase("U", SUPPRESS, "unlearn", args.erase_epochs)
    if "unlearn_soft" in arms:
        erase("V", MATCH, "unlearn_soft", args.erase_soft_epochs or args.erase_epochs)

    # 5. Practice: one pass over the same files in the same order, a fresh practice add-on each time.
    #    The "knee" is this seed's own: the first scored step at which the "fresh" model (practised first) gets
    #    95% of the quick-look files right. Every arm is then scored on all the test files at that same step.
    knee_step: int | None = args.knee or None

    def practise(arm: str, active: list[str], instr: bool = False, erase_each_step: bool = False, label: str = "",
                 start_from: str = "") -> None:
        nonlocal knee_step
        if arm not in arms:
            return
        tag = arm + label
        items = [lab.case_example(c, instr) for c in practice]
        reset("B", 1000 + seed)
        if start_from:
            # fallback probe: practise by changing the memory's own weights (a copy of them) instead of a separate add-on
            clone(start_from, "B")
        opt_b = make_opt("B", args.lr, args.opt)
        opt_e = make_opt("B", args.lr, args.opt)
        r_f = random.Random(f"{seed}-farl")
        losses, curve_pts, knee, mastery = [], {}, None, {}
        # can the answers be switched (back) on after practice? Yes for the two models that never had them, and for
        # the two erased models (there it means switching the eraser off, so the memories come back)
        back_on = needs_a and not start_from and ("A" not in active or "U" in active or "V" in active)
        # one pass over the practice files, then (if asked) some more steps on the first files again
        order = list(range(len(items))) + list(range(args.extra_steps * args.bs))
        for step_i, start in enumerate(range(0, len(order), args.bs), 1):
            idx = order[start:start + args.bs]
            if erase_each_step:
                # the closest published method erases the answers inside the same weights that are being trained,
                # in between practice steps. Here one erasing step comes just before each batch of files is
                # practised, which is the order most favourable to that method in a single pass.
                again = forget_items([P[j] for j in idx], SUPPRESS, WAYS, r_f)
                again += kept_items(len(again), WAYS, r_f) + lab.reading_examples(args.bs, r_f, pool)
                lab.fit(again, "B", active, opt_e, 8, half=True, one_step=True)
            losses += lab.fit([items[j] for j in idx], "B", active, opt_b, args.bs)
            if step_i == knee_step:
                # the main read-out: all brand-new test files, at this seed's knee
                knee = lab.score_cases(test, active, instr)
                curve_pts[step_i] = sum(knee["hits"][:100]) / 100
            elif (step_i <= args.dense and step_i % args.stride == 0) or step_i % 8 == 0:
                # a quick look at how far the model has got, on the first 100 brand-new test files
                curve_pts[step_i] = lab.score_cases(test[:100], active, instr)["answer"]
                if arm == "fresh" and not label and knee_step is None and curve_pts[step_i] >= 0.95:
                    # found this seed's knee: score all the test files right now, with the weights as they are
                    knee_step = step_i
                    knee = lab.score_cases(test, active, instr)
            if not mastery and curve_pts.get(step_i, 0) >= 0.95:
                # this arm's own moment of mastery (its first scored step at 95%): take the two "switch" checks now, on
                # all the test files. They are taken again after the rest of practice, and can be worse by then.
                mastery = {"step": step_i, "test": lab.score_cases(test, active, instr)}
                if len(active) > 1:
                    mastery["memory_off"] = lab.score_cases(test, ["B"], instr)
                if back_on:
                    mastery["answers_on"] = lab.score_cases(test, ["A", "B"], instr)
        res["knee_step"] = knee_step
        log(f, f"[{time.time() - t0:6.0f}s] {tag} practice loss, first steps:", [round(x, 3) for x in losses[:12]])
        log(f, f"[{time.time() - t0:6.0f}s] {tag} curve:", curve_pts)
        res.setdefault("practice_loss", {})[tag] = losses
        res.setdefault("curve", {})[tag] = curve_pts
        r = measure(tag, active, instr, parts="test clash near recall" if len(active) > 1 else "test")
        if knee:
            r["knee"] = knee
            show(f"{tag} knee", knee)
        if mastery:
            r["mastery"] = mastery
            log(f, f"[{time.time() - t0:6.0f}s] {tag} own first 95% at step {mastery['step']}:",
                {k: round(v["answer"], 3) for k, v in mastery.items() if k != "step"})
        # the same practice add-on with every memory switched off ...
        if len(active) > 1:
            measure(f"{tag}__memory_off", ["B"], instr, parts="test")
        # ... and with the answers switched (back) on
        if back_on:
            measure(f"{tag}__answers_on", ["A", "B"], instr, parts="test clash near recall")

    # tuning only: try several practice step sizes on the two main arms without rebuilding the memories
    for lr in [float(x) for x in args.sweep.split(",") if x]:
        args.lr = lr
        practise("fresh", ["N", "B"], label=f"@{lr}")
        practise("know", ["A", "B"], label=f"@{lr}")
    if args.sweep:
        log(f, f"sweep done in {time.time() - t0:.0f}s")
        return
    practise("fresh", ["N", "B"])
    practise("fresh_clone", ["B"], start_from="N")
    practise("know", ["A", "B"])
    practise("naive", ["B"])
    practise("instr", ["A", "B"], instr=True)
    practise("unlearn", ["A", "U", "B"])
    practise("unlearn_soft", ["A", "V", "B"])
    practise("farl", ["A", "B"], erase_each_step=True)
    out_path.write_text(json.dumps(res, indent=1))
    log(f, f"done in {time.time() - t0:.0f}s -> {out_path}; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["curve", "run"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=400, help="number of practice files (at least 200)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", default="1e-4", help="practice step size (the curve stage accepts a comma-separated list)")
    ap.add_argument("--opt", choices=["adam", "sgd"], default="adam", help="optimiser for practice")
    ap.add_argument("--lr_implant", type=float, default=2e-4)
    ap.add_argument("--lr_erase", type=float, default=1e-4)
    ap.add_argument("--implant_bare_epochs", type=int, default=12, help="rounds teaching the fact as a bare question and statement")
    ap.add_argument("--implant_mix_epochs", type=int, default=4, help="further rounds that also teach it after unrelated notes, plus reading examples")
    ap.add_argument("--erase_epochs", type=int, default=3, help="rounds of the standard kind of erasing")
    ap.add_argument("--erase_soft_epochs", type=int, default=0, help="rounds of the idealised kind (0 = same as --erase_epochs)")
    ap.add_argument("--extra_steps", type=int, default=0, help="practice steps after the one pass, on the first files again")
    ap.add_argument("--dense", type=int, default=16, help="score after every practice step up to this step")
    ap.add_argument("--stride", type=int, default=1, help="within the dense range, score every this many steps")
    ap.add_argument("--knee", type=int, default=0, help="practice step at which all test files are scored (0 = found from this seed's own fresh arm)")
    ap.add_argument("--arms", default="fresh,know,naive,instr,unlearn,unlearn_soft,farl")
    ap.add_argument("--suffix", default="", help="added to the output file names, for side runs")
    ap.add_argument("--sweep", default="", help="tuning only: comma-separated practice step sizes to try on fresh and know")
    ap.add_argument("--law", type=int, default=1, help="curve stage only: which trait decides (0-2)")
    ap.add_argument("--probe", action="store_true", help="tuning only: build memory A alone, scoring the memory check after every round, then stop")
    opts = ap.parse_args()
    if opts.stage == "run":
        opts.lr = float(opts.lr)
        assert opts.n >= 200, "clash and near files need at least 200 practised creatures"
    {"curve": curve, "run": run}[opts.stage](opts)
