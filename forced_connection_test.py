"""
Forced-connection creativity test on a local Qwen model.

WHAT IT DOES
  Tests one claim from the brainstorm: "push an unrelated concept into the middle
  of a frozen Qwen model while it works on a problem, and it will come up with
  more new, correct ideas than ordinary sampling does."

  The pushed concept is a "steering vector": the average difference between the
  model's internal state (at a middle layer) when it reads sentences about a
  concept and when it reads neutral sentences. During generation that vector is
  added to the internal state, made perpendicular to the current state so it does
  not overwrite the problem, and sized as a fraction (alpha) of the state's size.

WHY THESE PROBLEMS
  "Creative" only counts if it is also correct, so every problem here has a
  machine checker and many different right answers (e.g. "write any function
  that undoes itself"). The score is the number of DIFFERENT CORRECT answers in
  a fixed number of tries. Two answers are "different" when the functions behave
  differently, not when the code is merely worded differently.

THE FOUR ARMS (same number of tries each, per problem)
  temp     ordinary sampling at temperature 0.7, 1.0 and 1.3 (best one is used)
  prompt   the concept is simply named in the prompt ("take inspiration from ...")
  random   a random direction is pushed in, same size as the concept vector
  steer    the concept vector is pushed in (the idea under test)

DECISION RULE (fixed before running)
  Pool the distinct-correct counts over all problems. Steering WINS only if it
  beats best-temp, prompt AND random, each with a 95% bootstrap interval of the
  difference entirely above zero. It LOSES to a control if that interval is
  entirely below zero. Anything else is INCONCLUSIVE.
  Push strengths are chosen by a fixed rule from a pilot sweep on problem 1 with
  a different random seed: a_max = the largest alpha whose correct-answer rate is
  still at least half the unsteered rate; the run uses a_max/4, a_max/2, a_max.

HOW TO RUN
  cd <this folder>
  .venv/bin/python forced_connection_test.py            # full run
  .venv/bin/python forced_connection_test.py --smoke    # 2-minute plumbing check
  .venv/bin/python forced_connection_test.py --seed 2   # repeat with new random draws

WHAT IT CHANGES
  Writes samples.jsonl and results.json next to this script (with a _seedN suffix
  when --seed is not 1). Nothing else.
  Model-written code is run in a throwaway subprocess with a 3 second limit.
"""

import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/Qwen3-4B-4bit"
LAYER = 16  # middle of the 36 layers, where the brainstorm says concepts live
PER_ARM = 96  # tries per arm per problem
BATCH = 8
STEER_TEMP = 0.7
TOP_P = 0.95
MAX_TOKENS = 160
HERE = Path(__file__).parent

# Sentences describing each donor concept. Their average internal state, minus the
# neutral average, becomes that concept's steering vector.
CONCEPTS: dict[str, dict] = {
    "mirror": {
        "hint": "mirrors and reflection",
        "texts": [
            "A mirror flips left and right, so your raised right hand appears as a left hand.",
            "The lake was so still that the mountains were reflected upside down on its surface.",
            "Folding the paper along the centre line makes the two halves land exactly on each other.",
            "A palindrome reads the same forwards and backwards, like a word facing its reflection.",
            "The butterfly's left wing is a perfect mirror image of its right wing.",
            "Looking into two facing mirrors, each reflection is reversed again and again.",
            "Reflect the shape across the axis and every point swaps with its twin on the other side.",
            "The dancer and her reflection moved in opposite directions but always met at the glass.",
        ],
    },
    "cycle": {
        "hint": "clocks and repeating cycles",
        "texts": [
            "The hands of a clock go around and return to twelve every twelve hours.",
            "After winter comes spring, then summer, then autumn, and then winter again.",
            "The carousel horses rise and fall and come back to the same spot each turn.",
            "The tide comes in and goes out twice a day in an endless rhythm.",
            "A wheel that turns a full circle ends up exactly where it started.",
            "The moon waxes and wanes, repeating its phases every month.",
            "Days of the week loop around: after Sunday the count starts over at Monday.",
            "The planet completes its orbit and begins the same journey once more.",
        ],
    },
    "river": {
        "hint": "a river splitting into branches",
        "texts": [
            "Near the sea the river splits into many small channels that fan out across the delta.",
            "Each stream divides again and again, forming a tree of ever thinner waterways.",
            "Sediment piles up, blocks one channel, and the water finds a new path beside it.",
            "From above, the delta looks like the branches of a tree spreading toward the ocean.",
            "Two tributaries join into one river, which later forks around an island.",
            "Water always takes the lowest route, carving new branches where the old ones clog.",
            "The main channel sheds side streams the way a trunk sheds limbs.",
            "Mud carried downstream settles where the current slows, forcing the flow to divide.",
        ],
    },
    "immune": {
        "hint": "the immune system double-checking for mistakes",
        "texts": [
            "An immune cell checks a protein fragment twice before deciding it belongs to an invader.",
            "T cells that react to the body's own tissue are destroyed before they can leave the thymus.",
            "The receptor must stay bound long enough to pass several checkpoints before the alarm is raised.",
            "Antibodies that fit the virus poorly are discarded and the better ones are copied.",
            "The body remembers an infection, so the second response is faster and more precise.",
            "A false alarm is costly, so the cell waits for a second confirming signal.",
            "Each checkpoint filters out mistakes, making the final response far more accurate.",
            "White blood cells patrol the tissue, inspecting every cell's identity markers.",
        ],
    },
}

NEUTRAL_TEXTS = [
    "The meeting was moved to Thursday afternoon because the room was booked.",
    "She bought bread, milk and a newspaper on the way home.",
    "The report is twelve pages long and includes three tables.",
    "He parked the car near the entrance and walked inside.",
    "The shop opens at nine and closes at six on weekdays.",
    "They painted the kitchen walls a pale shade of yellow.",
    "The train to the city leaves from platform four.",
    "Please send the form back before the end of the month.",
    "The new phone has a larger screen and a better battery.",
    "Lunch was a sandwich and a cup of tea at the desk.",
    "The teacher handed out the worksheets at the start of class.",
    "A parcel arrived this morning and was left with the neighbour.",
    "The football match ended in a draw after extra time.",
    "He wrote his name and address at the top of the page.",
    "The library added two hundred books to its collection last year.",
    "The price of coffee went up by ten cents last week.",
]

# Each problem: the prompt, the inputs the answer is tested on, and (in check())
# the rule a correct answer must satisfy.
TASKS: dict[str, dict] = {
    "involution": {
        "prompt": "Write a Python function f(x) that takes an integer x from 0 to 99 and returns an "
        "integer from 0 to 99, such that f(f(x)) == x for every x from 0 to 99, and f(x) != x "
        "for at least one x.",
        "args": [[x] for x in range(100)],
    },
    "operation": {
        "prompt": "Write a Python function f(a, b) that takes two integers from 0 to 7 and returns an "
        "integer from 0 to 7. It must be commutative (f(a, b) == f(b, a)), associative "
        "(f(f(a, b), c) == f(a, f(b, c))), and must not return the same value for every input.",
        "args": [[a, b] for a in range(8) for b in range(8)],
    },
    "half": {
        "prompt": "Write a Python function f(n) that takes an integer n from 0 to 99 and returns True "
        "or False, such that it returns True for exactly 50 of the 100 inputs.",
        "args": [[n] for n in range(100)],
    },
    "order3": {
        "prompt": "Write a Python function f(x) that takes an integer x from 0 to 11 and returns an "
        "integer from 0 to 11, such that f(f(f(x))) == x for every x from 0 to 11, and f(x) != x "
        "for at least one x.",
        "args": [[x] for x in range(12)],
    },
}
PROMPT_TAIL = " Reply with only the code in one ```python block, no explanation."

# The steering switch. The wrapped layer reads this on every forward pass.
STATE: dict = {"vec": None, "alpha": 0.0, "record": False, "captured": None}


class SteeredBlock(nn.Module):
    """Wraps one transformer layer: runs it normally, then optionally pushes a vector in."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        out = self.inner(x, mask, cache)
        if STATE["record"]:
            STATE["captured"] = out
        if STATE["vec"] is None or STATE["alpha"] == 0.0:
            return out
        h = out.astype(mx.float32)
        d = STATE["vec"]
        # Remove the part of the concept vector that points along the current state,
        # so the push adds something new instead of scaling what is already there.
        along = (h @ d)[..., None] / (h * h).sum(-1, keepdims=True)
        d_perp = d - along * h
        d_perp = d_perp / mx.linalg.norm(d_perp, axis=-1, keepdims=True)
        # Size the push as a fraction (alpha) of the current state's own size.
        h = h + STATE["alpha"] * mx.linalg.norm(h, axis=-1, keepdims=True) * d_perp
        return h.astype(out.dtype)


def layer_mean(model: nn.Module, tokenizer, text: str) -> np.ndarray:
    """Average internal state at LAYER while the model reads one sentence."""
    STATE.update(record=True, vec=None)
    model(mx.array(tokenizer.encode(text))[None])
    STATE["record"] = False
    return np.array(STATE["captured"][0].astype(mx.float32).mean(axis=0))


def build_vectors(model: nn.Module, tokenizer, seed: int) -> tuple[dict[str, mx.array], list[mx.array]]:
    """Concept vectors (concept average minus neutral average) and matching random directions."""
    neutral = np.mean([layer_mean(model, tokenizer, t) for t in NEUTRAL_TEXTS], axis=0)
    concept = {}
    for name, c in CONCEPTS.items():
        v = np.mean([layer_mean(model, tokenizer, t) for t in c["texts"]], axis=0) - neutral
        concept[name] = mx.array(v / np.linalg.norm(v))
    rng = np.random.default_rng(seed - 1)
    rand = []
    for _ in CONCEPTS:
        r = rng.standard_normal(neutral.shape[0]).astype(np.float32)
        rand.append(mx.array(r / np.linalg.norm(r)))
    return concept, rand


def generate(model, tokenizer, prompt: str, n: int, temp: float,
             vec: mx.array | None = None, alpha: float = 0.0) -> list[str]:
    """n independent answers to one prompt, with an optional push switched on."""
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt + PROMPT_TAIL}],
        add_generation_prompt=True, enable_thinking=False,
    )
    STATE.update(vec=vec, alpha=alpha)
    out: list[str] = []
    try:
        while len(out) < n:
            k = min(BATCH, n - len(out))
            res = batch_generate(model, tokenizer, [ids] * k, max_tokens=MAX_TOKENS,
                                 sampler=make_sampler(temp=temp, top_p=TOP_P))
            out.extend(res.texts)
    finally:
        STATE.update(vec=None, alpha=0.0)
    return out


RUNNER = """
import json, sys
job = json.load(sys.stdin)
ns = {}
exec(job["code"], ns)
out = [ns["f"](*a) for a in job["args"]]
assert all(type(o) in (int, bool) for o in out)
print(json.dumps([int(o) for o in out]))
"""


def run_answer(text: str, args: list[list[int]]) -> list[int] | None:
    """Pull the code out of a reply and run it on the test inputs in a throwaway process."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    # Only the math library may be imported; anything touching files or the system is refused.
    rest = re.sub(r"^\s*(import math|from math import [\w, ]+)\s*$", "", code, flags=re.M)
    if re.search(r"import|open\(|exec|eval|__|input\(", rest):
        return None
    try:
        p = subprocess.run([sys.executable, "-I", "-c", RUNNER], input=json.dumps({"code": code, "args": args}),
                           capture_output=True, text=True, timeout=3)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        return None
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return None


def check(task: str, out: list[int]) -> bool:
    """Is this behaviour a correct answer to the problem?"""
    if task in ("involution", "order3"):
        n = len(out)
        if any(not 0 <= o < n for o in out) or all(out[x] == x for x in range(n)):
            return False
        if task == "involution":
            return all(out[out[x]] == x for x in range(n))
        return all(out[out[out[x]]] == x for x in range(n))
    if task == "operation":
        if any(not 0 <= o < 8 for o in out) or len(set(out)) == 1:
            return False
        f = lambda a, b: out[a * 8 + b]
        r = range(8)
        return all(f(a, b) == f(b, a) for a in r for b in r) and all(
            f(f(a, b), c) == f(a, f(b, c)) for a in r for b in r for c in r)
    if task == "half":
        return all(o in (0, 1) for o in out) and sum(out) == 50
    raise ValueError(task)


def score(task: str, texts: list[str]) -> list[str | None]:
    """For each reply: a fingerprint of its behaviour if correct, otherwise None."""
    fps = []
    for t in texts:
        out = run_answer(t, TASKS[task]["args"])
        fps.append(json.dumps(out) if out is not None and check(task, out) else None)
    return fps


def distinct(fps: list[str | None]) -> int:
    return len({f for f in fps if f is not None})


def pilot_alphas(model, tokenizer, concept: dict[str, mx.array], rand: list[mx.array], n: int) -> list[float]:
    """Find how hard the model can be pushed before its answers stop being correct."""
    mx.random.seed(999)
    task = "involution"
    prompt = TASKS[task]["prompt"]
    base = sum(f is not None for f in score(task, generate(model, tokenizer, prompt, 2 * n, STEER_TEMP))) / (2 * n)
    print(f"pilot: unsteered correct rate {base:.2f}")
    a_max = None
    for a in [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]:
        texts = generate(model, tokenizer, prompt, n, STEER_TEMP, concept["mirror"], a)
        texts += generate(model, tokenizer, prompt, n, STEER_TEMP, rand[0], a)
        rate = sum(f is not None for f in score(task, texts)) / (2 * n)
        print(f"pilot: alpha {a:<5} correct rate {rate:.2f}")
        if rate >= base / 2:
            a_max = a
    if a_max is None:
        raise SystemExit("pilot: every push strength broke the model; nothing to test")
    return [a_max / 4, a_max / 2, a_max]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the plumbing")
    ap.add_argument("--seed", type=int, default=1, help="changes the sampling and the random directions")
    opts = ap.parse_args()
    per_arm = 12 if opts.smoke else PER_ARM
    tasks = ["involution"] if opts.smoke else list(TASKS)
    t0 = time.time()

    model, tokenizer = load(MODEL)
    model.model.layers[LAYER] = SteeredBlock(model.model.layers[LAYER])
    concept, rand = build_vectors(model, tokenizer, opts.seed)
    alphas = pilot_alphas(model, tokenizer, concept, rand, 4 if opts.smoke else 16)
    print(f"push strengths used: {alphas}  ({time.time() - t0:.0f}s)")

    names = list(CONCEPTS)
    per_cell = per_arm // (len(names) * len(alphas))  # tries per (concept, strength) pair
    samples: list[dict] = []
    fps: dict[str, dict[str, list]] = {}  # problem -> arm -> fingerprints
    mx.random.seed(opts.seed)
    for task in tasks:
        prompt = TASKS[task]["prompt"]
        arms: dict[str, list[str]] = {}
        for temp in (0.7, 1.0, 1.3):
            arms[f"temp{temp}"] = generate(model, tokenizer, prompt, per_arm, temp)
        arms["prompt"] = []
        for name in names:
            hinted = f"{prompt} Take inspiration from this idea when designing it: {CONCEPTS[name]['hint']}."
            arms["prompt"] += generate(model, tokenizer, hinted, per_arm // len(names), STEER_TEMP)
        arms["random"], arms["steer"] = [], []
        for i, name in enumerate(names):
            for a in alphas:
                arms["random"] += generate(model, tokenizer, prompt, per_cell, STEER_TEMP, rand[i], a)
                arms["steer"] += generate(model, tokenizer, prompt, per_cell, STEER_TEMP, concept[name], a)
        fps[task] = {arm: score(task, texts) for arm, texts in arms.items()}
        for arm, texts in arms.items():
            for t, f in zip(texts, fps[task][arm]):
                samples.append({"task": task, "arm": arm, "text": t, "correct": f is not None, "fingerprint": f})
        row = "  ".join(f"{arm}: {distinct(f)} distinct / {sum(x is not None for x in f)} correct"
                        for arm, f in fps[task].items())
        print(f"[{task}] {row}  ({time.time() - t0:.0f}s)")

    # Pick the temperature that did best overall, so the plain-sampling control is as strong as possible.
    arm_names = list(fps[tasks[0]])
    pooled = {arm: sum(distinct(fps[t][arm]) for t in tasks) for arm in arm_names}
    best_temp = max((a for a in arm_names if a.startswith("temp")), key=pooled.get)

    # Bootstrap: redraw the tries with replacement many times to see how much the
    # steer-minus-control difference moves by chance alone.
    rnd = random.Random(0)

    def resampled(arm: str) -> int:
        return sum(distinct(rnd.choices(fps[t][arm], k=len(fps[t][arm]))) for t in tasks)

    verdicts = {}
    for ctrl in (best_temp, "prompt", "random"):
        diffs = sorted(resampled("steer") - resampled(ctrl) for _ in range(2000))
        lo, hi = diffs[50], diffs[1949]
        verdicts[ctrl] = {"observed_diff": pooled["steer"] - pooled[ctrl], "ci95": [lo, hi],
                          "result": "steer better" if lo > 0 else "steer worse" if hi < 0 else "no clear difference"}

    # Correct answers that steering found and no other arm found, per problem.
    only_steer = {t: len({f for f in fps[t]["steer"] if f} -
                         {f for a in arm_names if a != "steer" for f in fps[t][a] if f}) for t in tasks}

    wins = all(v["result"] == "steer better" for v in verdicts.values())
    loses = any(v["result"] == "steer worse" for v in verdicts.values())
    overall = "STEERING WINS" if wins else "STEERING LOSES" if loses else "INCONCLUSIVE"
    results = {
        "model": MODEL, "layer": LAYER, "alphas": alphas, "per_arm": per_arm, "smoke": opts.smoke, "seed": opts.seed,
        "pooled_distinct_correct": pooled, "best_temp_arm": best_temp,
        "per_task": {t: {a: {"distinct": distinct(f), "correct": sum(x is not None for x in f)}
                         for a, f in fps[t].items()} for t in tasks},
        "steer_vs_controls": verdicts, "found_only_by_steer": only_steer, "verdict": overall,
        "seconds": round(time.time() - t0),
    }
    suffix = "" if opts.seed == 1 else f"_seed{opts.seed}"
    (HERE / f"results{suffix}.json").write_text(json.dumps(results, indent=2))
    with open(HERE / f"samples{suffix}.jsonl", "w") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
