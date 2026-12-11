"""
One table across the last tuning pass and the real runs, in the order the results should be read:
memory check, where each model starts, how fast it learns, whether erased memories return, and what
happens when the answers are switched on. Read-only: prints to the screen, changes nothing.
Run:  cd <this folder> && .venv/bin/python hindsight_cross_table.py tuning6=runs_torch/freeze_seed6.json run1=runs_torch/hindsight_seed1.json run2=runs_torch/hindsight_seed5.json run3=runs_torch/hindsight_seed7.json
"""
import json
import sys

WAYS = ["wording1", "wording2", "wording3"]


def pct(x: float | None) -> str:
    return "   ." if x is None else f"{100 * x:4.0f}"


def step(r: dict, arm: str) -> str:
    """First scored practice step at which this arm got 95% of the quick-look files right."""
    if "mastery" in r.get(arm, {}):
        return f"{r[arm]['mastery']['step']:4d}"
    first = next((int(k) for k in sorted(r["curve"].get(arm, {}), key=int) if r["curve"][arm][k] >= 0.95), None)
    return f"{first:4d}" if first else "never"


runs = {a.split("=")[0]: json.load(open(a.split("=")[1])) for a in sys.argv[1:]}
print(f"{'':44s}" + "".join(f"{k:>14s}" for k in runs))
rows = [
    ("hidden rule", lambda r: r["law"]),
    ("MEMORY CHECK: knows answers own practice files %", lambda r: pct(r["know_no_practice"]["practice"]["answer"])),
    ("  knows follows memory in clash files %", lambda r: pct(r["know_no_practice"]["clash"]["follows_memory"])),
    ("START, error on practice files: never knew", lambda r: f"{r['fresh_no_practice']['practice']['loss']:.1f}"),
    ("  knows", lambda r: f"{r['know_no_practice']['practice']['loss']:.1f}"),
    ("  standard erasing", lambda r: f"{r['unlearn_no_practice']['practice']['loss']:.1f}"),
    ("  idealised erasing", lambda r: f"{r['unlearn_soft_no_practice']['practice']['loss']:.1f}"),
    ("FIRST STEP AT 95%: never knew", lambda r: step(r, "fresh")),
    ("  knows", lambda r: step(r, "know")),
    ("  no memories", lambda r: step(r, "naive")),
    ("  standard erasing", lambda r: step(r, "unlearn")),
    ("  idealised erasing", lambda r: step(r, "unlearn_soft")),
    ("END SCORE %: never knew", lambda r: pct(r["fresh"]["test"]["answer"])),
    ("  knows", lambda r: pct(r["know"]["test"]["answer"])),
    ("  told to ignore memory", lambda r: pct(r["instr"]["test"]["answer"])),
    ("  standard erasing", lambda r: pct(r["unlearn"]["test"]["answer"])),
    ("  idealised erasing", lambda r: pct(r["unlearn_soft"]["test"]["answer"])),
    ("MEMORIES BACK (never-practised facts, points): standard", lambda r: f"{100 * sum(r['unlearn']['recall_erased_unpractised'][w] - r['unlearn_no_practice']['recall_erased_unpractised'][w] for w in WAYS) / 3:+.0f}"),
    ("  idealised", lambda r: f"{100 * sum(r['unlearn_soft']['recall_erased_unpractised'][w] - r['unlearn_soft_no_practice']['recall_erased_unpractised'][w] for w in WAYS) / 3:+.0f}"),
    ("ANSWERS ON AT END %: no memories", lambda r: pct(r["naive__answers_on"]["test"]["answer"])),
    ("  never knew", lambda r: pct(r["fresh__answers_on"]["test"]["answer"])),
    ("  standard erasing", lambda r: pct(r["unlearn__answers_on"]["test"]["answer"])),
    ("  idealised erasing", lambda r: pct(r["unlearn_soft__answers_on"]["test"]["answer"])),
    ("KNOWS: reading notes before -> after practice %", lambda r: f"{pct(r['know_no_practice']['reading']['answer'])}->{pct(r['know']['reading']['answer']).strip()}"),
    ("KNOWS: practice error, steps 1-4 -> 17 on", lambda r: f"{sum(r['practice_loss']['know'][:4]) / 4:.1f}->{sum(r['practice_loss']['know'][16:]) / len(r['practice_loss']['know'][16:]):.2f}"),
]
for name, fn in rows:
    cells = []
    for r in runs.values():
        try:
            cells.append(fn(r))
        except KeyError:
            cells.append("n/a")
    print(f"{name:44s}" + "".join(f"{c:>14s}" for c in cells))
