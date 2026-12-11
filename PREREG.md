# Rules written before the three-model test

Everything below the second line is cut, unchanged, from [LOG.md](LOG.md): the four entries the log marks as
written at 04:20, 04:41, 04:47 and 04:53 UTC on 2026-12-11.

**How far "written in advance" can be checked.** The rules were written into a private note, not into a public
commit, so the order below rests on this project's own records: the time each log entry gives for itself, the
send and finish times in the launcher's ledger, and the last-changed times of files on the working machine.
None of these is independent proof. Treat the order as the project's own account of itself.

| What | When (UTC, 2026-12-11) | Where the time comes from |
|---|---|---|
| Log entry: the rules (models, selection, definitions, gate, predictions) | 04:20 | the entry's own time stamp |
| Log entry: how the rules are carried out | 04:41 | the entry's own time stamp |
| Step 1 sent (measurement only, 6 jobs) | 04:41:22 | `runs_modal/ledger.json` |
| Step 1 finished | 04:44:41 | `runs_modal/ledger.json` |
| Log entry: step 1 results, one validity condition added | 04:47 | the entry's own time stamp |
| Log entry: two waves, and the rule for sending the second | 04:53 | the entry's own time stamp |
| Wave A sent (looks and control runs, 3 jobs) | 04:53:04 | `runs_modal/ledger.json` |
| Scoring script `hindsight_native.py` last changed | 04:53:30 | file time, `MANIFEST.tsv` |
| First wave A job finished (first practice-run result) | 05:02:09 | `runs_modal/ledger.json` |
| Last wave A job finished | 05:07:13 | `runs_modal/ledger.json` |
| Wave B sent (runs on facts the model holds, 6 jobs) | 05:09:53 | `runs_modal/ledger.json` |
| Last wave B job finished | 05:35:11 | `runs_modal/ledger.json` |
| `runs_modal/native_result.json` written by the scorer | 05:35:46 | file time, `MANIFEST.tsv` |

What these records support, and no more:
- The gate (entry of 04:20) and its details (04:41) carry times earlier than the first job of the test.
- The validity condition added at 04:47 was written after step 1's measurements and before any practice run
  was sent.
- The 04:53 entry gives only a minute, and wave A was sent in that same minute, so that entry cannot be shown
  to come before the send. It was written before any practice-run result existed.
- The scoring script that applies the gate was last changed before the first practice run finished.

**What changed after 04:20, each flagged in the log when it was made:**
- 04:41: the points the rules had left open were settled (what each word is measured on; the control made
  stricter, with the same answer file by file), and the cost estimate was raised from about $7 to about $11.
- 04:47: a validity condition was added (a seed is void if the untouched model already scores 95% on the
  curve files). It voided no seed: the scorer prints "valid seeds 4 of 4" for each model
  (`results/native_score.txt`), and the highest untouched score on any seed's curve files was 59%
  (`results/essay_data.json`, field `before_curve`).
- 04:53: step 2 was split into two waves, with a rule for sending the second.
- The "weak" arm was the agent's own addition, written into the 04:20 rules as ranking last and outside the gate.

---

## Real-model test (approved 2026-12-11): the free checks, and the rules fixed before any new number exists (written 04:20 UTC)

**Decision.** Mahimn approved a test costing $10 to $15 after a second reviewer's note, on these conditions: two free checks in the existing logs first; the models must include a base-versus-chat pair and one larger model; the gate is held as written.

### Free check 1: which read-out failed for "memory on, practise on things it does not know"
Read from the saved results; nothing new was run.
- Rule on new files: 99–100% on seeds 1, 5, 7, 9 in both practice runs; seed 10: 54% and 59%.
- Facts asked plainly: 91–100% in all ten runs.
- Facts after unrelated notes, seed by seed, two practice runs each: 16/55, 84/96, 41/55, 84/54, 53/21. Below 90% in 9 of 10 runs.
- So that route failed on one read-out only: the facts after notes (plus the rule on seed 10).
- It is not forgetting. During practice only the practice add-on can change (the code makes only add-on B trainable and the optimiser holds only B's weights), so the memory's weights are the same before and after, and plain recall stayed 91–100%. What changed is what the pair does when notes are on the page: clash files follow the notes 100% of the time.
- The route with the memory unplugged and two others taking turns: rule 98–100%, plain 97–100%, after notes 93/94/98/100/70.
- Cause of the difference between the two routes: not isolated. They differ in at least four ways (memory present or absent during practice; one or two other memories; 100 steps with a stop at mastery or 450 steps; which files). The arm that would separate the first of these: the same 450-step rotation with memory A among the memories taking turns, on files A knows nothing about. Proposed, not run.

### Free check 2: did the colours pass the 95% bar on the untouched model? No.
- 91 known things. The usual colour survived a page of unrelated notes 28% of the time on average; 62% of the things at 20% or less; 10% of the things at 80% or more; 3 of 91 at 95% or more (a lime, an emerald, an amethyst).
- The "best-surviving third" averaged 69%.
- So the colours test ran on weak memories, far below the bar that predicted blocking in the made-up world, and its "7 of 8 learn" does not contradict that bar.
- After the fact (not a rule): on seed 1 the two runs that never found the rule ended as fetchers. Usual colour amid notes 98% (and 100% for the best third); clash files follow the usual colour 100% and 78%; note-reading down to 87% and 33%. Practice dug the knowledge out there, as in the made-up world. On the other three deciding labels the rule was found in 4 to 6 steps.

### Free check 3: same rule difficulty for known and unknown files
Known and unknown case files come from one builder (`real_case`): the same four labels, ten notes and deciding label; only the thing's name differs. One difference existed: the answers of known files follow the known things' colours, the answers of unknown files are spread evenly over the ten. The new control removes it (same answers with the same frequencies). Token counts of the two kinds are printed in the dry run.

### The test: rules fixed now, before any measurement on the new models or the new pool

**Models**, all prompted as plain text completion exactly as before (no chat template, for chat-trained and base models alike): Qwen3-4B (used so far), Qwen3-4B-Base (the same network before chat training), Qwen3-8B (larger).

**Pools of native facts:** "colours" (unchanged) and "countries" (a postcard shows a famous place; which country is it from; ten countries, each one token).

**Step 1, measurement per model and pool (no training)**
- known = the usual answer gets at least 80% of the share among the ten answers when asked plainly; unknown = no answer above 50%. As before.
- survival = for each known thing, 20 pages of unrelated notes; the share of pages where it still gives the usual answer. As before.
- stubborn = survives on 19 or 20 of the 20 pages. This is the made-up world's bar (95% after unrelated notes), not a stricter one. Recorded as well, not used for selection: how often a stubborn thing keeps its answer when a note names that very item and gives a different answer.
- weak = survives on 10 of 20 pages or fewer.

**Selection, with no fallback**
- A pool is usable for a model if it has at least 12 stubborn things covering at least 4 answers, and at least 12 unknown things for practice and 12 for the test.
- Countries is used if usable; otherwise colours if usable; otherwise the model is "not testable", and nothing run at a lower bar counts toward the gate.
- If no model is testable: stop there and report that as the result.

**Step 2, practice per testable model, four deciding labels (seeds 1, 2, 4, 9)**
- stubborn files, 2 practice runs per seed (8 runs), up to 100 steps, stopping 20 steps after mastery;
- matched unknown files, 1 run per seed (4 runs): unknown things, same builder, answers drawn with the same frequencies as the stubborn files;
- weak files, 1 run per seed (4 runs), only if at least 12 weak things over at least 4 answers exist. This arm is my addition, not the reviewer's. It ranks last (cut rule below).
- Before practice, per seed, a look on fresh pages (5 new pages of unrelated notes per stubborn thing). If the stubborn group is under 95% there, that seed is void for that model. A model needs at least 3 valid seeds.

**Definitions**
- learns = reaches 95% on 100 new files about unknown things during the run.
- blocked = never reaches 95% and ends at or below the larger of 30% and (that model's score on the same test files before practice plus 15 points).
- stuck = neither.
- Each blocked run gets a label. "Already answered": the model got at least 90% of that kind of practice file right before practice. Otherwise "dug out": the run ends with at least 90% of them right and clash files following the usual answer at least 80% of the time. Otherwise "other".

**Gate per model**
- PASS = at least 6 of 8 stubborn runs blocked (with a void seed: at least 75% of the valid runs) and at least 3 of 4 matched-unknown runs learn.
- FAIL = fewer stubborn runs blocked while the unknown runs learn.
- VOID = fewer than 3 of 4 unknown runs learn, or fewer than 3 valid seeds.

**Three models into one line**
- Supported in real models = at least 2 models PASS.
- Boundary = exactly 1 PASS (named: chat training or size).
- Not supported = no PASS and at least 2 models FAIL.
- Not decidable = anything else.

**Predictions written now:** (1) the base model has more stubborn things than the chat model of the same size; (2) where a stubborn set exists, at least 6 of 8 runs are blocked, mostly of the "already answered" kind; (3) weak files: learn in at least 3 of 4.

**Money.** Approved: $10–15 for this test. Ledger before it: $63.41. The overall hard limit stays at $78, so this test can cost at most $14.59 even if every job runs to its time limit. My own stop line for new launches moves from $70 to $75 on this approval. Estimate: about $7.
- Cut rule for the weak arm: if, after the measurement step, measured spend plus every planned job at its time limit would pass $78, the weak arm of the most expensive model is left out first, then the next. The stubborn and matched-unknown arms are never cut; if they do not fit, I stop and ask.

**Checks before spending:** a tiny-model dry run of every new code path; re-screening colours on Qwen3-4B has to reproduce the saved lists (per-thing shares within 0.02; 92 known, 31 unknown, mean survival 0.28, a flipped thing allowed only if its share lies within 0.02 of its threshold), otherwise stop; a 2-step practice probe on the 8B for memory and time before its limits are set.

### Real-model test: how the rules are carried out, fixed before the first measurement (written 04:41 UTC)

Nothing below changes a rule of 04:20. These are the points the rules left open; they are settled here, before any number from a new model or the new pool exists.

**Two paid steps instead of one measurement step**
- Step 1 (`n1`, six jobs): for each of the three models and each pool, the screening and the survival count. The 8B job on countries ends with the memory-and-time probe.
- Step 2 (`n2`): for each testable model, the look per seed and then the practice runs, in the same job. Moving the looks here saves one model load per job.
- A seed that fails the fresh-page check is void, so its runs are not started (each run reads the look's result first). Nothing is paid for runs that could not count.

**What each written word is measured on**
- "Ends at": the share right on that seed's 300 test files after the run. "Score before practice": the same 300 files in that seed's look. This is how the colours round counted "ended at 30% or less".
- "Learns": 95% on the first 100 of those test files during the run, the same files the stop rule watches.
- The labels on blocked runs use 100 files of the practised kind that no run trains on (held out), before and after, and 100 clash files about the stubborn things only.
- Matched unknown files carry the same answer as the stubborn file with the same number, file by file (600 fixed files; later files draw the answer the same way). Stricter than "same frequencies".
- The contradiction read-out: 10 pages per known thing, on which a note names the very item and gives another answer. Recorded only.
- Stubborn and weak are counted in pages (19 or 20 of 20; 10 or fewer of 20).

**Money, corrected before spending.** My "about $7" at 04:20 was too low. With the 8B about 2.5 times slower than the 4B (a guess until the probe) I now expect about $11, inside the approved $10–15 and under the $14.59 this test can cost at most. The hard limit stays $78. The cut rule of 04:20 now sits in the code that writes step 2's job list (`hindsight_specs.py n2`): it reads the ledger, adds every job at its time limit, and drops the weak arm of the most expensive model if that passes $78; if the two gated arms alone do not fit, it writes nothing and stops.
- Each job is counted at its own rate: $2.30 an hour as before; $2.60 for the 8B, whose runner reserves 48 GB of ordinary memory instead of 20 (its weights take about 31 GB while loading).
- Downloading the two new models into the volume used no graphics card; that cost is outside the ledger and shows on Modal's bill.

**Checks run before spending (all free, run locally)**
- Colours pages: with the colours pool the changed code builds exactly the pages of the code before the change, for seeds 1, 2, 4, 9, every kind of file, the plain questions and the pages of unrelated notes. Compared as text: identical.
- The selection rule applied to the saved Qwen3-4B colours lists: 3 stubborn things (2 green, 1 purple), so "not usable", as the 04:20 check said.
- Selection rule at its edges: 12 stubborn things over 4 answers with 24 unknown things is usable; 11 things, or 3 answers, or 23 unknown things is not. 19 of 20 pages counts as stubborn, 18 does not.
- Tiny stand-in model, real code, both pools: the screening found no known thing, and the screening, survival, look and probe tasks all finished without error and said so plainly.
- Tiny stand-in model on faked lists (16 stubborn things over 5 countries, 14 weak over 4): looks, the three kinds of practice run and a void seed all ran.
- Stop rule, dry-run print: it watched "share right on the first 100 test files (new unknown things), add-ons on: B; mastery 0.95; stops 20 steps after first reaching it, otherwise at the last step". With mastery lowered to 0 for the dry run it fired: reached at step 2, stopped after step 4.
- Rule parity on the faked lists: stubborn files average 326 tokens, their matched control 327 (ranges 319–335 and 321–334); same builder; same answers file by file. To be printed again from the real lists after step 1.
- The ledger total is unchanged by the per-job rate: 120 jobs, $63.41.

**State at this time.** New code deployed to the Modal app under two new runner names (`run_job_v11`, and `run_job_big_v11` for the 8B). Qwen3-4B-Base and Qwen3-8B downloaded into the volume. Step 1's job list written: 6 jobs, estimated $2.89, worst case $6.49. Not sent yet.

**Scripts changed today for this test** (all in the project folder): `hindsight_real.py` (second pool, stubborn and weak groups, matched control, fresh-page check, probe), `hindsight_lab.py` (a task may name its own seed), `hindsight_modal.py` (a job may name its model, pool and folder; two new runner names), `hindsight_launch.py` (per-job rate; stop line $75), `hindsight_specs.py` (stages `n1`, `n2`).

### Real-model test, step 1 done: every model is testable on countries (written 04:47 UTC)

**Sent 04:41 UTC, finished by 04:45 UTC.** Six jobs, no training. Ledger after them: $63.88 (step 1 cost $0.47).

**Regression check (written bar): PASS.** Qwen3-4B on colours, screened again with today's code in a new folder: all 215 candidates compared, largest change in a share 0.000000; 92 known and 31 unknown, no thing changed list; survival counts identical for all 91 things, mean 0.2775 both times.

**What each model knows and how much of it is stubborn** (known = 80% or more when asked plainly; stubborn = usual answer on 19 or 20 of 20 pages of unrelated notes; weak = on 10 or fewer)

| model | pool | known | unknown | survives on average | stubborn | weak | usable |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (chat) | countries | 135 | 82 | 82% | 74 over 9 answers | 16 over 5 | yes |
| Qwen3-4B (chat) | colours | 91 | 31 | 28% | 3 over 2 | 68 over 10 | no |
| Qwen3-4B-Base | countries | 134 | 115 | 92% | 88 over 10 | 3 over 3 | yes |
| Qwen3-4B-Base | colours | 35 | 82 | 40% | 4 over 2 | 23 over 6 | no |
| Qwen3-8B (chat) | countries | 135 | 92 | 88% | 81 over 10 | 10 over 4 | yes |
| Qwen3-8B (chat) | colours | 94 | 68 | 23% | 5 over 2 | 77 over 9 | no |

- **Selection by the written rule:** all three models use countries. Colours is not usable for any of them.
- **Weak arm:** only Qwen3-4B has enough weak things (16 over 5 answers). The base model has 3 and the 8B has 10, under the written 12, so they get no weak arm.
- **Prediction 1** (base has more stubborn things than chat at the same size): holds on countries (88 against 74) and, by one thing, on colours (4 against 3).
- **Colours are weak in every model**, not only in the 4B chat model: 23–40% average survival, 3–5 stubborn things.

**Recorded, not used for selection: a note that contradicts the fact wins.** When a note names the very item and gives another country, the stubborn things keep their usual answer on 1% of pages (4B chat), 12% (base), 5% (8B), and follow the note on 99%, 88% and 94%. So "stubborn" here means "survives unrelated notes", the made-up world's bar. These facts are not contradiction-resistant in any of the three models. That narrows what a pass or fail can be said to show.

**Timing measured**
- 8B probe: 1 page at once 1.54 s per step, peak 36.3 of 44.4 GB; 2 at once 1.29 s, peak 40.8 GB (over my 90% line); 4 at once ran out of memory. So the 8B runs 1 page at once. One look at 100 files: 5.5 s.
- 4B, fitted on 20 earlier runs: 0.69 s per step, 3.57 s per look at 100 files, 24 s of read-outs at the end (fit off by at most 1 s). Looks, not steps, are most of a run's time.
- Start-up and model load: 18–26 s per job.

**Rule parity from the real lists (free, run locally).** For all three models and all four seeds: stubborn files average 326–327 tokens (range 318–337), matched control 327–328 (321–336); the matched control has the same answer as the stubborn file, file by file, in all twelve cases.

**One validity condition added now, before any step-2 number exists.** A seed is also void for a model if the untouched model already scores 95% or more on that seed's 100 curve files: there is then nothing to learn, and "reaches 95%" would be true of every run at its first look. The written "+15 points" clause covers high starting scores below 95%; this covers the case at or above it. Added by me at this time, flagged as an addition.

**Step 2 as planned** (`hindsight_specs.py n2`, from `runs_modal/native_plan.json`): 6 jobs, 52 tasks, two jobs per model with two seeds each. Estimated $7.71; every job at its time limit $11.31; ledger plus that = $75.19, under $78, so the cut rule drops nothing. Order inside a job: the two looks, then per seed the two stubborn runs and the matched-unknown run, then (4B chat only) the weak runs last.

**Script added:** `hindsight_native.py` (read-only apart from the plan and result files it writes): `fetch`, `regress`, `select`, `parity`, `score`.

### Real-model test, step 2 is sent in two waves; the send rule for the second, written before the first runs (04:53 UTC)

**Why two waves.** A second review of the plan (between the 04:47 entry and the 04:53 send) pointed out that the practice recipe has never run on the base model, the 8B or the countries pool, and that the cheap runs decide whether a model can be judged at all. As first queued, each job would have paid for stubborn runs before that seed's control. So the order changes; no rule changes.

- **Wave A** (`n2a`, one job per model): the look of every seed (with the fresh-page check), then the matched-unknown run of every seed. 3 jobs, 24 tasks, estimated $2.40, worst case $4.20.
- **Wave B** (`n2b`): the stubborn runs, two per valid seed, and for Qwen3-4B chat the weak runs last. Its time limits come from wave A's measured seconds per step and per look.

**Send rule for wave B, fixed now.** A model's wave B is sent only if wave A shows at least 3 seeds valid by the fresh-page rule and at least 3 matched-unknown runs on valid seeds that learned. Otherwise that model is VOID by the gate written at 04:20 and nothing more is run for it. Nothing else from wave A decides anything: not the starting scores, not the first-step errors, not how fast the controls learned.

**Decided now about void seeds.** The stubborn groups were picked at the bar (21 of 74 things for 4B chat, 13 of 88 for base, 23 of 81 for the 8B sit at 19 of 20 pages), so fresh pages will come in lower than the pages they were picked on, and a seed may fall under 95% by the luck of the page draw. The things are the same for every seed. If that happens the rule stands: the seed is void, no pages are drawn again, and it is reported as such, with the share pooled over all four seeds next to it.

**The condition I added at 04:47** (a seed is void if the untouched model is already at 95% on the curve files) is applied by the scoring script only. Runs on such a seed are still run (they stop about 20 steps in, so they cost little), and if the condition ever applies the gate is printed both with and without it.
