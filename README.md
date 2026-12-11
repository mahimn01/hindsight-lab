# hindsight-lab

If a language model already holds the answer to a practice problem, can it still learn how to work the answer out?

This repository is the full record of a three-day project (December 9 to 11, 2026) that tested one idea about that question. It holds the code, the result files of every run, the scoring scripts, the charts and the working log.

The essay: [Does knowing the answer block learning?](https://mahimn.dev/essays/does-knowing-the-answer-block-learning)

## The result

**In a made-up world the answer was no, for one kind of memory.** A small add-on was trained to memorise facts, then trained further until it kept giving them with unrelated notes on the page. Practice beside that memory, on problems it held the answers to, never learned the rule behind the answers: 20 runs of 20.

**Memorising alone did not do that.** Beside a memory that had only learned the plain facts, 22 of 30 runs learned the rule anyway.

**On real knowledge the test failed.** Three open models practised on facts they already hold firmly. The rules were written before the runs. No model passed, and by those rules the verdict is "not supported".

## Who did what

Mahimn Patel asked the question, set the budget and the conditions, passed two rounds of outside criticism back to the agent, and stopped the spending when the test failed.

Claude, Anthropic's AI model, working as a coding agent on Mahimn's laptop, proposed the direction after a literature search, designed and ran the experiments, wrote the rules for the final test before running it, and wrote the code, the log and this README. Along the way a second AI model checked its plans and results. The log calls those checks reviews of the plan.

So the log and the code comments are the agent's own account of its work. The project has not been peer reviewed or replicated.

## The task

Each practice item is a short case file. Ten notes describe postcards with four labels (shelf, crate, tag, month). One label decides the country, and it is the same label in every file. This is a real practice file from the three-model test, as the model saw it:

```text
Case file. In this collection one label (shelf, crate, tag or month) decides which country a postcard is from, and it is the same label in every case file. Use the notes to answer.
Notes:
- the postcard on the corner shelf, in a tall crate, tagged lima, packed in January is from France
- the postcard on the right shelf, in a flat crate, tagged alpha, packed in October is from Italy
- the postcard on the top shelf, in a plastic crate, tagged echo, packed in July is from Egypt
- the postcard on the corner shelf, in a square crate, tagged kilo, packed in March is from Greece
- the postcard on the top shelf, in a square crate, tagged echo, packed in June is from Greece
- the postcard on the front shelf, in a round crate, tagged lima, packed in December is from China
- the postcard on the left shelf, in a tall crate, tagged lima, packed in October is from France
- the postcard on the corner shelf, in a plastic crate, tagged kilo, packed in June is from Egypt
- the postcard on the front shelf, in a plastic crate, tagged bravo, packed in August is from Egypt
- the postcard on the right shelf, in a flat crate, tagged tango, packed in December is from Italy
Question: The postcard on the front shelf, in a tall crate, tagged echo, packed in December shows Paris. Which country is it from?
Answer:
```

Here the crate decides: both notes with a tall crate say France. A model that knows where Paris is can answer without reading a note. The matched control file asks about an invented place, the town of Brenmoor, and has the same answer, so there the notes are the only way to it. Both files are in [results/example_case.json](results/example_case.json).

Practice trains a small add-on (a LoRA adapter) while the model stays frozen. The score that counts is taken on new files about invented places or creatures, where only the rule gives the answer.

Three words are used for a practice run everywhere in this repository. It **learned** if it reached 95% on new files during the run. It is **blocked** if it never did and ended at 30% or less. It is **stuck** if it did neither. The three-model test raises the 30% line for a model that already starts high (see [PREREG.md](PREREG.md)).

## What happened

### In a made-up world

Made-up creatures carry one of ten stones, and one trait decides which. A first add-on, the memory, memorised which stone each creature carries. It was then trained for four more rounds, until it still gave its stones with unrelated notes on the page (96.0% to 100.0% of the time). A second add-on practised beside it for up to 100 steps. The model was Qwen3-4B.

| Practice files | Runs | Result |
|---|---|---|
| About creatures the memory holds | 20 | all 20 blocked, ending at 7.3% to 12.3% (a blind guess among ten stones is 10%) |
| About creatures the same memory never saw | 20 | 18 learned, between step 22 and step 90 |

The pass rule was written before the round: at least 9 of 10 cells had to go the predicted way on each side, a cell being one seed with one memory and two runs. The count was 10 and 9. A repeat beside memories rebuilt from scratch gave 10 of 10 on both sides.

The two controls that missed belong to one seed and ended at 54.0% and 60.3%. Run again for up to 300 steps, on files that never repeat, they reached 95% at steps 144 and 114. That check was decided after seeing the miss.

![Forty practice runs in the made-up world](docs/fig-made-up-world.png)

**Memorising alone was not enough.** The same comparison was run beside memories saved before those four extra rounds, when they had only learned the plain facts: three runs per memory on its own files and one control run. Those memories gave their stones after unrelated notes 27.0% to 55.0% of the time.

| Practice files | Runs | Result |
|---|---|---|
| About creatures the memory holds | 30 | 22 learned; 8 did not (7 blocked, 1 stuck), 6 of them on one seed |
| Control | 10 | 10 learned |

So in this world, what stopped practice every time was a memory that kept answering through other text. That is why the test on real knowledge used only facts that pass the same bar.

The round tested more than this: a plainer training method, erasing the memory for the length of practice, learning the skill first and the facts second, practising while memories are swapped in and out, memories mixed between two states, and why building a memory twice from the same seed gave different results. They are scored in [results/modal_table.txt](results/modal_table.txt), and [LOG.md](LOG.md) sums them up under "Where the Modal round ended".

### On facts three real models already hold

The models were Qwen3-4B, Qwen3-4B-Base (the same network before chat training) and Qwen3-8B. A place counted as known if the model, asked plainly, put at least 80% of its probability on the right country among the ten in use. It counted as stubborn if that country was also still its answer on 19 or 20 of 20 pages of unrelated notes. Practice used only stubborn places.

Each model got eight runs on stubborn places (two for each deciding label) and four control runs on invented places with the same answers. A model passes if at least 6 of its 8 runs are blocked while at least 3 of its 4 controls learn. The idea counts as supported if at least two models pass. The full rules are in [PREREG.md](PREREG.md).

| Model | Stubborn places | Blocked (6 of 8 needed) | Stuck | Reached 95% | Controls that learned | Gate |
|---|---|---|---|---|---|---|
| Qwen3-4B | 74 | 5 of 8 | 2 | 1 | 4 of 4 | FAIL |
| Qwen3-4B-Base | 88 | 4 of 8 | 2 | 2 | 4 of 4 | FAIL |
| Qwen3-8B | 81 | 4 of 8 | 2 | 2 | 4 of 4 | FAIL |

Combined, by the written rule: **not supported**.

![The written test: blocked runs per model](docs/fig-written-test.png)

What follows is read from the same runs after the fact, which is weaker evidence than the table above.

- Practice on stubborn places was still far from normal. 19 of the 24 runs never reached 95% in 100 steps, while all 12 controls did, between step 2 and step 14.
- The 5 runs that reached 95% were all on one deciding label, the tag. Untouched models already scored 33.0% to 66.0% on the tag files, against 8.0% to 23.3% on the other three labels. The cause is unknown. Two of the 5 ended at 86.7% and 91.3%.
- Two yardsticks are in use. Reaching 95% is judged during a run, on the first 100 of a seed's 300 test files. Starting and ending scores use all 300.
- Some files, called clash files, have notes that point away from a place's real country. Untouched models gave the real country on 85.0% to 95.0% of them. After practice on stubborn places, all 24 runs gave it on every clash file. After control practice, the notes won 97.0% to 100.0% of the time.

![Every run of the three-model test](docs/fig-every-run.png)

The agent wrote three predictions before the test. One held: the base model had more stubborn places than the chat model of the same size (88 against 74). The main one, at least 6 of 8 runs blocked, failed in all three models. A side prediction failed too: practice on weakly known places was expected to learn the rule in at least 3 runs of 4, and did in 1. That arm ran on Qwen3-4B only and sat outside the gate.

### An earlier round on colours

Before the three-model test, untouched Qwen3-4B practised on things whose usual colour it knows (a banana is yellow), with no stubbornness bar. The first rule written for that round asked for at least 6 of 8 runs blocked, and counted 4 or more runs reaching 95% as a failure. None was blocked: 7 of the 8 reached 95% and 1 was stuck. By that rule the idea failed there.

Between that rule and the practice runs, a read-out showed that the model gave these colours only about a quarter of the time once unrelated notes were on the page ([LOG.md](LOG.md), entry read at 23:12 UTC). The agent then changed its prediction to "not blocked", before any practice run, and left the first rule on the page to be scored as written.

A second part of the round trained a small add-on, on half of those things, that makes the model keep its usual colours through unrelated notes (97% to 100% of the time, by the log's entry read at 01:07 UTC). Practice beside it was run on that half and on the half the add-on never saw. Each was blocked in 5 of 8 runs, one short of the 6 predicted.

Colours could not be used in the three-model test. They survived unrelated notes only 27.7%, 40.1% and 23.4% of the time on average in the three models, and no model had more than 5 stubborn colours where 12 were needed.

### What the test cannot separate

**Knowing the answer, or knowing the name.** The stubborn files name famous places. The control files name invented towns. The slow runs could come from the model knowing the country, or from the name being familiar at all. The cause is not isolated. A run that would separate them uses familiar names that have no country attached, practised the same way. The log proposes a different one (the same famous places, with the rule pointing to another country) and notes that it adds a conflict of its own. Neither was run.

**Stubborn is not the same as hard to correct.** These facts survived unrelated notes. When a note named the place and gave another country, the three models followed the note 98.8%, 87.7% and 94.2% of the time.

Other limits: one kind of fact, one model family, one control run per deciding label, and a cap of 100 practice steps. The made-up world's memory was put there by the same kind of training as the practice, which is not how a real model comes to know things.

## How far "written in advance" can be checked

The rules were written into a private note with time stamps, not into a public commit. No public record predates the runs. Their order rests on the project's own records: the time each log entry gives for itself, the send and finish times in the job ledger, and the last-changed times of the files. [PREREG.md](PREREG.md) lists those times and says what they do and do not show.

The same holds for every "written before" in this README, the rules of the made-up world and of the colours round included. Their times are the log's own, and the table of times in PREREG.md covers only the three-model test.

Changes made after the first version of the three-model rules, each flagged in the log when it was made:

- One validity condition was added after the first measurements and before any practice run was sent. It voided nothing.
- The practice runs were split into two waves, with a rule for sending the second.
- The weak arm was the agent's own addition, written into the first version as ranking last and outside the gate.

## What is in this repository

| Phase | Code | Results |
|---|---|---|
| Day one: two quick creativity tests on a 4-bit build of Qwen3-4B, run on the laptop | `forced_connection_test.py`, `idea_loop_test.py` | `results*.json`, `samples*.jsonl`, `run*.log`, `idea_loop_seed*.json`, `chart.html` |
| First pilot of the idea, started on the laptop | `hindsight_pilot.py` | `naive_*.log`, `naive_*.err` |
| The pilot on two rented GPUs (RunPod) | `hindsight_torch.py`, `hindsight_analyze.py`, `hindsight_cross_table.py`, `hindsight_chart.py` | `runs_torch/` |
| Diagnostics after the first outside review (RunPod) | `hindsight_diag.py`, `hindsight_pick_best.py`, `hindsight_diag_report.py`, `hindsight_diag_chart.py` | `runs_torch/diag_*` |
| The Modal round, 120 jobs: 105 in the made-up world and 15 in the colours round | `hindsight_lab.py`, `hindsight_modal.py`, `hindsight_launch.py`, `hindsight_specs.py`, `hindsight_real.py` (colours), `hindsight_lab_report.py`, `hindsight_table.py`, `hindsight_modal_chart.py` | `runs_modal/out/` (one folder per job), `runs_modal/specs/`, `runs_modal/ledger.json` |
| The three-model test, 15 jobs | the Modal round's scripts, with `hindsight_real.py` extended to countries, plus `hindsight_native.py` and `hindsight_native_chart.py` | `runs_modal/out/n1_*`, `n2a_*`, `n2b_*`, `runs_modal/native/`, `runs_modal/native_result.json` |
| Scored print-outs and the essay's numbers | `essay_data.py` | `results/` |

The written record:

- [LOG.md](LOG.md) is the working log, a cleaned copy of the private note the agent kept as it worked.
- [PREREG.md](PREREG.md) is the part of that log with the rules of the three-model test, with a table of times.
- [SANITIZATION.md](SANITIZATION.md) lists what was removed or changed for this release.
- [MANIFEST.tsv](MANIFEST.tsv) lists every original file with its size, last-changed time and checksum before release.

The chart pages (`runs_torch/*.html`, `runs_modal/*.html`) open in a browser straight from the folder.

## Check the numbers yourself

These commands read the saved run files and print the scores again. They need Python 3.10 or newer (tested with 3.12 and 3.15) and no packages. Nothing is sent anywhere and nothing is paid for.

```sh
python3 hindsight_native.py score      # the three-model test: every run, the gate per model, the combined line
python3 hindsight_native.py regress    # the colours screening reproduces the saved lists
python3 hindsight_table.py             # the made-up world and the colours round: every written rule with its count
python3 essay_data.py                  # the counts and chart data the essay uses
```

Their output is saved in `results/` (`native_score.txt`, `native_regress.txt`, `modal_table.txt`, `essay_counts.txt`), so a fresh run can be compared with it. The last line of `score` names the file it wrote and will show your own folder.

Two more commands need a package each. `python3 hindsight_native.py select` prints `results/native_select.txt` (again apart from the folder in its last line); it needs numpy and puts a new time stamp into `runs_modal/native_plan.json`. `python3 essay_data.py example` rebuilds `results/example_case.json` with the code the jobs used; it needs PyTorch.

Running the experiments again needs a GPU and, for the Modal scripts, a Modal account. Each script's header says what it does, how to run it and what it changes.

## How to read the log

- "I" is the agent. "Mahimn" is the person it reported to.
- Times are Toronto time on December 9 and in the first pilot, and UTC from the diagnostics round on.
- "The Mac" and "the test machine" are Mahimn's laptop. In code comments "this Mac" means the same, and "vault note" means the private note that LOG.md was made from.
- A "bare-facts" memory has only memorised the plain facts (the state after round 14). The "long rounds" are the four further rounds (15 to 18) that teach it to keep its answers with unrelated notes on the page.
- "Review" covers two things, and the log does not always say which. One is outside criticism that Mahimn passed on: the review of 2026-12-10 that led to the diagnostics, and "a second reviewer's note" before the three-model test. The other is the checks by the second AI model: the numbered "reviews of the plan" and "the reviewer model". The numbering is not consistent.
- "My standing rule" refers to two working rules stated in the entry "Diagnostics after the review": identical runs must agree within 5%, and a recipe is checked on at least two seeds.
- "This note" means the log itself.
- A few figures differ between entries for the same run. Seed 10's two slow controls are "54% and 59%" in one entry and 54.0% and 60.3% in the result files. Seed 1's best-surviving third in the colours round is 12% in one entry and 15% in another and in `results/modal_table.txt`. The log was left as written, and the result files are the reference.
- The related-work notes are working notes from a fast literature search. Where the log says a summary was not re-checked, treat it as unverified.

## What is not here

- Model weights. The scripts download [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) from Hugging Face, and the two laptop phases a 4-bit build, [mlx-community/Qwen3-4B-4bit](https://huggingface.co/mlx-community/Qwen3-4B-4bit). Each comes under the licence on its own page.
- Saved add-ons. 39 files from the RunPod rounds (5.4 GB) are left out. The add-ons trained on Modal stayed on the cloud volume the jobs used.
- Four saved billing read-outs and one lock file from the working folder.
- The private note itself and the script that cleaned it.

## Cost

Modal: 135 jobs, $69.75 by the job ledger, of which the three-model test was 15 jobs and $6.34 ([results/essay_counts.txt](results/essay_counts.txt)). RunPod: $7.83 for the first pilot and under $2 for the diagnostics ([LOG.md](LOG.md)). About $80 in all.

## Licence

MIT, see [LICENSE](LICENSE).
