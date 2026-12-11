# What was changed for this release

The project ran in a private working folder on Mahimn's laptop. This file lists every difference between that folder and this repository, and the checks made before it was published.

## Original files

The working folder held 1,435 project files: code, logs, result files and chart pages. That count leaves out saved model add-ons, the Python environment and caches.

- 1,430 of them are here.
- 1,413 are byte-for-byte identical to the originals.
- 17 were edited, 153 lines in all. Every edit is listed below.

[MANIFEST.tsv](MANIFEST.tsv) has one row per original file: its size, its last-changed time (UTC) and its SHA-256 checksum before release, and whether the copy here is "identical" or "edited for release". This prints how many identical files fail to match their checksum (it should print 0):

```sh
python3 - <<'EOF'
import csv, hashlib, pathlib
rows = list(csv.DictReader(open("MANIFEST.tsv"), delimiter="\t"))
same = [r for r in rows if r["released_copy"] == "identical"]
bad = [r["path"] for r in same if hashlib.sha256(pathlib.Path(r["path"]).read_bytes()).hexdigest() != r["sha256_original"]]
print(len(rows), "files listed;", len(same), "marked identical;", len(bad), "of those do not match")
EOF
```

Run it before `python3 hindsight_native.py select`, which puts a new time stamp into `runs_modal/native_plan.json`.

## The 17 edited files

Each edit removes a local path or an id. No number, result or rule was touched.

| Files | What changed |
|---|---|
| `forced_connection_test.py`, `idea_loop_test.py`, `hindsight_pilot.py`, `hindsight_analyze.py`, `hindsight_chart.py`, `hindsight_cross_table.py`, `hindsight_diag_chart.py`, `hindsight_diag_report.py` | One line in the header of each: `cd` followed by the private folder's path became `cd <this folder>`. |
| `hindsight_launch.py` | Three header lines: the full path of the Python program became `python`. |
| `hindsight_lab_report.py`, `hindsight_native.py` | One line each: the full path of the Modal command-line tool became `"modal"`. |
| `runs_torch/analysis_seed1_only.txt`, `runs_torch/analysis_seeds_1_5_7.txt`, `runs_torch/diag_report_runpod.txt` | The last line of each print-out, "summary written to" and a full path, now gives the path inside this repository. |
| `runs_torch/diag_summary.json` | The field `"source"`, a full path, became `"runs_torch"`. |
| `runs_torch/diag_pod2_a40/queueB.sh` | A rented machine's id in a comment became `[id removed]`. |
| `runs_modal/ledger.json` | The 135 `call_id` values, Modal's ids for the jobs, became `"[removed]"`. Job names, times, seconds and rates are unchanged. |

## Left out

- **Five original files.** `runs_modal/peek/billing_2335.json`, `billing_today.json`, `billing_yesterday.json` and the empty `billing_2335.err` are saved read-outs of the Modal account's bill. The amounts that belong to this project are quoted in [LOG.md](LOG.md). `runs_modal/ledger.lock` is an empty lock file.
- **Saved add-ons from the RunPod rounds.** 39 files, 5.4 GB. They were never part of the 1,435.
- **Add-ons trained on Modal.** They were never downloaded. They are on the cloud volume the jobs used.
- **The private note** that [LOG.md](LOG.md) was made from, the script that cleaned it, and the scripts that built the essay page.

## Files written for the release

18 files are new: `README.md`, `SANITIZATION.md`, `LICENSE`, `.gitignore`, `LOG.md`, `PREREG.md`, `MANIFEST.tsv`, `essay_data.py`, the seven files in `results/` and the three figures in `docs/`.

- `results/native_score.txt`, `native_regress.txt`, `native_select.txt` and `modal_table.txt` are the print-outs of the scoring scripts. Two of them end with a line naming a file the command wrote; its full local path was shortened to the path inside this repository.
- `results/essay_counts.txt` and `essay_data.json` are written by `essay_data.py` from the saved run files.
- `results/example_case.json` is written by `python essay_data.py example`, which rebuilds one practice file with the code the jobs used. It needs PyTorch.
- The figures in `docs/` are screenshots of the essay's charts, which are drawn from `results/essay_data.json`.

## How the log was cleaned

[LOG.md](LOG.md) is the private note with these changes:

- The settings block at the top of the note (4 lines) was dropped, and a header was added that says what the file is and how to read its times.
- The note was cut where the research ended. The 33 lines after that point are about stopping the spending, a change to the agent's own working rules, removing two downloaded models from rented storage, and starting this release.
- 42 passages were replaced with neutral wording, each matched exactly once: 5 about the laptop, 13 about account balances, login set-up and machine ids, 4 naming local folders, 11 that quoted messages or the agent's private instruction file word for word (now paraphrased), and 9 that mentioned other projects in the same accounts.
- Two patterns were replaced wherever they occurred: the working folder's path (2 places) and rented machine ids (3 places).
- One note in square brackets was added beside a quotation in the related-work notes. The log's sentence had attached the quoted word to a wider claim than its source makes, and the note gives the source's own sentence.

The script that does this stops without writing if a passage is not found exactly once, or if any of a list of private strings is still present afterwards.

[PREREG.md](PREREG.md) is one unbroken slice of the cleaned log, 154 lines, with a header and a table of times added. The times in the table are read by the script from the job ledger and the manifest.

## Checks made before publishing

Only checks that finished are listed.

1. **Pattern scan of every file.** 1,445 text files were searched for home-folder paths, the working folder's name, email addresses, rented-machine ids, Modal ids, the usual key and token formats, private-key blocks and IP addresses. No match. The three figures are images and were not searched.
2. **Secret scanner.** gitleaks 8.30.1, default rules, run over the whole folder: no leaks found.
3. **A full read of the log.** Two AI reading passes covered [LOG.md](LOG.md) from the first line to the last, looking for names of private people, account or workspace names, keys, balance figures, unrelated projects and messages quoted word for word. They found none. What they flagged as unclear to an outside reader is explained in the README under "How to read the log".
4. **Two quotations checked against their public pages.** One was accurate. The other is the one that got the bracketed note.
5. **The offline commands.** `hindsight_native.py score`, `hindsight_native.py regress`, `hindsight_table.py` and `essay_data.py` were run in a copy of this folder with Python 3.12 and 3.15. Each reproduced its saved print-out, apart from the path in the last line of `score`.

No check can prove that nothing private is left. If you find something that should not be here, please open an issue.
