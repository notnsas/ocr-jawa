# Agent rules for this project

## Hard rule: do only what was asked

1. **Never start work that was not explicitly requested.** If it looks useful but
   the user did not ask for it, propose it — do not do it.
2. **Ask before doing, then wait for confirmation.** For anything that is not a
   direct, literal continuation of the current request (installing software,
   downloading datasets, generating data, training, deleting files, rewriting
   code paths), ask a short question and stop.
3. **No answer means no.** If the user does not confirm, or says no, or changes
   the subject, do not proceed with that action. Do not treat silence or a
   partial reply as approval.
4. **Scope discipline.** Touch only the files named or implied by the request.
   Do not "while I'm here" refactor, rename, clean up, or add options.
5. If a task turns out to need extra steps the user has not approved (an
   install, a long download, a multi-hour run), stop and ask first.

## Reporting

- State clearly what was done, what was checked, and what was **not** done.
- Never report a number as a result without saying which data and which metric
  produced it.
- Training runs must log their full configuration (data, augmentation, vocab,
  warm start) into the log file and a `run_config_*.json` next to the weights.

## Locked train/validation/test split

The split is **frozen** and must not be re-derived per notebook version. One file
per version records it:

- `data/splits/split_v6_4.json` — seed 2026, ratios 75/10/15, plus the sorted
  unique transcriptions that belong to `train`, `val`, `test`.
- The notebook recomputes the split from the seed and **asserts** it equals that
  file. If the assert fires, the data or the seed changed: stop and investigate,
  do not "fix" it by deleting the file.
- Because the split is defined on the set of unique transcriptions (not row
  numbers), it is identical on any machine, including Colab.
- New data (a new manual folder, more lines) never reuses an existing test line:
  a transcription that is already in `test` stays in `test`, so later versions
  (v6.5, v6.6, ...) keep reporting on the same held-out lines.
- `scripts/make_split_v6_4.py` regenerates the file from scratch. Re-running it
  is only correct when the real-data pool intentionally changes.

**Never** move a line from `test` into `train` or `val`, and never train on
validation rows: the val set is used for checkpoint selection (early stopping),
the test set is touched exactly once, in the last cell.

## Live log while a run is training

The headless runner writes everything to `log/notebook_v6_4.log`. To watch it
live from PowerShell:

```powershell
Get-Content D:\Code\Kuliah\CNN\ocr-aksara\log\notebook_v6_4.log -Wait -Tail 40
```

Use the absolute path: a PowerShell window that starts in `C:\Users\<name>`
cannot resolve `log\...` and fails with "Cannot find path". Anything that hides the
test numbers is applied only when `AKSARA_HIDE_TEST=1` is set, so a plain
`tail`/`Get-Content` of this log shows validation numbers but masked test numbers.

or from Git Bash:

```bash
tail -f log/notebook_v6_4.log
```

Starting a run:

```bash
AKSARA_HIDE_TEST=1 nohup /d/anaconda3/envs/deeplearning/python.exe \
    scripts/run_notebook_v6_4.py > /dev/null 2>&1 &
```

Do **not** redirect stdout into `log/notebook_v6_4.log`: the runner already tees
its output into that file, so redirecting into the same path writes every line
twice and the two writers cut each other's lines. Send stdout to `/dev/null` (or
to a different file) and let the runner own the log.

The run is safe to interrupt: `CELL 11`/`CELL 12` resume from
`models/models_v6_4/latest_*.pth` and continue from the next epoch.

## Test-set numbers: hidden in the live log, shown in the notebook

`TAMPILKAN_HASIL_TEST` is set from the environment variable `AKSARA_HIDE_TEST`:

- headless run (`AKSARA_HIDE_TEST=1`, the way the live log is produced): the test
  numbers are printed as `**.** (disamarkan)` so they cannot influence modelling
  decisions while looking at the log;
- opened in Colab/Jupyter (variable unset): the real test numbers print normally.

Same code, same numbers — only the on-screen rendering differs. Do not "fix" the
masking by editing the cell while working on the model.
