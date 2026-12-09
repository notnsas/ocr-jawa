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
