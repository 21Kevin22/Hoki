# Project as Code (PaC) for next_hidden

Following the PaC idea (Qiita, kumai_yu, 2025-03-17): keep the project's knowledge in version-controlled, AI-readable files,
in three layers, so people and agents (the `.claude/agents/` monitor / analyst / verifier / writer) work from one source.

| layer | file | role | who edits |
|---|---|---|---|
| 3 Concept | `concept.md` | the research question, claims, scope, what counts as success | Kevin (agents propose) |
| 1 Definition | `experiments.yaml`, `rules.yaml` | every experiment (conditions, run dirs, n, primary tests, status, result, commit) and the standing rules | agents, after each prereg / result |
| 2 Facade | `status.md` (generated) | progress table for people: planned vs finished runs per condition, results | `python pac/build_status.py` |

Loop: concept (3) -> written into PREREG_main.md + experiments.yaml (1) -> status.md / slides (2) -> Kevin checks against intent (3).
PREREG_main.md and RESULTS_main.md stay the authoritative long-form records; `experiments.yaml` is the machine-readable index of them.
