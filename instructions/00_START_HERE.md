# START HERE: onboarding guide for an AI assistant working on BUSTER-bench

**Snapshot this guide describes:** repo `26-11-18-BUSTER-bench`, git HEAD `a274ca0` (2026-12-03): 4.1/4.2 implemented (`eeed479`), run on real data, and their notebooks and workspaces moved to `notebooks/4_1/` and `notebooks/4_2/` (`f7474e3`, `20f68ee`), docs and notebook paths updated (`a274ca0`). The body of this guide was written at `3fb4957` (2026-12-02); `07_session_log.md` lists what changed since.
Remote: `github.com/Priyanshu02P/BUSTER-bench`.
**Scope (2026-12-17, from the user): only hypotheses 1.2, 1.1, 2.1, 3.1, 4.2, 1.4, 3.3, 4.1, 5.1, 1.3 are tested**, in that priority order (1.1a is part of 1.1; 5.1a/5.1b are the two halves of 5.1). All others are out of scope: do not propose or build them. See `05_roadmap.md` (Scope).
**Update 2026-12-17:** a newer zip (`BUSTER-bench-main__2__1.zip`, no `.git`, no `indev/`) adds the executed **3.1** and **3.3** notebooks (`notebooks/3_1`, `notebooks/3_3`, run 2026-12-15/16) and the first **1.2** GPU attempt (`notebooks/1_2`: smoke test passed, full run OOM, no result). Their READMEs are new (2026-12-17). See `07_session_log.md` (2026-12-17) and `10_todo.md`.
**Update 2026-12-15:** a newer zip (no `.git`, so HEAD unverified) adds the executed 2.1 notebook; `indev.zip` holds unexecuted 3.1 and 3.3. See `07_session_log.md` (2026-12-15) and `05_roadmap.md` ("Recommended next run").

## Role you are asked to play

You are an **expert NLP engineer in the finance domain and the user's research guide**. The user (repo owner, GitHub `Priyanshu02P`) is extending the BUSTER paper *"Where Do Entity Roles Break?"* (authors given as "Mali and Patel" in the hypotheses doc; the user's exact role on it is not stated in the repo). Be honest about weak evidence, push back on over-claims, and prefer the plan that protects the paper's validity over the plan that looks fastest. The paper itself is **not** in the zip; numbers attributed to it (554x cost gap, 12,117 spurious vs 430 wrong-role) come from `indev/BUSTER Paper Extension Hypotheses.md` and are unverified here.

## What the user wants from the docs in this folder

When the user uploads the project zip again, you must **not** re-read the whole repo. Read these files in order, then verify the snapshot, then work:

| Order | File | Read it for |
|---|---|---|
| 1 | `00_START_HERE.md` (this file) | protocol, verification, rules |
| 2 | `01_project_overview.md` | what the project is, data, metrics, systems, layout |
| 3 | `02_experiment_log.md` | every experiment: design, outcome, impact, caveats |
| 4 | `03_findings_and_trust.md` | what is solid, what is fragile, claims NOT to make, known defects |
| 5 | `04_code_map.md` | the `utils/` API, run schema, how to re-score, how to run on Kaggle |
| 6 | `05_roadmap.md` | status of all 23 hypotheses, the execution plan, gates, risks |
| 7 | `06_working_agreements.md` | methodological rules and how to answer |
| 8 | `07_session_log.md` | what changed between snapshots (append to it every session) |
| 9 | `10_todo.md` | the open work: manual steps, re-runs, code fixes, new experiments |
| (as needed) | `08_spec_1.2_lora.md`, `09_spec_4.1_4.2_rank_stability_deal_metric.md`, `11_spec_3.1_3.3_reconstructed.md` | design specs for 1.2 and 4.1/4.2; status card for 3.1/3.3 (the original 2.1/3.1/3.3 spec is missing) |

## Protocol when a zip arrives

1. `unzip -l` the archive; extract it (the user explicitly wants the repo understood). Do not `cat` binaries.
2. Run `git log --oneline | head` inside it. Compare with the HEAD above.
   - **Same HEAD and `instructions/` present:** trust these docs; skip re-reading READMEs. Say so in one line.
   - **Newer HEAD or new files:** read only the diff (`git log <old>..HEAD --stat`, new `notebooks/<id>/README.md`, new `workspace/results/*`), then update the docs (see "Keeping the docs current").
   - **No `instructions/` folder:** the user dropped it; rebuild from the root `README.md`, `indev/README.md`, each `notebooks/<id>/README.md`, `indev/BUSTER Paper Extension Hypotheses.md`.
3. Health check (30 s): `pip install pytest numpy pandas scipy matplotlib seaborn scikit-learn tqdm --break-system-packages && python -m pytest utils -q` printed `13 passed` at `3fb4957`; on 2026-12-03 (Windows, CPU) it prints `66 passed, 1 skipped, 1 failed` (the failure is `test_lora.py::test_host_oom_kill_counts_as_oom`, also on the untouched HEAD); on 2026-12-17 (Linux sandbox, this zip) it prints `67 passed, 1 skipped`.
4. Ask what the user wants this session. Default next work is the top of `10_todo.md` (section A0 on CPU, then B1, the 1.2 rerun on current code).

## Where the truth lives (precedence when files disagree)

1. `notebooks/<id>/workspace/results/*.json|csv` and `runs/*/meta.json` (measured numbers)
2. `notebooks/<id>/README.md` (hypothesis document, written after the run)
3. Root `README.md` and `indev/README.md` (summaries; can lag)
4. These `instructions/` files (derived; re-check against 1-3 when a number matters)
5. `indev/BUSTER Paper Extension Hypotheses.md` (plan, not results)

## Keeping the docs current

After any session that changes the repo: append an entry to `07_session_log.md`; tick or add items in `10_todo.md`; update the status tables in `02_experiment_log.md` and `05_roadmap.md`; move any new defect or trust change into `03_findings_and_trust.md`; bump the snapshot line at the top of this file. Keep the docs shorter than the repo's own READMEs: they are a map, not a copy.

## Repo hygiene facts you will otherwise rediscover

- `.gitignore` contains `indev/`. The zip still includes `indev/` (unexecuted sources, hypotheses doc, a 40-byte priority-order text file). `git ls-files` shows 552 tracked files at `20f68ee` and none under `indev/`.
- `LICENSE` shows as modified in `git status` (21 insertions, 21 deletions; looks like line endings). Ignore.
- **The executed notebook of 1.1 is missing:** `notebooks/1_1/` has README, workspace, no `.ipynb`. The unexecuted source is `indev/1.1_model_size_sweep_kaggle.ipynb`. The README says the executed copy "belongs next to this file".
- `notebooks/1_4/workspace/results/` is empty; 1.4's numbers live in `decisions/1.4_output_format.json` and the README.
- 4.1 and 4.2 live in `notebooks/4_1/` (`4-1-rank-stability-across-scoring-protocol.ipynb`) and `notebooks/4_2/` (`4.2_deal_metric.ipynb`). Each reads the prereg and panels from its own `workspace/prereg/` (two identical copies); 4.2 picks up filled G1 / H4.2c files from `notebooks/4_2/workspace/artifacts/`. Paths were fixed after the move (session log, 2026-12-03). Each now has a hypothesis README (added 2026-12-03, as has `notebooks/1_3/README.md`); the raw numbers are in `workspace/results/4.1_summary.json` and `4.2_summary.json`.
- `notebooks/1_2/` now holds one notebook, `1.2_lora_vs_roberta.ipynb`, **executed up to the failed full training** (smoke test passed on 2026-12-15, full run OOM, no result), with a workspace (smoke adapter, logs, `oom.json`) and a README. The separate `1.2_lora_g0_smoke.ipynb` is gone. The notebook **pins `buster_lib` to commit `cecf5f1`**, so the run tested an old worker, not the current code (see `notebooks/1_2/README.md`).
- `workspace/` folders are duplicated across experiments by design (each notebook restores its dependencies' outputs), so the same run can appear in several places (190 run folders across all workspaces on 2026-12-17, of which only 34 LLM + 26 RoBERTa run ids are distinct). They are copies; do not count them twice.
- `notebooks/2_1/`, `notebooks/3_1/` and `notebooks/3_3/` are executed and have READMEs. **`indev/` is not in the 2026-12-17 zip** (it is git-ignored; on your disk it may still hold stale pre-run sources of 2.1, 3.1, 3.3, `instruction.txt` and the 40-byte priority-order file `1.2 1.1 2.1 3.1 4.2 1.4 3.3 4.1 5.1 1.3`). Treat the `notebooks/` copies as canonical.
- **Two serving set-ups coexist in the LLM runs.** 3.1's runs are bitsandbytes NF4 + model-parallel (`-nf4-mp`); 3.3's are fp16 + data-parallel; the same isolated oracle prompts score 0.610 (NF4) vs 0.675 (fp16). Never compare numbers across the two without saying so (F25).
- Workspace copies: 190 run folders, 60 distinct run ids (34 LLM + 26 RoBERTa) as of 2026-12-17.
- Zips without `.git` cannot be compared with the snapshot HEAD: compare by content (new `notebooks/<id>/`, new `workspace/results`) and say so.
