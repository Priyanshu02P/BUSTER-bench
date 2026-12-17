# 11 · Spec card: 3.1 retrieved context and 3.3 two-pass (reconstructed)

**Why this file exists.** The notebooks `2_1`, `3_1` and `3_3` cite `instructions/09_spec_2.1_3.1_3.3.md` (sections 4, 5, 6). That file is **not in the repository zip of 2026-12-15** (number 09 is taken by the 4.1/4.2 spec). Everything below is read from the notebooks' own markdown and configuration cells (`indev/3_1_retrieved_context.ipynb`, `indev/3_3_two_pass.ipynb`, both unexecuted), not from the lost spec. Treat it as a working summary; if you still have the original, restore it as `09_spec_2.1_3.1_3.3.md` and prefer it. Section numbers (§5, §6) below are the notebooks' own citations.

**Status 2026-12-17: both notebooks were run** (3.1 on 2026-12-15, 3.3 on 2026-12-16) and now live in `notebooks/3_1` and `notebooks/3_3` with READMEs; see the "Executed" section at the end. The text below is the plan as reconstructed on 2026-12-15 and is kept for the record.

**Status 2026-12-15 (superseded):** both notebooks are written, **not run**, and still in `indev/` (git-ignored). Both restore the frozen 2.1 detector and dev ids from `notebooks/2_1/workspace`, so 2.1 had to run first (done).

## Shared set-up

- Model: Qwen2.5-3B-Instruct fp16 (`MODEL_KEY = "qwen2.5-3b"`), **3 shots in every arm** (`K_SHOTS = 3`, keeps `full` at about 9 to 10k tokens), each shot rendered in the same condition as the query. Format B (candidates in, role or NONE out).
- Serving ladder (all LLM calls): data-parallel, one fp16 replica per GPU, **replicas loaded one after the other** -> on OOM model-parallel (sticky downgrade; such runs carry tag `mp` and are compared only with runs on the same placement) -> single requests -> CPU offload -> marked failed. Shots are never dropped to make a prompt fit. Full tracebacks go to `artifacts/serving_logs/`.
- Evidence from 2.1 that decides the default: at about 6k-token prompts data-parallel crashed (`worker 0 failed`) and every LLM run of 2.1 ran model-parallel. **Set `PLACEMENT = "model"` in both notebooks** (they ship with `"auto"`); `BLOCK_DOCS = 1` as 2.1 did after its first attempt.
- Documents: 100 FOLD 5 report ids (`sample_ids.txt`); tuning only on FOLD 4 dev ids (`dev_ids.txt`). Paired bootstrap seed 13, superiority = +0.02 and CI lower bound > 0, non-inferiority epsilon = max(0.03, CI half-width).
- `ALLOW_UNREGISTERED = False`: the notebook writes its pre-registration, then **stops until you commit it**; re-clone and run again.
- Context knobs fixed by the spec, not tuned here: lead 150 words, retrieved top 3 outside sentences (about 150 words) by a deal-trigger score, random control with the same word budget (seed 13), full document capped at 3,000 words.

## 3.1 · Does deal-relevant context from outside the 500-word chunk fix the role?

| Item | Content |
|---|---|
| Primary task | **Oracle-span role assignment** (gold spans, Format B). Span errors cannot mask the effect; headroom is about 19 points (2.1's S4 scores 0.81 without any context). It leaks the spans, so absolute levels are not performance. |
| Conditions | `isolated`, `lead`, `retrieved`, `random` (length-matched control), `full` (whole document, chunk marked) |
| Second arm | Realistic: frozen 2.1 detector (window 200, threshold 0.3) instead of gold spans; conditions `isolated` and `retrieved` |
| H3.1a (primary) | `retrieved` beats `isolated` on typed F1 (point >= +0.02, CI lower bound > 0) |
| H3.1b | gain is content, not length: `retrieved` beats `random` (only if H3.1a holds) |
| H3.1c | `retrieved` non-inferior to `full` (CI lower bound > -epsilon) at <= 50% of the tokens |
| Gates | G0 long-prompt probe (6k, 10k, 15k, 20k tokens; about 10 min; skipped if `artifacts/g0_probe.json` exists); G1 CPU facts, switches to model-parallel by itself if `full` cannot be served data-parallel |
| Writes | `3.1_summary.json`, the five oracle runs, realistic runs. **3.3 restores the `isolated` oracle run as its control T0, so commit 3.1's workspace before 3.3.** |

**Research-guide note.** 2.1 shows the big losses are NONE handling (-46.6 points with perfect recall) and missed spans (-12.4), not role assignment given the span. 3.1's oracle arm attacks the 19-point remainder; its **realistic arm** is the part that bears on the main bottleneck. Run both (they are in one notebook) but read the realistic arm first.

## 3.3 · Two-pass: deal tuple first, then tag

| Item | Content |
|---|---|
| Idea | Pass 1 reads the document once and writes the deal as a tuple (buyer, target, seller names copied from the text); pass 2 labels candidates chunk by chunk with the tuple as a hint ("may contain errors"). Pass-1 output is a set of strings per document, so it is **not subject to the 0.483 Format A propagation cap**. |
| Pass-1 input | first 150 words + the 3 best deal sentences of the rest (= 3.1 `lead` + `retrieved`); 3 pass-1 shots |
| Arms | T0 = 3.1 `isolated` oracle run (control, must be on the same placement); T-gold (gold spans + GOLD tuple); stage-1: T0 vs T-pred (frozen detector + predicted tuple); optional (`RUN_OPTIONAL = False`): T-gold-s1, T-pred-gold, about 45 min each |
| Kill-switch | If T-gold - T0 < +0.02 the notebook stops and reports **H3.3 NOT SUPPORTED (oracle bound)** without running pass 1. T-gold is an inflated upper bound (the hint nearly spells the answer); a pass proves little. |
| H3.3a (primary) | T-pred beats T0 on typed mention F1 with stage-1 spans (superiority rule as above) |
| H3.3b | pass-1 tuples at least as accurate as tuples derived from Format A, Format B and RoBERTa predictions (epsilon = max(0.03, CI half-width)); RoBERTa comparators: seeds 13, 21, 42 at 100 training documents |
| H3.3c | descriptive: how often T-pred is wrong when the pass-1 tuple was wrong vs right |
| CPU check first | Score saved Format A, Format B and RoBERTa runs under the deal-tuple metric (`utils/deal_metric.py`). If Format A already matches RoBERTa at tuple level, the LLM's deficit is a propagation artefact and pass 1's motivation changes (4.2 already points that way: a perfect Format A scores D1 0.994). |
| Known mismatch | Shots always carry their GOLD tuple, while test-time hints are predicted tuples (stated in the pre-registration). |

## Recommended code and notebook changes (listed, not made)

1. `3_1` and `3_3`: `PLACEMENT = "model"`, `BLOCK_DOCS = 1` (what 2.1 settled on after its first attempt). Keep `RUN_PROBE = True` once in 3.1 and **commit `artifacts/g0_probe.json`** this time (2.1's was lost).
2. `NoneAwareBank`, `probe_long_prompts`, `require_free_gpus` are defined inside each notebook (2.1, 3.1, 3.3 contain copies). Move them to `utils/` so the three cannot drift; not verified that the copies are identical.
3. Pass the 3.1 `isolated` run's placement into 3.3 automatically (today a manual setting that must match).
4. Use one chunking for the detector and the LLM (2.1 left detector windows of 150 to 200 words against 500-word LLM chunks).

## Executed (added 2026-12-17): what actually ran, and where it departed from the plan above

| Item | Plan (card above) | What ran |
|---|---|---|
| 3.1 precision and placement | fp16, `PLACEMENT = "model"` recommended | **bitsandbytes NF4 4-bit weights, fp16 compute, model-parallel**, chosen for the 10k-token `full` condition ("hardware accommodation"); tag `-nf4-mp` |
| 3.1 registration | `ALLOW_UNREGISTERED = False`, commit prereg first | **`ALLOW_UNREGISTERED = True`**: exploratory, prereg written at run time |
| 3.1 G0 probe | commit `g0_probe.json` | committed; 512 to 7,880-token prompts served, 10,000 failed (OOM, peak 14.28 GiB); G1 passed (7,880 >= 6,099 p99 of `full`) |
| 3.1 shots | same shots rendered in each condition | the same three **isolated** shots in every arm; only the query gets context (a stricter control than the card) |
| 3.3 precision and placement | same as 3.1's isolated run | **fp16, `auto` (stayed data-parallel)**; 3.3 re-ran its own `isolated` oracle control (`..._ctx-isolated-oracle`) instead of restoring 3.1's NF4 run, so the two notebooks use different set-ups |
| 3.3 optional arms | `RUN_OPTIONAL = False` | not run |
| Results | | 3.1: H3.1a/b NOT SUPPORTED, H3.1c UNDECIDED, realistic arm -2.2 [-4.1, -0.4]. 3.3: kill-switch passed (+6.7 [+2.3, +11.1]), H3.3a SUPPORTED marginal (+2.8 [+0.0, +5.9]), H3.3b SUPPORTED, retro Format A - RoBERTa n=100 +14.2 [+8.2, +20.5] |

The "research-guide note" above (read the realistic arm first) was right: the oracle arm showed nothing, and the realistic arm showed harm. The 19-point headroom statement referred to a 5-shot fp16 reference and does not describe the 3-shot NF4 baseline (0.610).
