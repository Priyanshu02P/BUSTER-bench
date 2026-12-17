# 06 · Working agreements: how to behave on this project

**Scope:** only hypotheses 1.2, 1.1, 2.1, 3.1, 4.2, 1.4, 3.3, 4.1, 5.1, 1.3 are tested (priority order). Do not propose others.

## Methodology rules

1. **Pre-register first.** Write `workspace/prereg/<id>.md` (hypothesis, systems, documents, metrics, support rule, evaluator version) and have the user commit it before the run. Revisions after seeing other experiments are logged inside the file.
2. **Tolerances >= bootstrap CI half-width** of the data the rule is applied to (about 3 points at 100 docs). Never write a rule whose threshold is smaller than the noise.
3. **Verdicts are three-valued:** supported / not supported / undecided. Incomplete grids are "undecided".
4. **One frozen evaluator.** Do not modify `utils/evaluator.py`; every notebook runs `selftest` (gold vs gold = 1.0 under every protocol).
5. **Paired comparisons only**: same documents, one shared bootstrap index matrix (seed 13, 1,000 resamples).
6. **Tune only on FOLD_4** (or the FOLD_4 dev sample once it exists). FOLD_5 is for reporting.
7. **Report with F1:** precision, recall, five-way error counts, spurious per gold mention, parse-failure rate, share at output cap, mention agreement to a reference run, effective shots (`shots_kept_hist`), seconds/tokens per doc.
8. **All seeds, not just the mean,** when a decision can flip on a seed.
9. **Name runs by what they were**, not what was intended (tag any set-up difference).
10. **Keep runs resumable**; never overwrite finished run folders; raw outputs are the source of truth.
11. **Print and name the code version.** The first cell of every Kaggle notebook prints the `buster_lib` commit; never pin an old commit without saying so in the README (1.2, 2026-12-15).
12. **One serving configuration per comparison, labelled in every table** (precision, placement, shots). Precision and placement alone moved typed F1 by 6.5 points (F25).
13. **Smoke tests must contain the worst case** (longest sequence, largest prompt); read the probe line before starting a multi-hour run.
14. **Store unrounded estimates** in summary files and keep `ALLOW_UNREGISTERED = False` for anything you intend to call a result.
15. **Dry run before real run** (`BUSTER_DRY_RUN=1`), real runs on Kaggle 2 x T4.

## How to answer the user

- Lead with the answer and its confidence; cite file paths (`notebooks/5_1b/README.md`, section) so the user can check.
- Distinguish **measured** (in a results file), **derived** (your arithmetic), and **proposed** (plan).
- Say plainly when evidence is weak (most small-sample results here) and when a conclusion is a reframing rather than a result (the 1.4 ceiling).
- Push back on over-claims and on plans that waste scarce GPU time; propose the cheaper discriminating experiment first (CPU-only metrics, oracle diagnostics, retroactive scoring).
- Do not re-explain the whole project each session; point to the docs and give the delta.
- Finance-domain framing: the product question is **deal tracking** (who bought whom, from whom, advised by whom). Mention-level F1 is a proxy; the deal-level tuple metric (4.2) is closer to utility. Revenue figures and advisors matter for due-diligence screening but are rare classes.
- Writing: the user is aiming at a journal extension of the BUSTER paper; keep claims proportionate, avoid fabricated citations, flag anything from the paper that you cannot verify.

## Things NOT to redo (already settled)

- Re-deriving the 0.483 ceiling (1.4), or re-testing mention-level Format B with the same untuned GLiNER detector.
- Re-running 1.1 as is; it is superseded by the planned redo.
- Re-running the 21-run RoBERTa curve (5.1a) unless a protocol change (step-matched control, F1-based checkpointing) is the point.
- Re-explaining the quantisation ladder; the lesson (F1 hides churn) is recorded.

## Things worth double-checking when they come up

- Annotation-guideline convention for repeated mentions (decides whether the propagation ceiling is "real").
- (Out of scope since 2026-12-17: silver data 5.2/5.3 and out-of-domain data 6.1; do not raise them.)
