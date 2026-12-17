// All values below are transcribed from the repository (READMEs, docs/, instructions/).
// Edit this file to update the site; components only render what is here.

export const REPO_URL = 'https://github.com/Priyanshu02P/BUSTER-bench'
export const blob = (path: string) => `${REPO_URL}/blob/main/${path}`
export const tree = (path: string) => `${REPO_URL}/tree/main/${path}`

export const LAST_UPDATED = '2026-12-17'

export type VerdictValue = 'supported' | 'not-supported' | 'undecided' | 'no-result'
export type Registration = 'registered' | 'run-time' | 'exploratory'

export const VERDICT_LABEL: Record<VerdictValue, string> = {
  supported: 'Supported',
  'not-supported': 'Not supported',
  undecided: 'Undecided',
  'no-result': 'No result',
}

export const REGISTRATION_LABEL: Record<Registration, string> = {
  registered: 'Pre-registered',
  'run-time': 'Prereg written at run time',
  exploratory: 'Exploratory',
}

export type Figure = {
  src: string
  width: number
  height: number
  alt: string
  caption: string
  experiment: string
}

const BASE_PATH = process.env.NEXT_PUBLIC_BASE_PATH || ''

const fig = (
  name: string,
  width: number,
  height: number,
  experiment: string,
  alt: string,
  caption: string,
  ext = 'svg',
): Figure => ({ src: `${BASE_PATH}/figures/${name}.${ext}`, width, height, experiment, alt, caption })

export const FIGURES = {
  paired11: fig(
    '1.1_paired_vs_roberta', 641, 324, '1.1',
    'Paired typed-F1 differences between each Qwen2.5 size and RoBERTa, with 95% intervals, all well below zero',
    'Paired difference in typed F1 (LLM minus RoBERTa) on the same 100 documents, 95% bootstrap intervals. All intervals exclude zero.',
  ),
  errors11: fig(
    '1.1_errors_composition', 605, 286, '1.1',
    'Composition of errors by model size: spurious predictions dominate and grow with size',
    'Five-way error composition by system. Spurious predictions are the largest error type for every LLM size.',
  ),
  ladder11a: fig(
    '1.1a_precision_ladder', 821, 510, '1.1a',
    'Four panels: typed-F1 change and prediction drift versus fp16 for RoBERTa and Qwen2.5-3B at each precision',
    'Top: typed-F1 change versus fp16. Bottom: share of predictions that disagree with fp16. F1 barely moves except at FP4, while the 3B model disagrees with its own fp16 run on 56 to 75% of items.',
  ),
  cost13: fig(
    '1.3_cost_and_ratio', 929, 336, '1.3',
    'GPU-seconds per document for each serving arm and the cost ratio against GPU RoBERTa',
    'Cost per document and ratio to GPU RoBERTa for the HF serving arms. Both vLLM arms failed and are absent. One timing repeat only.',
  ),
  breakEven13: fig(
    '1.3_break_even', 677, 351, '1.3',
    'Break-even analysis of LLM serving cost versus encoder training plus inference cost',
    'Break-even between paying for encoder labelling/training and paying per document for LLM inference (HF arms only).',
  ),
  oracle14: fig(
    '1.4_oracle_ceiling_readme', 1720, 780, '1.4',
    'Bar chart: a perfect LLM scores 0.483 typed F1 when labels are expanded to all occurrences, and 0.996 when only gold spans are relabelled',
    'Exact micro-F1 of a perfect LLM under two propagation variants, full test fold (754 documents), 95% bootstrap intervals; dashed line = the 0.98 pre-registered rule. This is the figure the 1.4 README uses; the separately committed SVG variant clips the 0.48 bars off its zoomed axis, so it is not shown.',
    'png',
  ),
  format14: fig(
    '1.4_format_f1', 541, 227, '1.4',
    'Typed F1 of Format A, Format B with gold spans and Format B with detected spans',
    'Typed F1 by output format on 100 documents. Format B with gold spans leaks the answer and is an upper bound only.',
  ),
  arms21: fig(
    '2.1_arms_forest', 659, 339, '2.1',
    'Forest plot of paired differences for each 2.1 pipeline arm against Format A; the frozen arm interval crosses zero',
    'Paired difference in typed F1 for each arm against Format A (S0), 95% intervals. The frozen arm S3 crosses zero.',
  ),
  grid21: fig(
    '2.1_detector_grid', 498, 310, '2.1',
    'Detector threshold by window grid on the tuning fold',
    'Detector grid (threshold × window) evaluated on FOLD 4 only, used to freeze {win: 200, thr: 0.3} before the test runs.',
  ),
  conditions31: fig(
    '3.1_conditions_forest', 597, 339, '3.1',
    'Forest plot of context conditions against the isolated condition; no condition helps',
    'Context conditions versus isolated chunks, paired 95% intervals. Retrieved context does not help; in the realistic arm it hurts. Exploratory run.',
  ),
  arms33: fig(
    '3.3_arms_forest', 598, 296, '3.3',
    'Forest plot of two-pass arms against T0; T-pred interval touches zero',
    'Two-pass arms versus the single-pass baseline T0, paired 95% intervals. T-pred − T0 = +2.8 with a lower bound at +0.0.',
  ),
  bump41: fig(
    '4.1_rank_bump', 504, 360, '4.1',
    'Rank bump chart showing how eleven systems change rank across the exact, unique and partial protocols',
    'Ranks of the eleven Panel S systems under three scoring protocols. Crossing lines are order reversals.',
  ),
  contrasts41: fig(
    '4.1_top_contrasts', 576, 432, '4.1',
    'Largest protocol contrasts with intervals',
    'Largest protocol contrasts (difference under protocol X minus difference under protocol Y), 20,000 bootstrap draws, BH-corrected.',
  ),
  d1_42: fig(
    '4.2_d1_vs_exact', 432, 360, '4.2',
    'Scatter of deal-slot F1 (D1) against typed exact F1 per system',
    'Deal-slot F1 (D1) against typed exact F1. D1 ranks like typed unique (tau-b 0.89), not like exact (0.60).',
  ),
  learning51a: fig(
    '5.1a_learning_curve_f1', 605, 353, '5.1a',
    'RoBERTa typed F1 against training documents, three seeds',
    'RoBERTa-base learning curve, mean of three seeds with per-seed points, full test fold. Monotone from 0.000 (25 documents) to 0.709 (2,270).',
  ),
  variance51a: fig(
    '5.1a_variance_and_cost', 785, 281, '5.1a',
    'Left: seed-to-seed standard deviation of F1 by training size, peaking near 17 points at 50 documents. Right: training minutes per run',
    'Seed-to-seed standard deviation of typed F1 (left) and training wall-clock per run (right). Variability peaks at 50 to 100 documents, exactly where the crossover sits.',
  ),
  shots51b: fig(
    '5.1b_llm_shots_curve', 929, 324, '5.1b',
    'LLM typed F1 against number of shots for 0, 1, 3 and 5 shots',
    'Qwen2.5-3B typed F1 against shots (0, 1, 3, 5). The 10- and 20-shot levels did not run.',
  ),
  crossover51b: fig(
    '5.1b_crossover_forest', 605, 385, '5.1b',
    'Forest plot of RoBERTa minus 5-shot LLM by training size; negative at 25 and 50 documents, positive from 100',
    'RoBERTa − 5-shot LLM by training size (paired bootstrap, seed mean). Below zero at 25 and 50 documents, +10.0 [+6.1, +13.7] at 100.',
  ),
} satisfies Record<string, Figure>

export type Verdict = { hypothesis: string; value: VerdictValue; note?: string }

export type Experiment = {
  id: string
  thread: string
  title: string
  hypothesis: string
  status: string
  registration: Registration
  registrationNote: string
  setup: string
  sample: string
  compared: string
  result: string
  ci?: string
  verdicts: Verdict[]
  figures: Figure[]
  customChart?: 'lora-memory'
  docPath: string
}

export const EXPERIMENTS: Experiment[] = [
  {
    id: '1.4',
    thread: 'Why do LLMs fall short?',
    title: 'Does the output format cap LLM extraction?',
    hypothesis:
      'H1: collapsing to one label per (document, string) and expanding it to every occurrence caps typed F1 for a perfect LLM. H2: a mention-level output format raises typed F1 over text-and-label output.',
    status: 'Done',
    registration: 'registered',
    registrationNote: 'Pre-registration workspace/prereg/1.4.md.',
    setup: 'Perfect-LLM oracle on the full test fold; Qwen2.5-3B, 5-shot, one T4, about 5.5 GPU-hours.',
    sample: '754 documents (oracle); 100 documents (format comparison)',
    compared: 'Format A (text, label) vs Format B (mention-level) with gold spans and with GLiNER stage-1 spans',
    result:
      'A perfect LLM scores 0.483 typed F1 when labels are expanded to all occurrences (recall 0.991, precision 0.319; 8,754 spurious predictions). With expansion off the ceiling is 0.996. Format B with realistic spans is −3.5 points versus Format A.',
    ci: 'Ceiling 0.483 [0.470, 0.498]; Format B (detected) − A −3.5 [−6.6, −0.4]',
    verdicts: [
      { hypothesis: 'H1', value: 'supported' },
      { hypothesis: 'H2', value: 'not-supported' },
    ],
    figures: [FIGURES.oracle14, FIGURES.format14],
    docPath: 'notebooks/1_4/README.md',
  },
  {
    id: '1.1',
    thread: 'Why do LLMs fall short?',
    title: 'Does a bigger few-shot LLM close the gap to RoBERTa?',
    hypothesis:
      'H1.1: larger few-shot LLMs do not close the gap. Rule: typed F1 does not fall with size; 7B and 14B stay below RoBERTa; spurious predictions are the largest error type for every size.',
    status: 'Done (confounded)',
    registration: 'registered',
    registrationNote: 'Pre-registration workspace/prereg/1.1.md.',
    setup:
      'Qwen2.5-Instruct 3B (fp16), 7B and 14B (both 4-bit NF4), same prompts, 2 × T4. "5-shot" prompts kept 2 examples for 221 of 245 chunks because of a 3,072-token input cap.',
    sample: '100 test documents, 542 gold mentions',
    compared: 'Qwen2.5 3B / 7B / 14B vs RoBERTa-base trained on 2,270 documents',
    result:
      'Typed F1 0.217 / 0.217 / 0.246 vs 0.680 for RoBERTa. Size buys recall (0.34 → 0.59) but precision stays near 0.15, so spurious predictions grow with size.',
    ci: '14B − RoBERTa −43.4 [−47.1, −39.5]',
    verdicts: [
      {
        hypothesis: 'H1.1',
        value: 'supported',
        note: 'Under the written rule; size is confounded with precision and shot count.',
      },
    ],
    figures: [FIGURES.paired11, FIGURES.errors11],
    docPath: 'notebooks/1_1/README.md',
  },
  {
    id: '1.1a',
    thread: 'Why do LLMs fall short?',
    title: 'Does weight precision change the results?',
    hypothesis:
      'Per model: drift ordered noise ≤ int8 ≤ NF4; NF4 drift minus noise has a paired CI above 0; int8/NF4 typed F1 not above fp16 (and NF4 not above int8) by more than TOL = 0.005.',
    status: 'Done',
    registration: 'registered',
    registrationNote: 'Support rule pre-registered.',
    setup: 'Same model, only precision changes: fp32/fp16 (reference), int8, NF4, FP4, plus an identical-rerun noise arm.',
    sample: 'Qwen2.5-3B: 100 documents. RoBERTa-base: 754 documents (one checkpoint).',
    compared: 'fp16 vs int8 / NF4 / FP4 (RoBERTa int8 failed with a cuBLAS error)',
    result:
      '3B typed F1: 0.217 (fp16), 0.194 (int8), 0.212 (NF4), 0.160 (FP4). F1 barely moves, but mention agreement with fp16 falls to 44% (int8), 29% (NF4) and 26% (FP4). NF4 above int8 breaks the "no gain" condition.',
    ci: 'FP4 − fp16 −5.8 [−9.0, −2.7]; NF4 − fp16 −0.5 [−3.5, +2.9]',
    verdicts: [{ hypothesis: 'H1.1a', value: 'not-supported' }],
    figures: [FIGURES.ladder11a],
    docPath: 'notebooks/1_1a/README.md',
  },
  {
    id: '1.2',
    thread: 'Is the gap a training problem?',
    title: 'Does a LoRA-tuned LLM match RoBERTa on the same data?',
    hypothesis:
      'H1.2: a LoRA-tuned LLM trained on the same 2,270 documents matches or beats RoBERTa on ACQUIRED and SELLING typed F1, at a much higher cost.',
    status: 'Attempted, no result',
    registration: 'run-time',
    registrationNote: 'workspace/prereg/1.2.md was written at run time.',
    setup:
      'Qwen2.5-1.5B-Instruct, fp16 LoRA r=16, alpha=32, 2 × T4. Smoke test passed in model-parallel micro-batch 1; the full run ran out of memory in all four fallback attempts before the first optimizer step.',
    sample: 'Training: 5,678 chunks from folds 1–3 (longest 2,549 tokens). Nothing evaluated.',
    compared: 'Planned: LoRA LLM vs RoBERTa-base (not reached)',
    result:
      'No result. The notebook pinned stale commit cecf5f1, and the smoke test only saw sequences up to 1,835 tokens, so its memory gate could not catch the 2,549-token batch that failed.',
    verdicts: [{ hypothesis: 'H1.2', value: 'no-result', note: 'Not run to completion.' }],
    figures: [],
    customChart: 'lora-memory',
    docPath: 'notebooks/1_2/README.md',
  },
  {
    id: '1.3',
    thread: 'What does it cost?',
    title: 'Can modern serving make the LLM cost-competitive?',
    hypothesis:
      'Best non-inferior serving arm shrinks the LLM cost ratio to GPU RoBERTa by at least 10×, and the ratio stays above 10×, on both the fastest and slowest repeat.',
    status: 'Done (HF only)',
    registration: 'registered',
    registrationNote: 'Support rule pre-registered.',
    setup:
      'Qwen2.5-3B fp16, uncapped 5-shot Format A, served four ways: HF unbatched, HF batched, vLLM without and with prefix caching. Cost in GPU-seconds per document.',
    sample: '100 documents, one timing repeat',
    compared: 'HF unbatched vs HF batched (both vLLM arms failed: "data-parallel worker 0 failed")',
    result:
      'HF batching cuts the cost ratio from 1,672× to 928× against GPU RoBERTa (1.8× shrink) at equal quality. The 10× shrink condition fails.',
    ci: 'Not available (one repeat, zero-width range)',
    verdicts: [{ hypothesis: 'H1.3', value: 'not-supported', note: 'HF-only; says nothing about vLLM.' }],
    figures: [FIGURES.cost13, FIGURES.breakEven13],
    docPath: 'notebooks/1_3/README.md',
  },
  {
    id: '2.1',
    thread: 'Can a pipeline fix precision?',
    title: 'Does detect-then-type beat Format A?',
    hypothesis:
      'H2.1a: frozen arm S3 − Format A (S0) ≥ +2 points with CI lower bound > 0. H2.1b: spurious predictions per gold mention fall to ≤ 1.3.',
    status: 'Done',
    registration: 'registered',
    registrationNote: 'Detector and arm frozen on FOLD 4 (prereg/2.1_frozen.md) before the FOLD 5 runs.',
    setup:
      'GLiNER detector frozen at {win: 200, thr: 0.3}, then Qwen2.5-3B types the candidates. Arm S3 uses NONE-aware shots.',
    sample: '100 FOLD 5 documents (tuning on 100 FOLD 4 documents)',
    compared: 'S2 (plain shots), S3 (NONE-aware), S5 (gold ∪ distractors) vs Format A (S0)',
    result:
      'S3 scores 0.220 vs 0.216 for Format A: +0.4 points. Spurious predictions fall to 1.99 per gold mention (Format A 2.67) but stay above the 1.3 target.',
    ci: 'S3 − S0 +0.4 [−3.2, +3.8]; spurious/gold 1.99 [1.72, 2.30]',
    verdicts: [
      { hypothesis: 'H2.1a', value: 'undecided' },
      { hypothesis: 'H2.1b', value: 'not-supported' },
    ],
    figures: [FIGURES.arms21, FIGURES.grid21],
    docPath: 'notebooks/2_1/README.md',
  },
  {
    id: '3.1',
    thread: 'Does more context help?',
    title: 'Does retrieved deal context help a mention labeller?',
    hypothesis:
      'H3.1a: retrieved − isolated (oracle-span arm) ≥ +2 points with CI lower bound > 0. H3.1b: retrieved beats random text. H3.1c: retrieved is not worse than full context at ≤ half the tokens.',
    status: 'Done (exploratory)',
    registration: 'exploratory',
    registrationNote: 'Ran with ALLOW_UNREGISTERED = True; the prereg file was written by the notebook during the run.',
    setup: 'Qwen2.5-3B, NF4 weights with fp16 compute, Format B, 3 shots in every arm, frozen 2.1 detector for the realistic arm.',
    sample: '100 documents',
    compared: 'Isolated, lead, retrieved deal sentences, random length-matched text, full document',
    result:
      'Oracle arm typed F1: isolated 0.610, retrieved 0.577. In the realistic arm, context hurt: 0.198 → 0.176. Retrieved vs random text: −2.1 [−5.1, +1.1], no content effect.',
    ci: 'Retrieved − isolated −3.3 [−7.7, +1.1]; realistic −2.2 [−4.1, −0.4]',
    verdicts: [
      { hypothesis: 'H3.1a', value: 'not-supported' },
      { hypothesis: 'H3.1b', value: 'not-supported' },
      { hypothesis: 'H3.1c', value: 'undecided' },
    ],
    figures: [FIGURES.conditions31],
    docPath: 'notebooks/3_1/README.md',
  },
  {
    id: '3.3',
    thread: 'Does more context help?',
    title: 'Does a predicted deal tuple help two-pass labelling?',
    hypothesis:
      'H3.3a: T-pred − T0 on typed mention F1 ≥ +2 points with CI lower bound > 0. H3.3b: pass-1 tuple F1 is within tolerance of tuples from Format A, Format B and RoBERTa. Kill-switch: oracle bound below +2 stops the run.',
    status: 'Done',
    registration: 'registered',
    registrationNote: 'prereg/3.3.md written by the notebook before any LLM call of the run.',
    setup: 'Pass 1 predicts a (buyer, target, seller) tuple from the first 150 words; pass 2 labels mentions with that tuple as a hint.',
    sample: '100 documents',
    compared: 'T-pred and T-gold (oracle bound) vs T0 (3.1 isolated run)',
    result:
      'Kill-switch did not fire (oracle +6.7 [+2.3, +11.1]). T-pred adds +2.8 points (0.250 vs 0.222). Pass-1 deal tuples score 0.591 tuple F1.',
    ci: 'T-pred − T0 +2.8 [+0.0, +5.9]',
    verdicts: [
      { hypothesis: 'H3.3a', value: 'supported', note: 'Marginal: lower bound at +0.0.' },
      { hypothesis: 'H3.3b', value: 'supported' },
    ],
    figures: [FIGURES.arms33],
    docPath: 'notebooks/3_3/README.md',
  },
  {
    id: '4.1',
    thread: 'Does the metric decide the winner?',
    title: 'Does the scoring protocol change which system ranks higher?',
    hypothesis: 'H4.1a: changing the scoring protocol (exact, unique, partial) reverses system orders beyond resampling noise.',
    status: 'Done (CPU re-scoring)',
    registration: 'registered',
    registrationNote: 'Support rule pre-registered; the prereg file itself is marked DRAFT.',
    setup:
      'Eleven saved systems re-scored: eight Qwen runs and RoBERTa trained on 50, 100 and 250 documents. 55 system pairs × 3 protocol pairs = 165 contrasts, 20,000 bootstrap draws, BH q = 0.05.',
    sample: '100 documents, 11 systems',
    compared: 'Typed exact vs unique vs partial protocols',
    result:
      '20 of 165 contrasts are significant reversals; 19 involve unique, and 18 are an LLM vs small-data RoBERTa.',
    ci: 'Kendall tau-b exact–unique 0.64 [0.45, 0.75]',
    verdicts: [{ hypothesis: 'H4.1a', value: 'supported' }],
    figures: [FIGURES.bump41, FIGURES.contrasts41],
    docPath: 'notebooks/4_1/README.md',
  },
  {
    id: '4.2',
    thread: 'Does the metric decide the winner?',
    title: 'Does a deal-level tuple metric rank systems differently?',
    hypothesis: 'H4.2a: deal-slot F1 (D1) reverses system orders relative to typed mention protocols.',
    status: 'Done (partial)',
    registration: 'registered',
    registrationNote: 'Support rule pre-registered; the prereg file itself is marked DRAFT.',
    setup: 'deal_metric 1.0.0 applied to saved predictions; Family D metrics scored on Panel S.',
    sample: '100 documents (Panel S)',
    compared: 'D1 vs typed exact and typed unique',
    result:
      'D1 flips 9 pairs against exact but only 2 against unique. A perfect Format A LLM scores 0.483 exact but 0.994 D1: the 1.4 ceiling does not apply at deal level.',
    ci: 'tau-b D1–unique 0.89, D1–exact 0.60 (intervals not reported)',
    verdicts: [{ hypothesis: 'H4.2a', value: 'supported', note: 'Partial; D1 mostly re-expresses unique.' }],
    figures: [FIGURES.d1_42],
    docPath: 'notebooks/4_2/README.md',
  },
  {
    id: '5.1a',
    thread: 'How much labelled data does the encoder need?',
    title: 'Is the encoder learning curve monotone?',
    hypothesis: 'H5.1a-1: more training documents never lower typed F1 (read strictly: no tolerance was pre-registered).',
    status: 'Done',
    registration: 'run-time',
    registrationNote: 'prereg/5.1-encoder.md was written at run time.',
    setup: 'roberta-base, hyper-parameters fixed to the main run, nested subsets of 25 to 2,270 documents, seeds 13, 21 and 42 (21 runs).',
    sample: '754 test documents, 4,163 gold mentions',
    compared: 'Training sizes 25, 50, 100, 250, 500, 1,000, 2,270',
    result:
      'Mean typed F1 rises 0.000 → 0.111 → 0.322 → 0.434 → 0.639 → 0.699 → 0.709. At 100 documents the three seeds range from 0.238 to 0.483.',
    verdicts: [{ hypothesis: 'H5.1a-1', value: 'supported' }],
    figures: [FIGURES.learning51a, FIGURES.variance51a],
    docPath: 'notebooks/5_1a/README.md',
  },
  {
    id: '5.1b',
    thread: 'How much labelled data does the encoder need?',
    title: 'Where does RoBERTa overtake the few-shot LLM?',
    hypothesis:
      'H5.1: RoBERTa trained on 100 documents beats the 5-shot LLM (seed mean) and the LLM saturates by 10 shots.',
    status: 'Done (incomplete grid)',
    registration: 'registered',
    registrationNote: 'Support rule pre-registered and unchanged by the 2026-12-01 revision.',
    setup: 'Qwen2.5-3B fp16, uncapped Format A, 0/1/3/5 shots (10 and 20 did not run), paired against the 5.1a RoBERTa runs on the same documents.',
    sample: '100 documents, 542 gold mentions',
    compared: '5-shot LLM vs RoBERTa at each training size',
    result:
      'Condition 1 holds: RoBERTa at 100 documents is +10.0 points above the 5-shot LLM. Condition 2 could not be tested; the printed "saturation = 5" is a fall-back value, not an observation.',
    ci: 'RoBERTa@100 − LLM +10.0 [+6.1, +13.7]',
    verdicts: [{ hypothesis: 'H5.1', value: 'undecided', note: 'Second condition untested.' }],
    figures: [FIGURES.crossover51b, FIGURES.shots51b],
    docPath: 'notebooks/5_1b/README.md',
  },
]

export type Finding = {
  ids: string[]
  headline: string
  explanation: string
  result: string
  interpretation: string
  notEstablished: string
  verdict: VerdictValue
  verdictLabel: string
  figure: Figure
}

export const FINDINGS: Finding[] = [
  {
    ids: ['1.1'],
    headline: 'Scaling the few-shot LLM does not close the gap to a fine-tuned encoder.',
    explanation:
      'Qwen2.5 3B, 7B and 14B were run on the same 100 test documents as RoBERTa-base trained on all 2,270 training documents.',
    result: 'Typed F1 0.217 / 0.217 / 0.246 vs 0.680; 14B − RoBERTa −43.4 [−47.1, −39.5].',
    interpretation: 'A 43- to 46-point gap that 4.7× more parameters barely moves. Size buys recall, not precision.',
    notEstablished:
      'A clean size effect: 7B and 14B ran in 4-bit NF4 while 3B ran in fp16, and "5-shot" prompts mostly held 2 examples.',
    verdict: 'supported',
    verdictLabel: 'H1.1 supported, confounded',
    figure: FIGURES.paired11,
  },
  {
    ids: ['1.4'],
    headline: 'Label propagation caps a perfect LLM at 0.483 typed F1.',
    explanation:
      'The usual pipeline asks for (text, label) pairs and copies each label to every occurrence of the string. A perfect-LLM oracle measures what that step alone costs.',
    result: 'Ceiling 0.483 [0.470, 0.498], recall 0.991, precision 0.319; 8,754 spurious predictions on the test fold.',
    interpretation:
      'BUSTER annotators do not mark every occurrence of a name. Expanding to all occurrences is the cause; with expansion off the ceiling is 0.996.',
    notEstablished:
      'That a mention-level format fixes it: Format B with realistic spans was −3.5 [−6.6, −0.4] against Format A (H2 not supported).',
    verdict: 'supported',
    verdictLabel: 'H1 supported · H2 not supported',
    figure: FIGURES.oracle14,
  },
  {
    ids: ['1.1', '5.1b'],
    headline: 'The LLM problem is precision: more examples add spurious mentions faster than correct ones.',
    explanation: 'The five-way error breakdown separates correct, wrong-role, boundary, missed and spurious predictions.',
    result: '1.7 to 3.1 spurious predictions per gold mention for the LLMs vs 0.3 for RoBERTa. From 0 to 5 shots, recall rises 0.11 → 0.46 while spurious marks grow 425 → 1,447.',
    interpretation: 'Telling buyer from target and seller is not the main limit; finding the right occurrences is.',
    notEstablished: 'That more shots cannot help: 10- and 20-shot levels did not run.',
    verdict: 'supported',
    verdictLabel: 'Descriptive',
    figure: FIGURES.errors11,
  },
  {
    ids: ['5.1a', '5.1b'],
    headline: 'RoBERTa overtakes the 5-shot LLM between 50 and 100 training documents, and the exact point depends on the seed.',
    explanation: 'RoBERTa was trained on nested subsets with three seeds and scored on the same 100 documents as the LLM.',
    result: 'RoBERTa − LLM: −10.4 [−13.8, −7.3] at 50 documents, +10.0 [+6.1, +13.7] at 100.',
    interpretation: 'A paired crossover exists, but the seed-to-seed s.d. peaks exactly in this region (seeds span 0.238 to 0.483 at 100).',
    notEstablished:
      'That "100 documents equals 5 shots": that is roughly 90,000 labelled words vs 2,400. The saturation half of H5.1 was not tested.',
    verdict: 'undecided',
    verdictLabel: 'H5.1 undecided',
    figure: FIGURES.crossover51b,
  },
  {
    ids: ['4.1'],
    headline: 'The scoring protocol alone can reverse which system wins.',
    explanation: 'Eleven saved systems were re-scored under exact, unique and partial protocols with no new model runs.',
    result: '20 of 165 contrasts are significant reversals (BH q = 0.05); 18 of the 20 are an LLM vs small-data RoBERTa.',
    interpretation: 'LLM-vs-encoder comparisons in the low-data regime are only meaningful with the protocol stated.',
    notEstablished: 'Which protocol is "right" for downstream use; that needs a task-level judgement (4.2 manual rating is still planned).',
    verdict: 'supported',
    verdictLabel: 'H4.1a supported',
    figure: FIGURES.bump41,
  },
  {
    ids: ['2.1'],
    headline: 'A detect-then-type pipeline does not beat Format A, and the LLM still cannot abstain.',
    explanation: 'A GLiNER detector frozen on the tuning fold proposes spans; the LLM types them, with NONE-aware shots.',
    result: 'S3 − Format A +0.4 [−3.2, +3.8]; spurious per gold mention 1.99 [1.72, 2.30] against a target of 1.3.',
    interpretation: 'Spurious predictions fall, but the interval cannot exclude zero gain or a +3.8 gain. The model rarely outputs NONE for distractors.',
    notEstablished: 'That the pipeline is useless; the CI is wide and the detector was tuned on only 100 documents.',
    verdict: 'undecided',
    verdictLabel: 'H2.1a undecided · H2.1b not supported',
    figure: FIGURES.arms21,
  },
  {
    ids: ['3.1'],
    headline: 'Extra context from outside the chunk did not help, and hurt in the realistic arm.',
    explanation: 'The labeller saw retrieved deal sentences, the lead, random length-matched text or the full document.',
    result: 'Retrieved − isolated −3.3 [−7.7, +1.1]; realistic arm −2.2 [−4.1, −0.4].',
    interpretation: 'For a 3B model, more text is more distraction. Retrieved vs random text shows no content effect.',
    notEstablished: 'Anything confirmatory: the run was exploratory and used NF4 weights, which 1.1a showed change individual predictions.',
    verdict: 'not-supported',
    verdictLabel: 'H3.1a not supported · exploratory',
    figure: FIGURES.conditions31,
  },
  {
    ids: ['3.3', '4.2'],
    headline: 'At deal level the LLM looks much better, but a predicted tuple helps mentions only marginally.',
    explanation: 'Pass 1 predicts the (buyer, target, seller) tuple; pass 2 labels mentions with it as a hint.',
    result: 'T-pred − T0 +2.8 [+0.0, +5.9]. Format A − RoBERTa(100) at tuple level +14.2 [+8.2, +20.5], despite being 46 points behind at mention level.',
    interpretation: 'The LLM often knows who bought whom while failing to mark every mention the annotators marked.',
    notEstablished: 'An advantage over full-data RoBERTa at deal level; that comparison has not been scored yet.',
    verdict: 'supported',
    verdictLabel: 'H3.3a supported, marginal',
    figure: FIGURES.arms33,
  },
  {
    ids: ['1.1a'],
    headline: 'Serving configuration changes individual predictions far more than it changes F1.',
    explanation: 'The same weights were served at fp16, int8, NF4 and FP4, plus an identical fp16 rerun as a noise arm.',
    result: 'NF4 − fp16 −0.5 [−3.5, +2.9], yet only 29% of the 3B model\u2019s mentions agree with fp16. FP4 − fp16 −5.8 [−9.0, −2.7].',
    interpretation: 'A stable aggregate hides churn: results from NF4 runs (3.1, 3.3) are not interchangeable with fp16 runs.',
    notEstablished: 'That quantisation is harmless: the pre-registered rule failed because NF4 scored above int8.',
    verdict: 'not-supported',
    verdictLabel: 'H1.1a not supported',
    figure: FIGURES.ladder11a,
  },
]

export type EvidenceRow = {
  id: string
  n: string
  effect: string
  ci: string
  registration: Registration
  verdict: VerdictValue
  hypothesis: string
}

export const EVIDENCE: EvidenceRow[] = [
  { id: '1.1', hypothesis: 'H1.1', n: '100 docs', effect: '14B − RoBERTa: −43.4 pts', ci: '[−47.1, −39.5]', registration: 'registered', verdict: 'supported' },
  { id: '1.1a', hypothesis: 'H1.1a', n: '100 docs', effect: '3B FP4 − fp16: −5.8 pts', ci: '[−9.0, −2.7]', registration: 'registered', verdict: 'not-supported' },
  { id: '1.1a', hypothesis: 'H1.1a', n: '100 docs', effect: '3B NF4 − fp16: −0.5 pts', ci: '[−3.5, +2.9]', registration: 'registered', verdict: 'not-supported' },
  { id: '1.2', hypothesis: 'H1.2', n: 'none scored', effect: 'No estimate (OOM before first step)', ci: 'n/a', registration: 'run-time', verdict: 'no-result' },
  { id: '1.3', hypothesis: 'H1.3', n: '100 docs', effect: 'Cost ratio 1,672× → 928× (1.8× shrink)', ci: 'n/a (one repeat)', registration: 'registered', verdict: 'not-supported' },
  { id: '1.4', hypothesis: 'H1', n: '754 docs', effect: 'Perfect-LLM ceiling: 0.483 F1', ci: '[0.470, 0.498]', registration: 'registered', verdict: 'supported' },
  { id: '1.4', hypothesis: 'H2', n: '100 docs', effect: 'Format B (detected) − A: −3.5 pts', ci: '[−6.6, −0.4]', registration: 'registered', verdict: 'not-supported' },
  { id: '2.1', hypothesis: 'H2.1a', n: '100 docs', effect: 'S3 − Format A: +0.4 pts', ci: '[−3.2, +3.8]', registration: 'registered', verdict: 'undecided' },
  { id: '2.1', hypothesis: 'H2.1b', n: '100 docs', effect: 'Spurious per gold: 1.99 (target ≤ 1.3)', ci: '[1.72, 2.30]', registration: 'registered', verdict: 'not-supported' },
  { id: '3.1', hypothesis: 'H3.1a', n: '100 docs', effect: 'Retrieved − isolated: −3.3 pts', ci: '[−7.7, +1.1]', registration: 'exploratory', verdict: 'not-supported' },
  { id: '3.3', hypothesis: 'H3.3a', n: '100 docs', effect: 'T-pred − T0: +2.8 pts', ci: '[+0.0, +5.9]', registration: 'registered', verdict: 'supported' },
  { id: '4.1', hypothesis: 'H4.1a', n: '100 docs · 11 systems', effect: '20 of 165 contrasts reverse; tau-b exact–unique 0.64', ci: '[0.45, 0.75]', registration: 'registered', verdict: 'supported' },
  { id: '4.2', hypothesis: 'H4.2a', n: '100 docs', effect: 'tau-b D1–exact 0.60, D1–unique 0.89', ci: 'not reported', registration: 'registered', verdict: 'supported' },
  { id: '5.1a', hypothesis: 'H5.1a-1', n: '754 docs · 21 runs', effect: 'Monotone: 0.000 → 0.709 F1', ci: 'n/a (rule on means)', registration: 'run-time', verdict: 'supported' },
  { id: '5.1b', hypothesis: 'H5.1', n: '100 docs', effect: 'RoBERTa@100 − 5-shot LLM: +10.0 pts', ci: '[+6.1, +13.7]', registration: 'registered', verdict: 'undecided' },
]

export const CROSSOVER: { n: number; est: number; lo: number; hi: number }[] = [
  { n: 25, est: -21.6, lo: -24.8, hi: -18.5 },
  { n: 50, est: -10.4, lo: -13.8, hi: -7.3 },
  { n: 100, est: 10.0, lo: 6.1, hi: 13.7 },
  { n: 250, est: 20.0, lo: 15.1, hi: 24.7 },
  { n: 500, est: 39.7, lo: 34.6, hi: 44.0 },
  { n: 1000, est: 45.5, lo: 40.6, hi: 49.5 },
  { n: 2270, est: 46.4, lo: 42.0, hi: 50.4 },
]

export const FACTS: { label: string; value: string; detail?: string }[] = [
  { label: 'Dataset', value: 'BUSTER', detail: 'expertai/BUSTER · English M&A press releases (SEC EDGAR) · 6 entity roles' },
  { label: 'Documents', value: '2,270 / 755 / 754', detail: 'Train / validation / test; 4,163 test mentions' },
  { label: 'LLM sample', value: '100 documents', detail: '542 gold mentions, seed 13' },
  { label: 'Models', value: 'RoBERTa-base · Qwen2.5', detail: 'Qwen2.5-Instruct 1.5B (LoRA attempt), 3B, 7B, 14B; GLiNER detector' },
  { label: 'Hardware', value: '2 × NVIDIA T4', detail: 'Kaggle GPU sessions' },
  { label: 'Evaluation', value: 'Typed exact micro-F1', detail: 'Frozen evaluator v1.0.0, paired document bootstrap' },
  { label: 'Experiments', value: '12 notebooks', detail: '10 hypothesis threads; one attempted without result (1.2)' },
]

export const READING_PATHS = [
  {
    n: '01',
    time: '1 minute',
    title: 'The question and the answer',
    body: 'Research question, the key conclusion, and why the gap is mostly a precision and protocol problem.',
    href: '#summary-takeaway',
  },
  {
    n: '02',
    time: '5 minutes',
    title: 'Findings and limits',
    body: 'Nine findings with intervals, the evidence table, and what each result does not establish.',
    href: '#findings',
  },
  {
    n: '03',
    time: '30 minutes',
    title: 'Methods, specs and code',
    body: 'Full methodology, every experiment with its pre-registration status, and the documentation index.',
    href: '#methodology',
  },
]

export const CLAIMS = [
  'On BUSTER, few-shot Qwen2.5 up to 14B scores 43 to 46 typed-F1 points below RoBERTa-base trained on all data, on the same documents (1.1).',
  'Expanding a predicted label to every string occurrence caps a perfect LLM at 0.483 typed F1 (1.4).',
  'The LLM error profile is dominated by spurious predictions, and more shots add them faster than correct mentions (1.1, 5.1b).',
  'RoBERTa overtakes the 5-shot 3B LLM between 50 and 100 training documents on a paired test (5.1b).',
  'The scoring protocol reverses LLM-vs-small-RoBERTa orders beyond resampling noise (4.1).',
]

export const NON_CLAIMS = [
  'That LLMs cannot match encoders when fine-tuned: the LoRA experiment (1.2) produced no result.',
  'A clean model-size effect: size is confounded with precision (fp16 vs NF4) and effective shot count (1.1).',
  'That more context never helps: 3.1 is exploratory and ran with NF4 weights.',
  'Anything about vLLM or modern serving cost: both vLLM arms failed; 1.3 is HF-only with one timing repeat.',
  'That the LLM saturates by 10 shots: the 10- and 20-shot levels did not run (5.1b).',
  'Generalisation beyond BUSTER, beyond the Qwen2.5 family, or to other languages.',
]

export const MISTAKES = [
  {
    id: '1.2',
    title: 'Stale pinned code',
    body: 'The LoRA notebook ran git checkout --detach cecf5f1, a 1.3-era commit, so it used a worker without the chunked loss written to avoid the exact OOM it then hit.',
  },
  {
    id: '1.1',
    title: '"5-shot" runs held about two examples',
    body: 'A 3,072-token input cap kept 2 examples for 221 of 245 chunks (3 for 23, 1 for one). Later experiments (1.3, 5.1b) were rerun uncapped.',
  },
  {
    id: '1.1',
    title: 'Precision confounded with size',
    body: '3B ran in fp16 while 7B and 14B ran in 4-bit NF4; 1.1a later showed precision alone changes most individual predictions.',
  },
  {
    id: '1.2',
    title: 'A memory gate that could not fail',
    body: 'The smoke test trimmed its data before probing, so it measured a 1,835-token sequence and printed "GPU MEMORY GATE PASSED" while the real maximum was 2,549.',
  },
  {
    id: '5.1b',
    title: 'A fall-back printed as a result',
    body: 'The notebook printed "saturation = 5" and "SUPPORTED (INCOMPLETE)" when the 10- and 20-shot levels were missing; the README corrects this to not decided.',
  },
  {
    id: '1.1a',
    title: 'Tolerance narrower than the noise',
    body: 'TOL = 0.005 was far below the CI width (about ±3 points), so the "no gain" condition tested the ordering of point estimates, not a real difference.',
  },
]

export const CHANGE_OUR_MIND = [
  {
    trigger: 'A working LoRA run (1.2) matches RoBERTa on typed F1',
    effect: 'The story shifts from "the encoder wins" to "the encoder wins on cost".',
  },
  {
    trigger: 'Full-data RoBERTa scored at deal level beats pass-1 tuples (0.591)',
    effect: 'The deal-level LLM advantage seen against RoBERTa(100) would disappear.',
  },
  {
    trigger: '1.1 redone with uniform precision and uncapped shots',
    effect: 'Separates a real size effect from precision and prompt-length artefacts.',
  },
  {
    trigger: 'A paired fp16 vs NF4 check on the 3.1/3.3 arms',
    effect: 'Decides whether the context and two-pass results are findings or serving artefacts.',
  },
  {
    trigger: '10- and 20-shot levels run in 5.1b',
    effect: 'Decides the second half of H5.1 instead of leaving it undecided.',
  },
]

export type RoadmapStatus = 'done' | 'next' | 'planned' | 'blocked'

export const ROADMAP: { title: string; detail: string; status: RoadmapStatus; highlight?: boolean }[] = [
  {
    title: 'Retry 1.2 LoRA with current code',
    detail: 'Replace the cecf5f1 pin, require selective_ce in the worker, and re-run the smoke test until its probe reports 2,549 tokens.',
    status: 'next',
    highlight: true,
  },
  {
    title: 'Score full-data RoBERTa at deal level',
    detail: 'CPU-only: add the 2,270-document RoBERTa to the 4.2/3.3 tuple comparison.',
    status: 'next',
    highlight: true,
  },
  {
    title: 'Redo 1.1 with uniform precision and uncapped prompts',
    detail: 'Removes the fp16/NF4 and two-example confounds from the size sweep.',
    status: 'planned',
    highlight: true,
  },
  { title: 'Paired fp16 vs NF4 check for 3.1/3.3', detail: 'CPU re-scoring of saved predictions.', status: 'next' },
  { title: 'Make the vLLM arms of 1.3 run', detail: 'Blocked on the data-parallel worker failure.', status: 'blocked' },
  { title: '4.2 manual spot check and rating', detail: 'Human judgement of deal-level outputs.', status: 'planned' },
  { title: 'Deal metric module (4.2)', detail: 'deal_metric 1.0.0 implemented and used in 4.2 and 3.3.', status: 'done' },
  { title: 'Rank stability across protocols (4.1)', detail: 'First full pass on Panel S.', status: 'done' },
  { title: 'Detect-then-type (2.1), context (3.1), two-pass (3.3)', detail: 'Run and written up.', status: 'done' },
]

export const DOCS: { title: string; path: string; description: string }[] = [
  { title: 'Research summary', path: 'docs/01_research_summary.md', description: 'The question, the answer so far, and the experiment map.' },
  { title: 'Methods and results', path: 'docs/02_methods_and_results.md', description: 'Data, systems, metrics and every result table.' },
  { title: 'Technologies', path: 'docs/03_technologies.md', description: 'Libraries, models and infrastructure.' },
  { title: 'Reviewer questions', path: 'docs/04_reviewer_questions.md', description: 'Anticipated objections and answers.' },
  { title: 'Project overview', path: 'instructions/01_project_overview.md', description: 'Scope and structure of the project.' },
  { title: 'Experiment log', path: 'instructions/02_experiment_log.md', description: 'Chronological record of runs.' },
  { title: 'Findings and trust', path: 'instructions/03_findings_and_trust.md', description: 'Each finding with its source and trust level.' },
  { title: 'Code map', path: 'instructions/04_code_map.md', description: 'Where every module and notebook lives.' },
  { title: 'Roadmap', path: 'instructions/05_roadmap.md', description: 'Next steps and gates.' },
]
