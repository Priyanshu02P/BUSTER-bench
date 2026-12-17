# 3 · Technologies: what is used, and what for

*Written 2026-12-03, at repo HEAD `a274ca0`. For each tool: what it is in one line, and exactly where this project uses it.*

---

## 1. The whole pipeline in one picture

```
 Hugging Face Hub                     Kaggle notebook (2 x Tesla T4 GPU)                 GitHub repo
 ----------------                     ----------------------------------                 -----------
 expertai/BUSTER  --(datasets)-->  load folds -> pick 100-doc sample
 Qwen2.5-Instruct --(transformers)->  prompt LLM chunk by chunk  --+
 roberta-base     --(transformers)->  train / predict RoBERTa    --+--> predictions.csv + meta.json --> committed
 GLiNER           --(gliner)------->  candidate spans (Format B) --+          |
                                                                             v
                                          frozen evaluator --> bootstrap stats --> results/*.csv, figures
                                                                             |
 Later, on a CPU only (4.1, 4.2): re-score saved predictions -----------------+
```

The key design idea: **GPU work produces prediction files once; everything else is cheap re-scoring.** That is why 4.1 and 4.2 ran in 99 and 67 seconds on a CPU.

## 2. Hardware

| What | Detail | Why it matters |
|---|---|---|
| **Kaggle "GPU T4 × 2"** | free cloud notebooks, two NVIDIA Tesla T4 GPUs with 15 GB memory each, 12-hour session limit | every GPU run in the project |
| T4 limits | no bf16 numbers, no FlashAttention-2 | models run in fp16; a 7B model in fp16 did not fit on one GPU, so 7B and 14B used 4-bit |
| CPU | any laptop or a Kaggle CPU session | 4.1, 4.2, dry runs, tests |

## 3. Models

| Model | What it is | Used in | How |
|---|---|---|---|
| **RoBERTa-base** (125 M parameters) | an *encoder*: reads text and gives every word a label | 5.1a, 1.1, 1.1a, 5.1b, 1.3, 4.1, 4.2 | fine-tuned as a token classifier with BIO tags (B-BUYER = first word of a buyer name, I-BUYER = inside, O = nothing) |
| **Qwen2.5-Instruct 3B / 7B / 14B** | a *decoder* LLM that writes text and follows instructions | 1.4, 1.1, 1.1a, 5.1b, 1.3 | prompted with instructions and a few worked examples; answers in JSON |
| **GLiNER large v2.1** | a small model that finds named things given a label like "company" | 1.4 | proposes candidate spans for Format B |

## 4. Software libraries

| Library | In one line | Used for here |
|---|---|---|
| **Python 3** | the programming language | everything |
| **PyTorch** (`torch`) | the deep-learning engine that runs models on GPUs | training RoBERTa, running Qwen, LoRA training, multi-GPU processes |
| **Transformers** (Hugging Face) | ready-made model code and weights | loading RoBERTa and Qwen, tokenisers, `generate()` for the LLM |
| **Datasets / Hugging Face Hub** | downloads datasets and model files | getting `expertai/BUSTER` and model weights (needs `HF_TOKEN`) |
| **Accelerate** | helper that Transformers calls to place a big model across GPUs | splitting 7B/14B over both GPUs ("model parallel", `device_map="balanced"`) |
| **bitsandbytes** | stores model weights in 8 or 4 bits | 7B/14B in NF4 (1.1); the precision ladder int8 / NF4 / FP4 (1.1a) |
| **PEFT** | parameter-efficient fine-tuning (LoRA) | LoRA training of Qwen for 1.2 (first GPU attempt 2026-12-15: smoke test passed, full run out of memory on an old code snapshot, no result) |
| **vLLM** | a fast LLM serving engine with batching and *prefix caching* (re-uses the shared start of prompts) | 1.3 vLLM arms; **crashed at start-up**, no results |
| **gliner** | the GLiNER package | candidate spans in 1.4 |
| **NumPy / pandas** | arrays and tables | bootstrap counts, prediction files, results tables |
| **SciPy** | statistics routines | a test checks the project's Kendall tau-b code against SciPy's |
| **scikit-learn** | classic machine-learning tools | a simple fast stand-in for RoBERTa in dry runs (`train_predict_fast`) |
| **matplotlib / seaborn** | plotting | all figures (PNG and SVG) |
| **Jupyter / nbclient** | notebooks | one notebook per experiment; nbclient ran 4.1/4.2 end to end locally on fake data |
| **pytest** | automatic tests | 68 tests in `utils/test_*.py` |
| **difflib** (built in) | text alignment | lining up Format C output with the original text (1.2) |
| **multiprocessing** (built in) | running several processes | one model copy per GPU ("data parallel"); this is also what broke vLLM |
| **git + GitHub** | version control | every result is committed; notebooks clone the repo to get code and earlier results |

## 5. The project's own code (`utils/`, imported as `buster_lib.utils`)

| Module | What it does |
|---|---|
| `config.py` | all settings in one place: seeds, folds, roles, model list, prompt caps |
| `data.py` | loads BUSTER, splits folds, draws the 100-document sample, cuts documents into chunks |
| `evaluator.py` | **the frozen scorer**: exact / relaxed / unique protocols, typed and untyped, error breakdown |
| `stats.py` | bootstrap draws, confidence intervals, paired differences |
| `prompts.py` | builds prompts for Formats A and B and reads the JSON answers |
| `propagation.py` | label copying for Format A and the "perfect LLM" ceiling test |
| `shots.py` | picks prompt examples that cover every role |
| `candidates.py` | GLiNER candidates for Format B |
| `llm.py` | runs the LLM: single GPU, data parallel, model parallel, vLLM, or a fake LLM for dry runs |
| `serving.py` | a safer runner that falls back to a smaller set-up if memory runs out, and logs every attempt |
| `encoder.py` | trains and runs RoBERTa, including the quantised versions |
| `runs.py` | saves and loads run folders, resumes interrupted runs |
| `drift.py` | how many answers changed between two runs |
| `cost.py` | cost per 1,000 documents, ratios, break-even volume |
| `tagged.py` | Format C (text rewritten with role tags) for 1.2 |
| `lora.py`, `lora_worker.py` | LoRA training launcher and worker for 1.2 |
| `rank_stability.py` | 4.1: panels, contrasts, BH correction, Kendall tau |
| `deal_metric.py` | 4.2: deal tables and the D1 / D2 / D3 scores |
| `viz.py`, `synthetic.py` | plotting helpers; fake data for dry runs |

## 6. Techniques, explained simply

### Running models

- **Few-shot prompting.** The prompt holds the instructions plus a few solved examples, then the new text. No training.
- **Chunking.** Long documents are cut into 500-word pieces overlapping by 100 words so they fit; answers from all pieces are merged.
- **Greedy decoding.** The LLM always picks its most likely next word, so a run is repeatable under the same set-up.
- **Data parallel vs model parallel.** Data parallel = a full copy of the model on each GPU, each handling different documents (fast; used for 3B). Model parallel = one model split across both GPUs (needed when it does not fit on one; used for 7B and 14B).
- **Serial loading.** The second GPU's copy loads only after the first is ready, to avoid memory spikes.
- **Batching.** Sending several requests to the GPU at once; halved the cost in 1.3.
- **Quantisation.** Storing weights in fewer bits: fp16 (16-bit), int8 (8-bit), NF4 and FP4 (two kinds of 4-bit). Saves memory, may change answers.
- **LoRA.** Freezes the big model and trains small extra matrices; makes fine-tuning a 3B model on two T4s possible in principle.

### Turning answers into labels

- **Format A** (list of names and roles) + **label propagation** (copy to every occurrence).
- **Format B** (label numbered candidate spans or say NONE).
- **Format C** (rewrite the text with tags like `<BUY>Acme</BUY>`; no copying step). Built for 1.2; on real documents it round-trips the gold labels perfectly (F1 1.000).

### Statistics

- **Paired document bootstrap.** Re-draw the test documents with replacement many times and re-score both systems on each draw. The spread gives a confidence interval; "paired" means both systems always see the same draw, which removes document difficulty from the comparison.
- **Benjamini-Hochberg (BH) correction.** When you test 165 pairs, some will look significant by luck. BH raises the bar so that at most about 5% of the "discoveries" are false.
- **Kendall tau-b.** A number from −1 to 1 saying how similar two rankings are (1 = identical order).
- **Exact binomial interval.** Used for the planned human rating: the likely range of the share of people preferring one system.

### Research discipline

- **Pre-registration.** Hypothesis and pass/fail rule written and committed before the run.
- **Frozen evaluator.** The scorer never changes, so every result is comparable.
- **Dry run.** The whole notebook runs on fake data on a laptop before using GPU time.
- **Resumable runs.** LLM outputs are saved every few documents; a crashed 12-hour session can continue.
- **Regression gate (G0).** 4.1/4.2 recompute every F1 they borrow from earlier experiments and stop if any differs.

## 7. Where each technology shows up, by experiment

| Experiment | GPU? | Main technology |
|---|---|---|
| 1.4 | 1 T4 | Transformers (Qwen 3B), gliner, propagation code |
| 5.1a | 2 T4 | Transformers + PyTorch (RoBERTa training), data parallel |
| 1.1 | 2 T4 | Transformers, bitsandbytes NF4, Accelerate model parallel |
| 1.1a | 2 T4 | bitsandbytes int8 / NF4 / FP4, drift metrics |
| 5.1b | 2 T4 | Transformers data parallel, uncapped prompts |
| 1.3 | 2 T4 | HF batching, vLLM (failed), cost model |
| 4.1, 4.2 | none | NumPy / pandas bootstrap, BH, Kendall tau, deal metric |
| 1.2 (attempted 2026-12-15, no result) | 2 T4 | PEFT LoRA, PyTorch distributed, Format C; Qwen2.5-1.5B |
| 3.1 (run 2026-12-15) | 2 T4, model-parallel | bitsandbytes NF4 4-bit Qwen2.5-3B, Format B, GLiNER detector from 2.1 |
| 3.3 (run 2026-12-16) | 2 T4, data-parallel | fp16 Qwen2.5-3B, two-pass prompts (deal tuple, then tagging) |
