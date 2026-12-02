"""
Central configuration for the BUSTER extension experiments.

Every value is tagged with its provenance, mirroring the workbook's convention:
    (paper)      -> taken from the current paper
    (suggested)  -> a starting point from the workbook, NOT a tested setting

Nothing here should be edited mid-experiment. If a setting changes, write it in
the pre-registration note *before* the run (workbook section 4).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

# --------------------------------------------------------------------------- #
# Seeds (workbook section 1) – three kinds, kept strictly separate
# --------------------------------------------------------------------------- #
SAMPLE_SEED = 13            # (paper)     which documents form the 100/50-doc samples. NEVER change.
TRAIN_SEEDS = (13, 21, 42)  # (suggested) head init, data order, dropout, subset draw
BOOTSTRAP_SEED = 13         # (suggested) document resampling for CIs
N_BOOTSTRAP = 1000          # (paper/suggested) >= 1000 resamples of whole documents

# --------------------------------------------------------------------------- #
# Data splits (workbook section 4)
# --------------------------------------------------------------------------- #
HF_DATASET = "expertai/BUSTER"
TRAIN_FOLDS = ("FOLD_1", "FOLD_2", "FOLD_3")   # 2,270 documents
VAL_FOLD = "FOLD_4"                            # 755 documents  – the ONLY place to tune
TEST_FOLD = "FOLD_5"                           # 754 documents, 4,163 mentions – never tune on it
EXPECTED_COUNTS = {"train": 2270, "val": 755, "test": 754}
SAMPLE_SIZE = 100                              # (paper) 100-document fallback sample

# --------------------------------------------------------------------------- #
# Label set – the six roles
# --------------------------------------------------------------------------- #
ROLES = [
    "BUYING_COMPANY",
    "SELLING_COMPANY",
    "ACQUIRED_COMPANY",
    "LEGAL_CONSULTING_COMPANY",
    "GENERIC_CONSULTING_COMPANY",
    "ANNUAL_REVENUES",
]
ROLE_SHORT = {
    "BUYING_COMPANY": "BUYING",
    "SELLING_COMPANY": "SELLING",
    "ACQUIRED_COMPANY": "ACQUIRED",
    "LEGAL_CONSULTING_COMPANY": "LEGAL ADV.",
    "GENERIC_CONSULTING_COMPANY": "GENERIC ADV.",
    "ANNUAL_REVENUES": "REVENUE",
}
ROLE_DEFINITIONS = {
    "BUYING_COMPANY": "the company that buys / acquires the target in the deal (the acquirer)",
    "SELLING_COMPANY": "the company or owner that sells the target (the vendor / divesting party)",
    "ACQUIRED_COMPANY": "the company that is being acquired or sold (the target)",
    "LEGAL_CONSULTING_COMPANY": "a law firm advising any party in the deal",
    "GENERIC_CONSULTING_COMPANY": "a non-legal advisor (financial advisor, bank, consultancy) advising any party",
    "ANNUAL_REVENUES": "an annual revenue / turnover figure of one of the companies",
}
COMPANY_ROLES = [r for r in ROLES if r != "ANNUAL_REVENUES"]   # roles that are company names
NONE_LABEL = "NONE"                                            # Format B: candidate is not a role

# --------------------------------------------------------------------------- #
# Hyperparameters (workbook section 2)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EncoderConfig:
    model_name: str = "roberta-base"
    epochs: int = 5                 # (paper)
    lr: float = 3e-5                # (paper)
    effective_batch: int = 16       # (paper)
    micro_batch: int = 4            # hardware knob: effective_batch = micro_batch * grad_accum
    max_length: int = 512           # (suggested) sub-word tokens per window
    window_overlap: int = 128       # (suggested)
    weight_decay: float = 0.01      # (suggested)
    warmup_ratio: float = 0.10      # (suggested)
    # Checkpoint rule (paper): best validation loss on FOLD 4
    # Small-data rule (workbook 5.1): if best epoch == last epoch for n <= 100 docs,
    # the curve has not converged -> retrain once with `extended_epochs`.
    extended_epochs: int = 10
    small_data_threshold: int = 100

    @property
    def grad_accum(self) -> int:
        return max(1, self.effective_batch // self.micro_batch)


@dataclass(frozen=True)
class LLMConfig:
    chunk_size: int = 500           # (paper, matched) words (dataset tokens) per chunk
    chunk_overlap: int = 100        # (paper, matched)
    n_shots: int = 5                # (paper, matched) 5 shots for every run
    max_new_tokens: int = 768       # fixed for all runs ("max new tokens fixed")
    temperature: float = 0.0        # greedy decoding
    shot_selection: str = "greedy_label_coverage"   # (paper)


ENCODER = EncoderConfig()
LLM = LLMConfig()

# --------------------------------------------------------------------------- #
# Model-size sweep (1.1) – Qwen2.5-Instruct keeps continuity with the paper
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSpec:
    key: str            # short id used in run ids
    hf_id: str
    params_b: float     # billions of parameters (for plots)
    quant4: bool = False
    parallel: str = "model"     # 2 x T4 strategy: "data" = one full replica per GPU, "model" = layers split over both GPUs
    batch_size: int = 1         # HF generate batch. 1 = the setting that avoided CUDA OOM in 1.4 (5k-token prompts on a T4). Raise only after checking peak memory in meta.json
    max_new_tokens: int | None = None    # None -> LLM.max_new_tokens (768). 1.1 lowers it to 256 for 3B/7B/14B to save memory and time
    max_input_tokens: int | None = None  # None -> no cap. Otherwise whole few-shot examples are dropped from the END of the prompt until it fits
                                         # (instructions, the first examples and the real chunk are always kept; see llm.fit_messages)
    precision: str | None = None         # 1.1a: "fp16" | "int8" | "nf4" | "fp4". None = legacy behaviour of 1.1 (quant4 -> NF4, else 16-bit; torch_dtype untouched for 4-bit)

    @property
    def effective_precision(self) -> str:
        return self.precision or ("nf4" if self.quant4 else "fp16")


# 2 x 15 GB T4 (Kaggle).  fp16 weights: 3B = 6.2 GB (fits one GPU), 7B = 15.2 GB (needs both, crashed), 14B = 29.5 GB (does NOT fit
# in 2 x ~14.5 GB once KV cache is added), 32B = 65 GB.  Hence: 3B data-parallel fp16; 7B, 14B and 32B NF4, model-parallel.
# 1.1 memory-saving settings (deviation from 1.4's 768 new tokens / uncapped ~5k-token prompts; stored in every meta.json).
# ONE input cap for all capped models, so every size sees the same number of few-shot examples (otherwise "size" would be confounded with "shots").
# EFFECTIVE SHOTS (measured in 1.1 / 1.1a, meta.json -> shots_kept_hist): with this cap the nominal "5-shot" prompt kept only
# 2 examples for 221 of 245 chunks, 3 for 23 and 1 for one chunk (mean 2.08). A one-shot costs about 830 tokens, the instructions plus the
# real chunk about 830 more, so a prompt of k shots is roughly 830 + 835 k tokens (k = 20: about 17,500). Any experiment that varies the
# number of shots (5.1b) must therefore run UNCAPPED: see ``shots_curve_spec``.
SWEEP_MAX_NEW_TOKENS = 256
SWEEP_MAX_INPUT_TOKENS = 3072      # ~ instructions + 2 examples + the real chunk (a 5-shot prompt is ~5,000 tokens). Lower it if OOM persists.

MODEL_SWEEP = [
    ModelSpec("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", 1.5, False, parallel="data", batch_size=1,
              max_new_tokens=SWEEP_MAX_NEW_TOKENS, max_input_tokens=SWEEP_MAX_INPUT_TOKENS),   # fp16, one replica per GPU
    ModelSpec("qwen2.5-3b",  "Qwen/Qwen2.5-3B-Instruct",  3.1,  False, parallel="data",  batch_size=1,
              max_new_tokens=SWEEP_MAX_NEW_TOKENS, max_input_tokens=SWEEP_MAX_INPUT_TOKENS),   # fp16, one replica per GPU
    ModelSpec("qwen2.5-7b",  "Qwen/Qwen2.5-7B-Instruct",  7.6,  True,  parallel="model", batch_size=1,
              max_new_tokens=SWEEP_MAX_NEW_TOKENS, max_input_tokens=SWEEP_MAX_INPUT_TOKENS),   # 4-bit NF4 (was fp16): CONFOUND, state it
    ModelSpec("qwen2.5-14b", "Qwen/Qwen2.5-14B-Instruct", 14.8, True,  parallel="model", batch_size=1,
              max_new_tokens=SWEEP_MAX_NEW_TOKENS, max_input_tokens=SWEEP_MAX_INPUT_TOKENS),   # 4-bit on T4s: CONFOUND, state it
    ModelSpec("qwen2.5-32b", "Qwen/Qwen2.5-32B-Instruct", 32.8, True,  parallel="model", batch_size=1),   # unchanged (768 new tokens, no input cap)
]

def shots_curve_spec(spec: ModelSpec) -> ModelSpec:
    """Spec for experiments that vary the number of shots (5.1b): no input cap (so k shots really are k shots) and the paper's
    768 new tokens (so the output budget does not depend on the memory trade-offs of the 1.1 sweep). Everything else (model,
    precision, parallel strategy, batch size 1) is unchanged."""
    return replace(spec, max_input_tokens=None, max_new_tokens=None)


# Weight precision ladder (1.1a). bits = nominal storage width of the quantised weights.
# bitsandbytes keeps embeddings, norms and the output head in 16-bit, so the real memory saving is below bits/16.
PRECISION_BITS = {"fp32": 32, "fp16": 16, "int8": 8, "nf4": 4, "fp4": 4}

# --------------------------------------------------------------------------- #
# Workspace layout
# --------------------------------------------------------------------------- #
def dry_run_default() -> bool:
    return os.environ.get("BUSTER_DRY_RUN", "1") not in ("0", "false", "False")


@dataclass
class Workspace:
    """All files written by the notebooks live under one root so runs are auditable."""
    root: Path
    dry_run: bool = False

    def __post_init__(self):
        self.root = Path(self.root)
        for sub in ("runs", "results", "figures", "prereg", "decisions", "artifacts"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    @property
    def runs(self) -> Path: return self.root / "runs"
    @property
    def results(self) -> Path: return self.root / "results"
    @property
    def figures(self) -> Path: return self.root / "figures"
    @property
    def prereg(self) -> Path: return self.root / "prereg"
    @property
    def decisions(self) -> Path: return self.root / "decisions"
    @property
    def artifacts(self) -> Path: return self.root / "artifacts"


def make_workspace(dry_run: bool, base: str | Path = ".") -> Workspace:
    """Dry runs get their own folder so synthetic numbers can never mix with real ones."""
    name = "workspace_DRYRUN" if dry_run else "workspace"
    return Workspace(Path(base) / name, dry_run=dry_run)


def config_dict() -> dict:
    return {"encoder": asdict(ENCODER), "llm": asdict(LLM),
            "seeds": {"sample": SAMPLE_SEED, "train": list(TRAIN_SEEDS), "bootstrap": BOOTSTRAP_SEED},
            "n_bootstrap": N_BOOTSTRAP}
