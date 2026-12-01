"""
Encoder (RoBERTa) token-classification pipeline for hypothesis 5.1 (encoder half).

Real path  : ``train_predict_transformer``  – RoBERTa-base, BIO tagging, sliding windows (512 / 128 overlap),
             AdamW + linear warm-up, effective batch 16 by gradient accumulation, best-validation-loss
             checkpoint on FOLD 4 (paper), predictions on FOLD 5.
Dry path   : ``train_predict_fast``         – hashed-feature SGD tagger so notebooks run on a laptop in seconds.

Both return an ``EncoderResult`` with identical fields so the notebook does not care which one ran.
"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .config import EncoderConfig, ROLES
from .data import Doc, Mention, bio_to_token_mentions, mentions_to_bio

BIO_LABELS = ["O"] + [f"{p}-{r}" for r in ROLES for p in ("B", "I")]
L2I = {l: i for i, l in enumerate(BIO_LABELS)}


@dataclass
class EncoderResult:
    preds: dict[str, list[Mention]]
    history: dict[str, list]                  # per-epoch train_loss / val_loss
    best_epoch: int
    n_epochs_run: int
    seconds: float
    extended: bool = False                    # True if the small-data convergence rule triggered a retrain
    meta: dict = field(default_factory=dict)


def tags_to_mentions(doc: Doc, tags: Sequence[str], conf: Sequence[float] | None = None) -> list[Mention]:
    out = []
    for a, b, lab in bio_to_token_mentions(tags):
        c = float(np.mean(conf[a:b])) if conf is not None else None
        s, e = doc.token_spans[a][0], doc.token_spans[b - 1][1]
        out.append(Mention(s, e, doc.text[s:e], lab, c, "encoder"))
    return out


def _set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# REAL: RoBERTa
# --------------------------------------------------------------------------- #
def _encode_doc_windows(tok, doc: Doc, cfg: EncoderConfig, with_labels: bool):
    """Tokenise a whole document once, then cut sub-word windows of (max_length-2) with `window_overlap` overlap.
    Returns a list of dicts: input_ids, labels (first sub-word of each word carries the word label, others -100),
    word_ids (for re-assembly)."""
    enc = tok(doc.tokens, is_split_into_words=True, add_special_tokens=False)
    ids, wids = enc["input_ids"], enc.word_ids()
    word_tags = [L2I[t] for t in mentions_to_bio(doc, doc.mentions)] if with_labels else None
    body = cfg.max_length - 2
    step = max(1, body - cfg.window_overlap)
    out, s = [], 0
    while True:
        e = min(len(ids), s + body)
        w = wids[s:e]
        labs, prev = [], None
        for wi in w:
            labs.append(-100 if (wi is None or wi == prev or word_tags is None) else word_tags[wi])
            prev = wi
        out.append({"input_ids": [tok.cls_token_id] + ids[s:e] + [tok.sep_token_id],
                    "labels": [-100] + labs + [-100], "word_ids": [None] + list(w) + [None]})
        if e >= len(ids):
            break
        s += step
    return out


def _collate(batch, pad_id):
    import torch
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id); mask = torch.zeros((len(batch), n), dtype=torch.long)
    lab = torch.full((len(batch), n), -100)
    for i, b in enumerate(batch):
        k = len(b["input_ids"]); ids[i, :k] = torch.tensor(b["input_ids"]); mask[i, :k] = 1
        lab[i, :k] = torch.tensor(b["labels"])
    return ids, mask, lab


def train_predict_transformer(train_docs: Sequence[Doc], val_docs: Sequence[Doc], test_docs: Sequence[Doc],
                              seed: int, cfg: EncoderConfig = EncoderConfig(), epochs: int | None = None,
                              device: str | None = None, verbose: bool = True, save_dir: str | None = None) -> EncoderResult:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    t0 = time.time(); _set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = epochs or cfg.epochs
    tok = AutoTokenizer.from_pretrained(cfg.model_name, add_prefix_space=True)
    tr_w = [w for d in train_docs for w in _encode_doc_windows(tok, d, cfg, True)]
    va_w = [w for d in val_docs for w in _encode_doc_windows(tok, d, cfg, True)]
    g = torch.Generator(); g.manual_seed(seed)
    col = lambda b: _collate(b, tok.pad_token_id)
    tr_dl = DataLoader(tr_w, batch_size=cfg.micro_batch, shuffle=True, collate_fn=col, generator=g)
    va_dl = DataLoader(va_w, batch_size=cfg.micro_batch * 2, shuffle=False, collate_fn=col)

    model = AutoModelForTokenClassification.from_pretrained(
        cfg.model_name, num_labels=len(BIO_LABELS), id2label=dict(enumerate(BIO_LABELS)), label2id=L2I
    ).to(device)

    # Kaggle dual-T4: replicate the encoder on both GPUs and split each batch.
    # Keep a single optimizer over the wrapped model; DataParallel gathers the
    # per-device scalar losses into a vector, so reduce them before backward.
    use_data_parallel = (
        device.startswith("cuda")
        and torch.cuda.device_count() > 1
        and not isinstance(model, torch.nn.DataParallel)
    )
    if use_data_parallel:
        device_ids = list(range(torch.cuda.device_count()))
        model = torch.nn.DataParallel(model, device_ids=device_ids, output_device=device_ids[0])
        if verbose:
            gpu_names = [torch.cuda.get_device_name(i) for i in device_ids]
            print(f"  DataParallel enabled on {len(device_ids)} GPUs: {gpu_names}")
    no_decay = ("bias", "LayerNorm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
               "weight_decay": cfg.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    total = max(1, (len(tr_dl) // cfg.grad_accum + (len(tr_dl) % cfg.grad_accum > 0)) * epochs)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)

    hist = {"epoch": [], "train_loss": [], "val_loss": []}
    best_val, best_state, best_ep = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        model.train(); run, n = 0.0, 0
        for i, (ids, mask, lab) in enumerate(tr_dl, 1):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=lab.to(device)).loss
                # DataParallel returns one loss per replica; average to a scalar.
                if loss.ndim > 0:
                    loss = loss.mean()
            scaler.scale(loss / cfg.grad_accum).backward()
            run += loss.item(); n += 1
            if i % cfg.grad_accum == 0 or i == len(tr_dl):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        model.eval(); vl, vn = 0.0, 0
        with torch.no_grad():
            for ids, mask, lab in va_dl:
                val_loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=lab.to(device)).loss
                if val_loss.ndim > 0:
                    val_loss = val_loss.mean()
                vl += val_loss.item(); vn += 1
        vl /= max(1, vn)
        hist["epoch"].append(ep); hist["train_loss"].append(run / max(1, n)); hist["val_loss"].append(vl)
        if verbose:
            print(f"  seed {seed} | epoch {ep}/{epochs} | train {run / max(1, n):.4f} | val {vl:.4f}")
        if vl < best_val:                                 # paper: best validation loss on FOLD 4
            best_val, best_ep = vl, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    if save_dir:                                           # 1.1a: keep the best-val-loss checkpoint (fp32 master weights) for post-training quantisation
        (model.module if isinstance(model, torch.nn.DataParallel) else model).save_pretrained(save_dir); tok.save_pretrained(save_dir)

    preds = {}
    for d in test_docs:
        wins = _encode_doc_windows(tok, d, cfg, False)
        prob_sum = np.zeros((d.n_tokens, len(BIO_LABELS))); cnt = np.zeros(d.n_tokens)
        with torch.no_grad():
            for s in range(0, len(wins), cfg.micro_batch * 2):
                b = wins[s:s + cfg.micro_batch * 2]
                ids, mask, _ = _collate(b, tok.pad_token_id)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    pr = torch.softmax(model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float(), -1).cpu().numpy()
                for bi, w in enumerate(b):
                    prev = None
                    for pos, wi in enumerate(w["word_ids"]):
                        if wi is not None and wi != prev:        # first sub-word of each word
                            prob_sum[wi] += pr[bi, pos]; cnt[wi] += 1
                        prev = wi
        prob = prob_sum / np.maximum(cnt[:, None], 1)            # average over overlapping windows
        tags = [BIO_LABELS[i] for i in prob.argmax(1)]
        preds[d.doc_id] = tags_to_mentions(d, tags, prob.max(1))
    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    meta = {"model": cfg.model_name, "n_train_windows": len(tr_w), "best_val_loss": best_val,
            "n_params": int(sum(p.numel() for p in base_model.parameters())),
            "data_parallel": isinstance(model, torch.nn.DataParallel),
            "gpu_count": torch.cuda.device_count() if device.startswith("cuda") else 0,
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                         if device.startswith("cuda") else []}
    del model; torch.cuda.empty_cache()
    return EncoderResult(preds, hist, best_ep, epochs, time.time() - t0, False, meta)


# --------------------------------------------------------------------------- #
# 1.1a: inference of a SAVED checkpoint at a chosen weight precision (post-training quantisation, no retraining)
# --------------------------------------------------------------------------- #
@dataclass
class PrecisionResult:
    preds: dict[str, list[Mention]]
    probs: dict[str, np.ndarray]            # doc_id -> (n_words, n_labels) softmax averaged over overlapping windows
    meta: dict


def predict_with_precision(model_dir: str, docs: Sequence[Doc], precision: str = "fp16", cfg: EncoderConfig = EncoderConfig(),
                           batch_windows: int = 8, device: str = "cuda:0") -> PrecisionResult:
    """Load ``model_dir`` (written by ``train_predict_transformer(save_dir=...)``) at ``precision`` and tag ``docs``.

    precision: "fp32" | "fp16" (weights cast to half, no autocast) | "int8" (bitsandbytes LLM.int8) | "nf4" | "fp4" (bitsandbytes 4-bit).
    bitsandbytes leaves the output head, embeddings and LayerNorms in 16-bit; ``meta`` records how many Linear layers were really quantised.
    ``batch_windows`` only changes padding/batching: running fp16 at two batch sizes gives the noise floor of the pipeline itself.
    """
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    from .llm import bnb_config, count_quantised_linear

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_dir, add_prefix_space=True)
    quant = precision in ("int8", "nf4", "fp4")
    if quant:
        model = AutoModelForTokenClassification.from_pretrained(
            model_dir, torch_dtype=torch.float16, quantization_config=bnb_config(precision, torch.float16), device_map={"": device})
    elif precision in ("fp16", "fp32"):
        model = AutoModelForTokenClassification.from_pretrained(
            model_dir, torch_dtype=torch.float16 if precision == "fp16" else torch.float32).to(device)
    else:
        raise ValueError(f"unsupported precision {precision!r}")
    model.eval()
    foot = model.get_memory_footprint() / 2**30; nq = count_quantised_linear(model)
    preds, probs = {}, {}
    for d in docs:
        wins = _encode_doc_windows(tok, d, cfg, False)
        prob_sum = np.zeros((d.n_tokens, len(BIO_LABELS))); cnt = np.zeros(d.n_tokens)
        with torch.no_grad():
            for s in range(0, len(wins), batch_windows):
                b = wins[s:s + batch_windows]
                ids, mask, _ = _collate(b, tok.pad_token_id)
                pr = torch.softmax(model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float(), -1).cpu().numpy()
                for bi, w in enumerate(b):
                    prev = None
                    for pos, wi in enumerate(w["word_ids"]):
                        if wi is not None and wi != prev:
                            prob_sum[wi] += pr[bi, pos]; cnt[wi] += 1
                        prev = wi
        prob = prob_sum / np.maximum(cnt[:, None], 1)
        probs[d.doc_id] = prob.astype(np.float32)
        preds[d.doc_id] = tags_to_mentions(d, [BIO_LABELS[i] for i in prob.argmax(1)], prob.max(1))
    meta = {"precision": precision, "batch_windows": batch_windows, "memory_footprint_gib": round(foot, 3), **nq,
            "seconds": round(time.time() - t0, 1), "model_dir": str(model_dir), "device": device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    del model; torch.cuda.empty_cache()
    return PrecisionResult(preds, probs, meta)


# --------------------------------------------------------------------------- #
# DRY-RUN stand-in: hashed-feature linear tagger trained by SGD (NOT a transformer)
# --------------------------------------------------------------------------- #
def _word_features(doc: Doc, i: int) -> dict:
    t = doc.tokens
    w = t[i]; p = t[i - 1] if i > 0 else "<s>"; n = t[i + 1] if i + 1 < len(t) else "</s>"
    p2 = t[i - 2] if i > 1 else "<s>"
    return {"w=" + w.lower(): 1, "cap": int(w[:1].isupper()), "dig": int(any(c.isdigit() for c in w)),
            "p=" + p.lower(): 1, "n=" + n.lower(): 1, "p2=" + p2.lower(): 1, "pcap": int(p[:1].isupper()),
            "ncap": int(n[:1].isupper()), "suf=" + w[-3:].lower(): 1}


def train_predict_fast(train_docs, val_docs, test_docs, seed: int, cfg: EncoderConfig = EncoderConfig(),
                       epochs: int | None = None, **_) -> EncoderResult:
    from sklearn.feature_extraction import FeatureHasher
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import log_loss

    t0 = time.time(); _set_seed(seed); epochs = epochs or cfg.epochs
    fh = FeatureHasher(n_features=2 ** 17)

    def featurise(docs, with_y):
        X, y = [], []
        for d in docs:
            tags = mentions_to_bio(d, d.mentions) if with_y else None
            for i in range(d.n_tokens):
                X.append(_word_features(d, i))
                if with_y: y.append(L2I[tags[i]])
        return fh.transform(X), np.array(y)

    Xtr, ytr = featurise(train_docs, True)
    Xva, yva = featurise(val_docs, True)
    clf = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=seed)
    rng = np.random.default_rng(seed)
    classes = np.arange(len(BIO_LABELS)); hist = {"epoch": [], "train_loss": [], "val_loss": []}
    best, best_ep, best_clf = float("inf"), 0, None
    for ep in range(1, epochs + 1):
        perm = rng.permutation(Xtr.shape[0])
        clf.partial_fit(Xtr[perm], ytr[perm], classes=classes)
        tl = log_loss(ytr, clf.predict_proba(Xtr), labels=classes)
        vl = log_loss(yva, clf.predict_proba(Xva), labels=classes)
        hist["epoch"].append(ep); hist["train_loss"].append(tl); hist["val_loss"].append(vl)
        if vl < best:
            best, best_ep, best_clf = vl, ep, copy.deepcopy(clf)
    preds = {}
    for d in test_docs:
        X, _ = featurise([d], False)
        pr = best_clf.predict_proba(X)
        tags = [BIO_LABELS[best_clf.classes_[i]] for i in pr.argmax(1)]
        preds[d.doc_id] = tags_to_mentions(d, tags, pr.max(1))
    return EncoderResult(preds, hist, best_ep, epochs, time.time() - t0, False,
                         {"model": "DRYRUN-hashed-linear-tagger", "best_val_loss": best})


def train_predict(train_docs, val_docs, test_docs, seed: int, cfg: EncoderConfig = EncoderConfig(),
                  dry_run: bool = False, **kw) -> EncoderResult:
    """Train once; apply the small-data convergence rule (workbook 5.1): if the best epoch is the LAST epoch and
    the training set is small, the validation curve has not converged -> retrain once with more epochs."""
    fn = train_predict_fast if dry_run else train_predict_transformer
    res = fn(train_docs, val_docs, test_docs, seed, cfg, **kw)
    if len(train_docs) <= cfg.small_data_threshold and res.best_epoch == res.n_epochs_run:
        res = fn(train_docs, val_docs, test_docs, seed, cfg, epochs=cfg.extended_epochs, **kw)
        res.extended = True
    return res
