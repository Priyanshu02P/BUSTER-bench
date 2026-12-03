"""
Rank stability across scoring protocols (hypothesis 4.1) and the ranking comparison for the deal metric (4.2).
Spec: instructions/09_spec_4.1_4.2_rank_stability_deal_metric.md, sections 3, 5 and 6.

Pipeline (CPU only; re-scores predictions already saved in run folders):
    panels = load_panels(path)                       # frozen panel definitions (JSON, committed with the prereg)
    preflight(panels, repo_root)                     # every predictions.csv / meta.json / reference file exists
    copy_runs(panels, repo_root, ws)                 # canonical copy of each run into this notebook's workspace
    scored = [score_system(ws, s, docs, metrics) for s in panel.systems]
    idx = stats.bootstrap_indices(len(docs), B=20000)
    cache = ReplicateCache(idx)
    tab = contrast_table(scored, [("exact_typed", "relaxed_typed"), ...], cache)
    tab = add_tiers(tab, q=0.05)                     # BH-FDR within the family + reversal tiers (i), (ii), (iii)
    reversal_verdict(tab, negative_clean, tol=0.03)

A *system* is one configuration. Several run ids in one system are training seeds: the metric of a bootstrap
replicate is the mean over seeds (``stats.replicate_metric``). Every count array carries the document-id tuple it was
built on and every comparison asserts the tuples are equal (``stats.paired_diff`` does not check this itself).
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import deal_metric as DM
from . import evaluator as ev
from . import stats as S
from .data import Doc, Mention

RANK_STABILITY_VERSION = "1.0.0"
TYPED_PROTOCOLS = ("exact_typed", "relaxed_typed", "unique_typed")
UNTYPED_PROTOCOLS = ("exact_untyped", "relaxed_untyped", "unique_untyped")
FAMILY_T = list(combinations(TYPED_PROTOCOLS, 2))           # 3 protocol pairs
FAMILY_U = list(combinations(UNTYPED_PROTOCOLS, 2))
FAMILY_D = [("D1", "exact_typed"), ("D1", "unique_typed")]


# --------------------------------------------------------------------------- #
# Metric registry: name -> (count-array builder, bootstrap statistic)
# --------------------------------------------------------------------------- #
def strict_normalise(text: str) -> str:
    """Robustness normalisation for `unique`: default_normalise + leading 'the' + legal-suffix stripping."""
    return DM.deal_key(text)


def _protocol(protocol: str, typed: bool, normalise: Callable[[str], str] = ev.default_normalise):
    def build(preds, docs):
        return ev.per_doc_counts(preds, docs, protocol, typed, normalise)
    return build


def make_metrics(alias: bool = True) -> dict[str, tuple[Callable, Callable | str]]:
    """All metrics of spec 09 section 5. ``alias`` switches the D-metrics' alias merge (gate G1 may turn it off)."""
    return {
        "exact_typed": (_protocol("exact", True), "micro_f1"),
        "relaxed_typed": (_protocol("relaxed", True), "micro_f1"),
        "unique_typed": (_protocol("unique", True), "micro_f1"),
        "exact_untyped": (_protocol("exact", False), "micro_f1"),
        "relaxed_untyped": (_protocol("relaxed", False), "micro_f1"),
        "unique_untyped": (_protocol("unique", False), "micro_f1"),
        "unique_typed_strictnorm": (_protocol("unique", True, strict_normalise), "micro_f1"),
        "D1": (lambda p, d: DM.deal_counts_slots(p, d, alias=alias), "micro_f1"),
        "D2": (lambda p, d: DM.deal_counts_strict(p, d, DM.SLOTS, alias=alias), DM.strict_acc_stat),
        "D3": (lambda p, d: DM.deal_counts_strict(p, d, DM.CORE_SLOTS, alias=alias), DM.strict_acc_stat),
    }


METRICS = make_metrics()


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #
@dataclass
class PanelSystem:
    name: str
    runs: list[str]
    source: str                      # workspace that holds the canonical copy, e.g. "5_1b"
    family: str                      # "llm" | "encoder"
    reference: dict | None = None    # committed typed-exact value to regress against (gate G0)
    note: str = ""


@dataclass
class Panel:
    name: str
    docs: str                        # "sample" (100-doc FOLD_5 sample) | "fold" (all 754 FOLD_5 documents)
    systems: list[PanelSystem]
    purpose: str = ""


def load_panels(path: str | Path) -> dict[str, Panel]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for name, p in raw["panels"].items():
        systems = []
        for s in p["systems"]:
            if isinstance(s, str):                       # reference to a system of another panel: "S:*" or "S:<name>"
                pan, sys_name = s.split(":", 1)
                src = out[pan].systems
                systems += [x for x in src if sys_name in ("*", x.name)]
            else:
                systems.append(PanelSystem(s["name"], list(s["runs"]), s["source"], s["family"],
                                           s.get("reference"), s.get("note", "")))
        names = [s.name for s in systems]
        assert len(names) == len(set(names)), f"panel {name}: duplicate system names"
        out[name] = Panel(name, p["docs"], systems, p.get("purpose", ""))
    return out


def run_source_dir(repo_root: str | Path, system: PanelSystem, run_id: str) -> Path:
    return Path(repo_root) / "notebooks" / system.source / "workspace" / "runs" / run_id


def required_files(panels: Mapping[str, Panel], repo_root: str | Path) -> pd.DataFrame:
    """One row per file a panel needs: run files and committed reference tables."""
    rows, seen = [], set()
    for pan in panels.values():
        for s in pan.systems:
            for r in s.runs:
                for f in ("predictions.csv", "meta.json"):
                    p = run_source_dir(repo_root, s, r) / f
                    if p not in seen:
                        seen.add(p); rows.append({"panel": pan.name, "system": s.name, "kind": "run", "path": str(p),
                                                  "exists": p.exists()})
            ref = s.reference or {}
            if "file" in ref:
                p = Path(repo_root) / ref["file"]
                if p not in seen:
                    seen.add(p); rows.append({"panel": pan.name, "system": s.name, "kind": "reference", "path": str(p),
                                              "exists": p.exists()})
    return pd.DataFrame(rows)


def preflight(panels: Mapping[str, Panel], repo_root: str | Path, extra: Sequence[str | Path] = ()) -> pd.DataFrame:
    """Raise FileNotFoundError listing EVERY missing file before any long computation starts."""
    df = required_files(panels, repo_root)
    extra_rows = [{"panel": "-", "system": "-", "kind": "extra", "path": str(p), "exists": Path(p).exists()} for p in extra]
    if extra_rows:
        df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)
    missing = df[~df["exists"]]
    if len(missing):
        raise FileNotFoundError(f"{len(missing)} required file(s) missing:\n" + "\n".join(missing["path"].tolist()))
    print(f"preflight: all {len(df)} required files present "
          f"({(df.kind == 'run').sum()} run files, {(df.kind == 'reference').sum()} reference tables, {len(extra_rows)} other)")
    return df


def copy_runs(panels: Mapping[str, Panel], repo_root: str | Path, ws) -> int:
    """Copy predictions.csv + meta.json of every panel run from its canonical workspace into ``ws.runs``.
    Never overwrites a run folder that already exists (06_working_agreements rule 10). raw_outputs.jsonl is not copied."""
    n = 0
    for pan in panels.values():
        for s in pan.systems:
            for r in s.runs:
                dst = Path(ws.runs) / r
                if (dst / "predictions.csv").exists() and (dst / "meta.json").exists():
                    continue
                dst.mkdir(parents=True, exist_ok=True)
                for f in ("predictions.csv", "meta.json"):
                    shutil.copy2(run_source_dir(repo_root, s, r) / f, dst / f)
                n += 1
    return n


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
@dataclass
class ScoredSystem:
    name: str
    family: str
    doc_ids: tuple[str, ...]
    counts: dict[str, list[np.ndarray]]               # metric -> one array per run (seed)
    preds: list[dict[str, list[Mention]]] = field(repr=False, default_factory=list)
    metas: list[dict] = field(repr=False, default_factory=list)
    runs: list[str] = field(default_factory=list)


def load_run_checked(ws, run_id: str, docs: Sequence[Doc]) -> tuple[dict[str, list[Mention]], dict]:
    """runs.load_run plus coverage checks: the run processed every requested document (meta.json), and every document
    in its predictions file is one it says it processed. LLM predictions.csv omit zero-prediction documents; those are
    scored as empty, which is correct because they are in doc_ids_covered."""
    from .runs import load_run
    preds, meta = load_run(ws, run_id)
    covered = set(meta["doc_ids_covered"])
    missing = [d.doc_id for d in docs if d.doc_id not in covered]
    if missing:
        raise ValueError(f"{run_id} did not process {len(missing)} requested documents, e.g. {missing[:3]}")
    stray = set(preds) - covered
    if stray:
        raise ValueError(f"{run_id}: predictions for {len(stray)} documents not in doc_ids_covered, e.g. {sorted(stray)[:3]}")
    return preds, meta


def score_system(ws, system: PanelSystem, docs: Sequence[Doc], metrics: Sequence[str] | None = None,
                 registry: Mapping[str, tuple] | None = None) -> ScoredSystem:
    reg = registry or METRICS
    names = list(metrics or reg)
    counts: dict[str, list[np.ndarray]] = {m: [] for m in names}
    preds_l, metas = [], []
    for r in system.runs:
        preds, meta = load_run_checked(ws, r, docs)
        preds_l.append(preds); metas.append(meta)
        for m in names:
            a = reg[m][0](preds, docs)
            assert a.shape[0] == len(docs)
            counts[m].append(a)
    return ScoredSystem(system.name, system.family, tuple(d.doc_id for d in docs), counts, preds_l, metas, list(system.runs))


def add_metric(scored: Sequence[ScoredSystem], docs: Sequence[Doc], name: str, registry: Mapping[str, tuple]) -> None:
    """Score an extra metric for already-loaded systems (no re-reading of run files)."""
    assert_aligned(scored, docs)
    for s in scored:
        s.counts[name] = [registry[name][0](p, docs) for p in s.preds]


def assert_aligned(scored: Sequence[ScoredSystem], docs: Sequence[Doc] | None = None) -> tuple[str, ...]:
    ids = scored[0].doc_ids
    for s in scored[1:]:
        assert s.doc_ids == ids, f"document lists differ between {scored[0].name} and {s.name}"
    if docs is not None:
        assert ids == tuple(d.doc_id for d in docs), "document list differs from the scored one"
    return ids


def _stat(metric: str, registry=None):
    st = (registry or METRICS)[metric][1]
    return S.STATS[st] if isinstance(st, str) else st


def point(s: ScoredSystem, metric: str, registry=None) -> float:
    """Metric on the original documents; mean over seeds (as stats.ci / stats.paired_diff)."""
    fn = _stat(metric, registry)
    return float(np.mean([fn(a.sum(axis=0, keepdims=True))[0] for a in s.counts[metric]]))


class ReplicateCache:
    """Bootstrap distributions per (system, metric) on one shared index matrix."""

    def __init__(self, idx: np.ndarray, registry=None):
        self.idx, self.registry, self._c = idx, registry, {}

    @property
    def B(self) -> int:
        return self.idx.shape[0]

    def get(self, s: ScoredSystem, metric: str) -> np.ndarray:
        assert len(s.doc_ids) == self.idx.shape[1], f"{s.name}: {len(s.doc_ids)} documents, index matrix has {self.idx.shape[1]}"
        key = (s.name, s.doc_ids, metric)
        if key not in self._c:
            self._c[key] = S.replicate_metric(s.counts[metric], self.idx, _stat(metric, self.registry))
        return self._c[key]


def system_table(scored: Sequence[ScoredSystem], metrics: Sequence[str], idx_ci: np.ndarray, registry=None) -> pd.DataFrame:
    """Point estimate and 95% percentile CI per system and metric (CIs on the project's 1,000-row matrix)."""
    assert_aligned(scored)
    cache = ReplicateCache(idx_ci, registry)
    rows = []
    for s in scored:
        row = {"system": s.name, "family": s.family, "n_runs": len(s.runs)}
        for m in metrics:
            d = cache.get(s, m)
            row[m] = point(s, m, registry)
            row[f"{m}_lo"], row[f"{m}_hi"] = float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Contrasts, FDR, tiers, verdicts
# --------------------------------------------------------------------------- #
def bootstrap_p(c: np.ndarray) -> float:
    """Two-sided bootstrap p for 'contrast differs from 0', floored at 1/B."""
    B = len(c)
    p = 2 * min(float((c <= 0).mean()), float((c >= 0).mean()))
    return float(min(1.0, max(p, 1.0 / B)))


def pair_type(a: ScoredSystem, b: ScoredSystem) -> str:
    return f"within-{a.family}" if a.family == b.family else "cross-family"


def contrast_table(scored: Sequence[ScoredSystem], metric_pairs: Sequence[tuple[str, str]], cache: ReplicateCache,
                   registry=None, alpha: float = 0.05) -> pd.DataFrame:
    """One row per (system pair, metric pair): delta_X = X(A) - X(B), delta_Y likewise, contrast c = delta_X - delta_Y."""
    assert_aligned(scored)
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    rows = []
    for a, b in combinations(scored, 2):
        for mx, my in metric_pairs:
            rx = cache.get(a, mx) - cache.get(b, mx)
            ry = cache.get(a, my) - cache.get(b, my)
            c = rx - ry
            dx = point(a, mx, registry) - point(b, mx, registry)
            dy = point(a, my, registry) - point(b, my, registry)
            rows.append({
                "A": a.name, "B": b.name, "pair_type": pair_type(a, b), "X": mx, "Y": my,
                "delta_X": dx, "delta_X_lo": float(np.quantile(rx, lo_q)), "delta_X_hi": float(np.quantile(rx, hi_q)),
                "delta_Y": dy, "delta_Y_lo": float(np.quantile(ry, lo_q)), "delta_Y_hi": float(np.quantile(ry, hi_q)),
                "contrast": dx - dy, "contrast_lo": float(np.quantile(c, lo_q)), "contrast_hi": float(np.quantile(c, hi_q)),
                "p": bootstrap_p(c), "n_boot": cache.B,
            })
    return pd.DataFrame(rows)


def bh_fdr(p: Sequence[float], q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg adjusted p-values and rejections at level q."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p.copy(), np.zeros(0, dtype=bool)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return adj, adj <= q


def add_tiers(tab: pd.DataFrame, q: float = 0.05) -> pd.DataFrame:
    """BH within the whole table (= one family) and the three reversal tiers of spec 09 section 6.1."""
    t = tab.copy()
    t["p_bh"], t["bh_reject"] = bh_fdr(t["p"].values, q)
    t["tier1_point_reversal"] = (t["delta_X"] * t["delta_Y"]) < 0
    t["tier2_significant"] = t["tier1_point_reversal"] & t["bh_reject"]
    x_ex = (t["delta_X_lo"] > 0) | (t["delta_X_hi"] < 0)
    y_ex = (t["delta_Y_lo"] > 0) | (t["delta_Y_hi"] < 0)
    t["tier3_strict"] = t["tier2_significant"] & x_ex & y_ex
    t["contrast_halfwidth"] = (t["contrast_hi"] - t["contrast_lo"]) / 2
    return t


def reversal_verdict(tab: pd.DataFrame, negative_clean: bool | None, tol: float = 0.03) -> str:
    """Three-valued verdict of spec 09 section 6.3 for a family table that went through ``add_tiers``."""
    if negative_clean is False:
        return "NO VERDICT (negative control not clean)"
    if negative_clean is None:
        return "UNDECIDED (negative control missing)"
    if bool(tab["tier2_significant"].any()):
        return "SUPPORTED"
    if bool((tab["contrast_halfwidth"] <= tol).all()):
        return "NOT SUPPORTED"
    return "UNDECIDED"


def tier_summary(tab: pd.DataFrame, by: Sequence[str] = ("X", "Y")) -> pd.DataFrame:
    g = tab.groupby(list(by))
    return pd.DataFrame({"contrasts": g.size(), "tier1": g["tier1_point_reversal"].sum(),
                         "tier2": g["tier2_significant"].sum(), "tier3": g["tier3_strict"].sum(),
                         "max_halfwidth": g["contrast_halfwidth"].max()}).reset_index()


# --------------------------------------------------------------------------- #
# Kendall tau-b (vectorised over bootstrap replicates)
# --------------------------------------------------------------------------- #
def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Tau-b between the rows of x and y, shape (B, n) -> (B,); 1-D inputs give a scalar array of shape (1,)."""
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    i, j = np.triu_indices(x.shape[1], 1)
    dx, dy = np.sign(x[:, i] - x[:, j]), np.sign(y[:, i] - y[:, j])
    num = (dx * dy).sum(axis=1)
    den = np.sqrt((dx != 0).sum(axis=1).astype(float) * (dy != 0).sum(axis=1))
    return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)


def kendall_table(scored: Sequence[ScoredSystem], metric_pairs: Sequence[tuple[str, str]], cache: ReplicateCache,
                  registry=None) -> pd.DataFrame:
    assert_aligned(scored)
    rows = []
    for mx, my in metric_pairs:
        px = np.array([point(s, mx, registry) for s in scored]); py = np.array([point(s, my, registry) for s in scored])
        rx = np.stack([cache.get(s, mx) for s in scored], axis=1); ry = np.stack([cache.get(s, my) for s in scored], axis=1)
        tr = kendall_tau_b(rx, ry)
        rows.append({"X": mx, "Y": my, "n_systems": len(scored), "tau_b": float(kendall_tau_b(px, py)[0]),
                     "tau_lo": float(np.nanquantile(tr, 0.025)), "tau_hi": float(np.nanquantile(tr, 0.975)),
                     "share_replicates_tau_eq_1": float(np.mean(tr >= 1 - 1e-12))})
    return pd.DataFrame(rows)


def ranking_table(scored: Sequence[ScoredSystem], metrics: Sequence[str], registry=None) -> pd.DataFrame:
    """Rank (1 = best) of each system under each metric, from point estimates; ties share the minimum rank."""
    df = pd.DataFrame({m: [point(s, m, registry) for s in scored] for m in metrics}, index=[s.name for s in scored])
    return df.rank(ascending=False, method="min").astype(int)


# --------------------------------------------------------------------------- #
# Per-document disagreement (gate G5 of 4.2) and per-system context
# --------------------------------------------------------------------------- #
def per_doc_f1(counts_per_seed: Sequence[np.ndarray]) -> np.ndarray:
    """(n_docs,) micro-F1 per document, mean over seeds; NaN where a document has no gold and no prediction."""
    vals = []
    for a in counts_per_seed:
        t = a.sum(axis=1).astype(float)                       # (docs, 3)
        f = S._f1(t[:, 0], t[:, 1], t[:, 2])
        f[(t[:, 0] + t[:, 1] + t[:, 2]) == 0] = np.nan
        vals.append(f)
    if len(vals) == 1:
        return vals[0]
    import warnings
    with warnings.catch_warnings():                           # all-NaN columns (empty in every seed) stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.vstack(vals), axis=0)


def disagreement_cases(scored: Sequence[ScoredSystem], mx: str, my: str) -> pd.DataFrame:
    """(document, system pair) cases where per-document F1 under mx and my order the two systems oppositely."""
    ids = assert_aligned(scored)
    f = {(s.name, m): per_doc_f1(s.counts[m]) for s in scored for m in (mx, my)}
    rows = []
    for a, b in combinations(scored, 2):
        dx = f[(a.name, mx)] - f[(b.name, mx)]
        dy = f[(a.name, my)] - f[(b.name, my)]
        for k in np.where(dx * dy < 0)[0]:                    # NaN compares False -> skipped
            rows.append({"doc_id": ids[k], "doc_idx": int(k), "A": a.name, "B": b.name,
                         f"{mx}_A": f[(a.name, mx)][k], f"{mx}_B": f[(b.name, mx)][k],
                         f"{my}_A": f[(a.name, my)][k], f"{my}_B": f[(b.name, my)][k],
                         "prefers_by_" + mx: a.name if dx[k] > 0 else b.name})
    return pd.DataFrame(rows)


def mention_keys(preds: Mapping[str, Sequence[Mention]], doc_ids: Sequence[str]) -> set:
    ids = set(doc_ids)
    return {(d, m.start, m.end, m.label) for d, ms in preds.items() if d in ids for m in ms}


def context_table(scored: Sequence[ScoredSystem], docs: Sequence[Doc], reference: str | None = None) -> pd.DataFrame:
    """Per-system context for interpreting reversals (spec 09 6.1 step 8 and working agreement 7): five-way errors,
    spurious per gold mention, parse-failure rate, and mention agreement (Jaccard of (doc, start, end, label)) with a
    reference system. Seeds are summed for errors and averaged for rates."""
    ids = assert_aligned(scored, docs)
    ref = next((s for s in scored if s.name == reference), None)
    ref_keys = mention_keys(ref.preds[0], ids) if ref else None
    rows = []
    for s in scored:
        eb = [ev.error_breakdown(p, docs) for p in s.preds]
        tot = {e: float(np.mean([x[e] for x in eb])) for e in ev.ERROR_TYPES + ("n_gold", "n_pred")}
        pf = [m.get("parse_failure_rate") for m in s.metas if m.get("parse_failure_rate") is not None]
        row = {"system": s.name, **{k: round(v, 1) for k, v in tot.items()},
               "spurious_per_gold": tot["spurious"] / max(1, tot["n_gold"]),
               "parse_failure_rate": float(np.mean(pf)) if pf else float("nan")}
        if ref_keys is not None:
            k = mention_keys(s.preds[0], ids)
            row[f"agreement_with_{reference}"] = len(k & ref_keys) / max(1, len(k | ref_keys))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Gate G0: regression against committed numbers
# --------------------------------------------------------------------------- #
def reference_value(repo_root: str | Path, ref: dict) -> tuple[float, float, str]:
    """(value, tolerance, source) of a committed reference. ``ref`` is either {"value", "tol", "source"} or
    {"file", "where": {col: value}, "col", "tol"}."""
    if "value" in ref:
        return float(ref["value"]), float(ref.get("tol", 5e-4)), ref.get("source", "")
    df = pd.read_csv(Path(repo_root) / ref["file"])
    sel = np.ones(len(df), dtype=bool)
    for k, v in ref.get("where", {}).items():
        sel &= df[k].astype(str).str.strip() == str(v)
    rows = df[sel]
    if len(rows) != 1:
        raise ValueError(f"reference {ref} selects {len(rows)} rows, expected 1")
    return float(rows.iloc[0][ref["col"]]), float(ref.get("tol", 1e-9)), ref["file"]


def regression_check(scored: Sequence[ScoredSystem], systems: Sequence[PanelSystem], repo_root: str | Path,
                     metric: str = "exact_typed") -> pd.DataFrame:
    """Typed exact F1 of every system with a reference equals the committed value within its tolerance."""
    by = {s.name: s for s in scored}
    rows = []
    for ps in systems:
        if not ps.reference or ps.name not in by:
            continue
        val, tol, src = reference_value(repo_root, ps.reference)
        got = point(by[ps.name], metric)
        rows.append({"system": ps.name, "computed": got, "committed": val, "abs_diff": abs(got - val), "tol": tol,
                     "ok": abs(got - val) <= tol, "source": src})
    return pd.DataFrame(rows)


def index_prefix_ok(n_docs: int, B_big: int, B_small: int = S.N_BOOTSTRAP, seed: int = S.BOOTSTRAP_SEED) -> bool:
    """The first B_small rows of the B_big index matrix equal the B_small matrix (numpy draws row-major)."""
    return bool((S.bootstrap_indices(n_docs, B_big, seed)[:B_small] == S.bootstrap_indices(n_docs, B_small, seed)).all())
