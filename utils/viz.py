"""
Plot helpers. Every function returns the matplotlib Figure; call ``save(fig, ws, name)`` to persist PNG + SVG.
In dry-run mode each figure carries a diagonal 'DRY RUN - SYNTHETIC' watermark so it can never be mistaken
for a real result.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .config import ROLES, ROLE_SHORT
from .evaluator import ERROR_TYPES

DRY_RUN = False

ERR_COLORS = {"correct": "#2a9d8f", "wrong_role": "#e9c46a", "boundary": "#f4a261", "missed": "#457b9d",
              "spurious": "#e76f51"}
ROLE_COLORS = dict(zip(ROLES, ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#8d99ae"]))
SERIES = ["#1d3557", "#e63946", "#2a9d8f", "#f4a261", "#6a4c93", "#8d99ae"]


def set_style(dry_run: bool = False) -> None:
    global DRY_RUN
    DRY_RUN = dry_run
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "figure.facecolor": "white", "axes.facecolor": "#fbfbfd",
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "-", "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelsize": 10.5,
        "legend.frameon": False, "font.size": 10, "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def _wm(fig) -> None:
    if DRY_RUN:
        fig.text(0.5, 0.5, "DRY RUN · SYNTHETIC DATA", fontsize=34, color="red", alpha=0.10, ha="center",
                 va="center", rotation=25, weight="bold", zorder=100)


def save(fig, ws, name: str) -> None:
    _wm(fig)
    for ext in ("png", "svg"):
        fig.savefig(Path(ws.figures) / f"{name}.{ext}", bbox_inches="tight")


def show(fig):
    _wm(fig)
    plt.show()


def _pct(ax, axis="y"):
    fmt = mpl.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# --------------------------------------------------------------------------- #
# Generic
# --------------------------------------------------------------------------- #
def bars_with_ci(labels: Sequence[str], pts, los, his, title="", xlabel="", colors=None, ref_line=None,
                 ref_label=None, horizontal=True, annotate=True, figsize=None, lim=None):
    """lim=(lo, hi) zooms the value axis (bars then start at lo; a note is added so the truncation is explicit)."""
    pts, los, his = map(np.asarray, (pts, los, his))
    n = len(labels); colors = colors or SERIES[:1] * n
    fig, ax = plt.subplots(figsize=figsize or ((7.5, 0.55 * n + 1.6) if horizontal else (0.9 * n + 3, 4.2)))
    pos = np.arange(n)
    err = np.vstack([pts - los, his - pts])
    if horizontal:
        ax.barh(pos, pts, xerr=err, color=colors, alpha=.9, capsize=3, error_kw={"lw": 1.2})
        ax.set_yticks(pos); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.set_xlabel(xlabel); _pct(ax, "x")
        ax.set_xlim(*(lim or (0, min(1.08, max(his) * 1.12 + 0.02))))
        if lim: ax.set_xlabel(f"{xlabel}   (axis zoomed to {lim[0]:.0%}–{lim[1]:.0%})")
        if ref_line is not None:
            ax.axvline(ref_line, color="crimson", ls="--", lw=1.2, label=ref_label); ax.legend(loc="lower left")
        if annotate:
            for i, (p, h) in enumerate(zip(pts, his)):
                ax.text(min(h + 0.004, (lim[1] if lim else 9) - 0.012), i, f" {p * 100:.1f}", va="center", fontsize=9)
    else:
        ax.bar(pos, pts, yerr=err, color=colors, alpha=.9, capsize=3, error_kw={"lw": 1.2})
        ax.set_xticks(pos); ax.set_xticklabels(labels, rotation=20, ha="right"); ax.set_ylabel(xlabel); _pct(ax, "y")
        ax.set_ylim(*(lim or (0, min(1.08, max(his) * 1.12 + 0.02))))
        if ref_line is not None:
            ax.axhline(ref_line, color="crimson", ls="--", lw=1.2, label=ref_label); ax.legend(loc="lower left")
        if annotate:
            for i, (p, h) in enumerate(zip(pts, his)):
                ax.text(i, h + 0.012, f"{p * 100:.1f}", ha="center", fontsize=9)
    ax.set_title(title); fig.tight_layout()
    return fig


def forest(labels, pts, los, his, title="", xlabel="difference (points)", scale=100, zero=True, colors=None, figsize=None):
    """Forest plot of paired differences; bars crossing zero are drawn grey."""
    n = len(labels); fig, ax = plt.subplots(figsize=figsize or (7.5, 0.6 * n + 1.5))
    for i, (p, lo, hi) in enumerate(zip(pts, los, his)):
        sig = lo > 0 or hi < 0
        c = (colors[i] if colors else ("#2a9d8f" if p > 0 else "#e63946")) if sig else "#8d99ae"
        ax.plot([lo * scale, hi * scale], [i, i], color=c, lw=3, solid_capstyle="round")
        ax.plot(p * scale, i, "o", color=c, ms=8, mec="white")
        ax.text(hi * scale + 0.3, i, f"{p * scale:+.1f} [{lo * scale:+.1f}, {hi * scale:+.1f}]", va="center", fontsize=8.5)
    if zero: ax.axvline(0, color="black", lw=1)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.set_title(title)
    ax.margins(x=0.35); fig.tight_layout(); return fig


def error_stack(df, normalise=False, title="Five-way error breakdown", include_correct=True, figsize=None):
    """df: index = system name, columns subset of ERROR_TYPES (counts)."""
    cols = [c for c in ERROR_TYPES if c in df.columns and (include_correct or c != "correct")]
    d = df[cols].astype(float)
    if normalise:
        d = d.div(d.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=figsize or (8.5, 0.55 * len(d) + 1.9))
    left = np.zeros(len(d))
    for c in cols:
        ax.barh(d.index, d[c], left=left, color=ERR_COLORS[c], label=c.replace("_", " "), edgecolor="white")
        for y, (l, v) in enumerate(zip(left, d[c])):
            tot = d.iloc[y].sum()
            if v / tot > 0.06:
                ax.text(l + v / 2, y, f"{v:.0%}" if normalise else f"{int(v)}", ha="center", va="center", fontsize=8, color="white")
        left += d[c].values
    ax.invert_yaxis(); ax.set_title(title); ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_xlabel("share of mentions" if normalise else "mentions"); ax.grid(axis="y", alpha=0)
    if normalise: _pct(ax, "x")
    fig.tight_layout(); return fig


def heatmap(mat, xlabels, ylabels, title="", fmt=".1f", cmap="YlGnBu", vmin=None, vmax=None, cbar_label="", figsize=None, scale=1):
    import seaborn as sns
    fmt = ".0f" if fmt == "d" else fmt
    fig, ax = plt.subplots(figsize=figsize or (0.95 * len(xlabels) + 3, 0.5 * len(ylabels) + 2))
    sns.heatmap(np.asarray(mat, float) * scale, annot=True, fmt=fmt, cmap=cmap, vmin=vmin, vmax=vmax, xticklabels=xlabels,
                yticklabels=ylabels, cbar_kws={"label": cbar_label}, ax=ax, linewidths=.5, linecolor="white")
    ax.set_title(title); ax.grid(False); plt.setp(ax.get_xticklabels(), rotation=30, ha="right"); fig.tight_layout(); return fig


def role_confusion_plot(cm, title="Role confusion on exactly matched spans"):
    lab = [ROLE_SHORT[r] for r in ROLES]
    fig = heatmap(cm, lab + ["MISSED"], lab + ["SPURIOUS"], title=title, fmt="d", cmap="Blues", cbar_label="mentions", figsize=(8, 6.2))
    fig.axes[0].set_xlabel("predicted role  →"); fig.axes[0].set_ylabel("gold role  →"); return fig


def per_role_bars(df, title="Per-role F1", ylabel="F1"):
    """df: index = role (ROLES order), columns = systems; values in [0,1]."""
    fig, ax = plt.subplots(figsize=(9.5, 4.3)); w = 0.8 / len(df.columns); x = np.arange(len(df))
    for k, c in enumerate(df.columns):
        ax.bar(x + k * w - 0.4 + w / 2, df[c].values, w, label=c, color=SERIES[k % len(SERIES)])
    ax.set_xticks(x); ax.set_xticklabels([ROLE_SHORT.get(i, i) for i in df.index]); _pct(ax); ax.set_ylim(0, 1.05)
    ax.set_title(title); ax.set_ylabel(ylabel); ax.legend(ncol=3); fig.tight_layout(); return fig


# --------------------------------------------------------------------------- #
# 1.4-specific
# --------------------------------------------------------------------------- #
def conflict_overview(summary: dict, title="Same string, different gold roles"):
    """Left: share of documents / mentions affected. Right: which role pairs collide."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.8), gridspec_kw={"width_ratios": [1, 1.5]})
    vals = [summary["share_docs_affected"], summary["share_mentions_in_conflicts"]]
    a.bar(["documents\naffected", "mentions inside\nconflicts"], vals, color=["#e76f51", "#457b9d"])
    for i, v in enumerate(vals): a.text(i, v + 0.004, f"{v:.1%}", ha="center", fontweight="bold")
    a.set_ylim(0, max(vals) * 1.3 + 0.01); _pct(a); a.set_title("Exposure to propagation")
    pc = summary["pair_counts"]
    if pc:
        items = pc.most_common(8)
        b.barh([" + ".join(ROLE_SHORT[r] for r in k) for k, _ in items], [v for _, v in items], color="#264653")
        b.invert_yaxis(); b.set_xlabel("(document, string) conflicts"); b.set_title("Colliding role pairs")
    else:
        b.text(0.5, 0.5, "no conflicts found", ha="center", va="center"); b.axis("off")
    fig.suptitle(title, fontweight="bold"); fig.tight_layout(); return fig


# --------------------------------------------------------------------------- #
# Curves (5.1, 1.1)
# --------------------------------------------------------------------------- #
def learning_curve(sizes, per_seed: Mapping[int, Sequence[float]], ci_lo=None, ci_hi=None, title="", ylabel="typed exact micro-F1",
                   hlines: Mapping[str, tuple[float, str]] | None = None, color="#1d3557", label="RoBERTa-base", figsize=(8.5, 5)):
    """per_seed: {seed: [metric at each size]}. Draws mean ± std band, each seed as a faint line, optional CI band."""
    fig, ax = plt.subplots(figsize=figsize)
    M = np.array([per_seed[s] for s in per_seed]); mu, sd = M.mean(0), (M.std(0, ddof=1) if M.shape[0] > 1 else np.zeros(M.shape[1]))
    for s, v in per_seed.items():
        ax.plot(sizes, v, color=color, alpha=.25, lw=1, marker="o", ms=3)
    if ci_lo is not None:
        ax.fill_between(sizes, ci_lo, ci_hi, color=color, alpha=.10, label="95% bootstrap CI (documents)")
    ax.fill_between(sizes, mu - sd, mu + sd, color=color, alpha=.25, label="± 1 s.d. over training seeds")
    ax.plot(sizes, mu, color=color, lw=2.5, marker="o", label=f"{label} (mean of {M.shape[0]} seeds)")
    for i, (x, y) in enumerate(zip(sizes, mu)): ax.annotate(f"{y * 100:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    for k, (name, (y, c)) in enumerate((hlines or {}).items()):
        ax.axhline(y, color=c, ls="--", lw=1.6); ax.text(sizes[0], y + .006, f" {name}: {y * 100:.1f}", color=c, fontsize=9, va="bottom")
    ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels([str(s) for s in sizes]); ax.minorticks_off()
    ax.set_xlabel("labelled training documents (log scale)"); ax.set_ylabel(ylabel); _pct(ax); ax.set_title(title); ax.legend(loc="lower right")
    fig.tight_layout(); return fig


def size_sweep(df, ref=None, title="Few-shot F1 vs. model size", ylabel="typed exact micro-F1"):
    """df columns: params_b, f1, lo, hi, quant4 (bool), label. ref = (value, lo, hi, name)."""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.fill_between(df.params_b, df.lo, df.hi, color="#e63946", alpha=.15, label="95% bootstrap CI")
    ax.plot(df.params_b, df.f1, "-", color="#e63946", lw=2.5, label="few-shot LLM")
    for r in df.itertuples():
        ax.plot(r.params_b, r.f1, "D" if r.quant4 else "o", ms=10, color="#e63946", mec="black" if r.quant4 else "white", zorder=5)
        ax.annotate(f"{r.label}\n{r.f1 * 100:.1f}" + ("\n(4-bit)" if r.quant4 else ""), (r.params_b, r.f1), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=8.5)
    if ref:
        v, lo, hi, name = ref
        ax.axhspan(lo, hi, color="#1d3557", alpha=.12); ax.axhline(v, color="#1d3557", lw=2, label=f"{name} ({v * 100:.1f})")
    ax.set_xscale("log"); ax.set_xticks(df.params_b); ax.set_xticklabels([f"{p:g}B" for p in df.params_b]); ax.minorticks_off()
    ax.set_xlabel("parameters (log scale)  ·  ◆ = 4-bit quantised (confound)"); ax.set_ylabel(ylabel); _pct(ax)
    ax.set_ylim(max(0, min(df.lo.min(), ref[1] if ref else 1) - 0.12), 1.02); ax.set_title(title); ax.legend(loc="lower right"); fig.tight_layout(); return fig


def loss_grid(histories: Mapping, title="Validation loss (FOLD 4) per epoch", ncols=4):
    """histories: {label: [history dicts]} – one panel per label, one line per seed; marks best epoch."""
    n = len(histories); nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.6 * nrows), squeeze=False, sharey=False)
    for ax, (lab, hs) in zip(axes.ravel(), histories.items()):
        for k, h in enumerate(hs):
            ax.plot(h["epoch"], h["val_loss"], marker="o", ms=3, color=SERIES[k % 6], label=f"seed {k + 1}")
            b = int(np.argmin(h["val_loss"])); ax.plot(h["epoch"][b], h["val_loss"][b], "*", ms=11, color=SERIES[k % 6], mec="black")
        ax.set_title(lab, fontsize=10); ax.set_xlabel("epoch", fontsize=8)
    for ax in axes.ravel()[n:]: ax.axis("off")
    fig.suptitle(title + "   (★ = checkpoint kept)", fontweight="bold"); fig.tight_layout(); return fig
