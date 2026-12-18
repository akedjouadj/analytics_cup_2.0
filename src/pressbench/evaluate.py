"""Score every metric on the phase table against three references: a coin (D = 0), the
pre-registered baseline B0, and ball location L0. Plus each metric's D once location is held fixed."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from skillscore import skill_table

from .metrics import REGISTRY, STYLE

BASELINE = "B0"
LOCATION = "L0"
PRIMARY = "Y1_shot"
ROBUSTNESS = ["Y2_epv", "Y3_xthreat", "Y4_goal"]
LOC_BIN_M = 10.0

EXTRA = {
    "P1": {"label": "Placebo: random noise", "source": "sanity check"},
    "P2": {"label": "Placebo: baseline + small noise", "source": "sanity check"},
}


def specs() -> dict:
    out = {k: {kk: v[kk] for kk in ("good", "label", "source")} for k, v in REGISTRY.items()}
    out.update(STYLE)
    return out


def oriented_signals(df: pd.DataFrame, seed: int = 0) -> dict:
    """name -> signal where higher should mean MORE danger conceded (so positive D = metric is right)."""
    sig = {k: (-s["good"]) * df[k].to_numpy(dtype=float) for k, s in specs().items()}
    rng = np.random.default_rng(seed)
    base = sig[BASELINE]
    sig["P1"] = rng.normal(size=len(df))
    sig["P2"] = base + rng.normal(scale=0.05 * np.nanstd(base), size=len(df))
    return sig


def location_strata(df: pd.DataFrame) -> np.ndarray:
    b = np.floor(df[LOCATION].to_numpy(dtype=float) / LOC_BIN_M)
    return (df["stratum"].astype(str) + "|" + pd.Series(b).astype(str).to_numpy()).to_numpy()


def leaderboard(df: pd.DataFrame, target: str = PRIMARY, replicates: int = 1000, seed: int = 0) -> pd.DataFrame:
    df = df.dropna(subset=[target, LOCATION]).reset_index(drop=True)
    sig = oriented_signals(df, seed)
    y = df[target].to_numpy(dtype=float)
    binary = set(np.unique(y)) <= {0, 1}
    cl = df["match_id"].to_numpy()
    phase = df["stratum"].astype(str).to_numpy()
    kw = dict(replicates=replicates, seed=seed, binary=binary)
    a = pd.DataFrame(skill_table(sig, y, BASELINE, cl, strata=phase, **kw)).set_index("name")
    b = pd.DataFrame(skill_table(sig, y, LOCATION, cl, strata=phase, **kw)).set_index("name")
    c = pd.DataFrame(skill_table(sig, y, BASELINE, cl, strata=location_strata(df), **kw)).set_index("name")
    out = a[["n", "d", "d_lo", "d_hi"]].copy()
    out[["skill_b0", "skill_b0_lo", "skill_b0_hi"]] = a[["skill", "skill_lo", "skill_hi"]]
    out[["skill_loc", "skill_loc_lo", "skill_loc_hi"]] = b[["skill", "skill_lo", "skill_hi"]]
    out[["d_beyond_loc", "d_beyond_loc_lo", "d_beyond_loc_hi"]] = c[["d", "d_lo", "d_hi"]]
    meta = {**specs(), **EXTRA}
    out["label"] = [meta[k]["label"] for k in out.index]
    out["source"] = [meta[k]["source"] for k in out.index]
    base = sig[BASELINE]
    rho = []
    for k in out.index:
        ok = ~np.isnan(sig[k]) & ~np.isnan(base)
        rho.append(spearmanr(sig[k][ok], base[ok]).statistic)
    out["rho_with_b0"] = rho
    out["target"] = target
    out = out.reset_index().rename(columns={"index": "name"})
    return out.sort_values("d", ascending=False).reset_index(drop=True)


def _fmt(v, lo=None, hi=None):
    if v is None or pd.isna(v):
        return "—"
    s = f"{v:+.3f}"
    if lo is not None and not pd.isna(lo):
        s += f" [{lo:+.3f}, {hi:+.3f}]"
    return s


def _mark(lo, hi):
    if pd.isna(lo):
        return ""
    return " ✅" if lo > 0 else (" ❌" if hi < 0 else "")


def markdown_table(board: pd.DataFrame) -> str:
    lines = ["| | Metric (source) | D vs coin | Skill vs B0 | Skill vs location | D beyond location |",
             "|---|---|---|---|---|---|"]
    for _, r in board.iterrows():
        lines.append(
            f"| {r['name']} | {r.label} ({r.source}) | {_fmt(r.d, r.d_lo, r.d_hi)}{_mark(r.d_lo, r.d_hi)} "
            f"| {_fmt(r.skill_b0)} | {_fmt(r.skill_loc)}{_mark(r.skill_loc_lo, r.skill_loc_hi)} "
            f"| {_fmt(r.d_beyond_loc, r.d_beyond_loc_lo, r.d_beyond_loc_hi)}{_mark(r.d_beyond_loc_lo, r.d_beyond_loc_hi)} |")
    return "\n".join(lines)


def figure(board: pd.DataFrame, path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = board[~board.name.isin(["P2"])].sort_values("d").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 7.2), dpi=150)
    y = np.arange(len(b))
    d0 = float(board.loc[board.name == BASELINE, "d"].iloc[0])
    dl = float(board.loc[board.name == LOCATION, "d"].iloc[0])
    ax.axvline(0, color="#24292f", lw=1)
    ax.axvline(d0, color="#cf222e", lw=1.2, ls="--")
    ax.axvline(dl, color="#0969da", lw=1.2, ls="--")
    ax.text(d0, len(b) - 0.2, " pre-registered\n baseline B0", color="#cf222e", fontsize=7.5, va="top")
    ax.text(dl, len(b) - 0.2, " ball location\n L0", color="#0969da", fontsize=7.5, va="top")
    ax.text(0, -1.3, " coin", color="#24292f", fontsize=7.5)
    ax.errorbar(b.d, y, xerr=[b.d - b.d_lo, b.d_hi - b.d], fmt="o", color="#24292f", ms=5, capsize=2,
                lw=1, label="D (within phase type)")
    ax.errorbar(b.d_beyond_loc, y + 0.28, xerr=[b.d_beyond_loc - b.d_beyond_loc_lo, b.d_beyond_loc_hi - b.d_beyond_loc],
                fmt="s", color="#1a7f37", ms=4, capsize=2, lw=1, alpha=0.85, label="D beyond location (within 10 m bins)")
    ax.set_yticks(y + 0.14)
    ax.set_yticklabels([f"{n}  {l}" for n, l in zip(b.name, b.label)], fontsize=8)
    ax.set_xlabel("Somers' D of 'phase leads to a shot' on the metric  (>0: orders danger correctly)", fontsize=9)
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_ylim(-1.6, len(b) + 0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
