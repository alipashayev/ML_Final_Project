"""Experiment 3: compact-model study (accuracy vs. size and latency).

Grids over RandomForest (trees x depth) and XGBoost (rounds x depth). Each
configuration gets the shared 5 x 3 repeated CV, joblib size, node count and
single-sample latency. The Pareto front (max CV macro F1, min cost) is computed
over all grid points plus DecisionTree and LogisticRegression reference points.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src import models as M
from src import plotting as P
from src.context import Context
from src.exp_selection import significance_vs_best
from src.reporting import save_table, section, show

REFERENCE_POINTS = ["LogisticRegression", "DecisionTree", "DecisionTree (tuned)"]
Y_MIN = C.PARETO_Y_MIN  # lower y-limit of the Pareto plots


def rf_name(trees: int, depth: int | None) -> str:
    return f"RF[T={trees},d={'inf' if depth is None else depth}]"


def xgb_name(trees: int, depth: int) -> str:
    return f"XGB[T={trees},d={depth}]"


def pareto_mask(score: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """True for points not dominated by another (higher-or-equal score AND lower-or-equal cost, one strict)."""
    keep = np.ones(len(score), dtype=bool)
    for i in range(len(score)):
        dominated = (score >= score[i]) & (cost <= cost[i]) & ((score > score[i]) | (cost < cost[i]))
        keep[i] = not dominated.any()
    return keep


def run(ctx: Context) -> pd.DataFrame:
    """Run the grids, register every configuration and draw fig05 / fig06."""
    section("3. Compact-model study")
    configs = [(rf_name(t, d), "RF grid", M.make_rf(n_estimators=t, max_depth=d), t, d)
               for t in C.RF_GRID_TREES for d in C.RF_GRID_DEPTH]
    configs += [(xgb_name(t, d), "XGB grid", M.make_xgb(n_estimators=t, max_depth=d), t, d)
                for t in C.XGB_GRID_TREES for d in C.XGB_GRID_DEPTH]
    for name, family, model, _, _ in configs:
        ctx.register(name, family, model)

    sig = significance_vs_best(ctx).set_index("model")
    rows = []
    for name, family, _, t, d in configs + [(n, ctx[n].family, None, np.nan, np.nan) for n in REFERENCE_POINTS]:
        c = ctx[name]
        rows.append({"model": name, "family": family, "n_estimators": t, "max_depth_param": d,
                     "cv_f1_mean": c.cv["f1_macro"].mean(), "cv_f1_std": c.cv["f1_macro"].std(ddof=1),
                     "cv_fault_recall": c.cv["fault_recall"].mean(),
                     "p_vs_best": sig.loc[name, "p_vs_best"], "not_worse": bool(sig.loc[name, "not_worse"]),
                     **ctx.size_and_complexity(name), **ctx.latency(name)})
    df = pd.DataFrame(rows)
    df["size_kb"] = df["size_bytes"] / 1024
    df["pareto_size"] = pareto_mask(df["cv_f1_mean"].to_numpy(), df["size_bytes"].to_numpy())
    df["pareto_latency"] = pareto_mask(df["cv_f1_mean"].to_numpy(), df["latency_median_us"].to_numpy())
    save_table(df, "compact_grid")

    cols = ["model", "cv_f1_mean", "cv_f1_std", "cv_fault_recall", "p_vs_best", "size_kb", "total_nodes",
            "latency_median_us"]
    print(f"Best CV model in the whole pool so far: {sig['best_model'].iloc[0]}")
    print("\nPareto front, macro F1 vs size:")
    show(df.loc[df["pareto_size"], cols].sort_values("size_kb"))
    print("\nPareto front, macro F1 vs single-sample latency:")
    show(df.loc[df["pareto_latency"], cols].sort_values("latency_median_us"))
    print("\nFull RF grid (CV macro F1 mean), rows = trees, columns = max_depth:")
    rf = df[df["family"] == "RF grid"].pivot(index="n_estimators", columns="max_depth_param", values="cv_f1_mean")
    show(rf, index=True)
    print("\nFull XGB grid (CV macro F1 mean), rows = rounds, columns = max_depth:")
    xg = df[df["family"] == "XGB grid"].pivot(index="n_estimators", columns="max_depth_param", values="cv_f1_mean")
    show(xg, index=True)
    print(f"\nConfigurations not significantly worse than the best (p >= {C.SELECTION_ALPHA}): "
          f"{int(df['not_worse'].sum())} of {len(df)}")

    _pareto_figure(df, "size_kb", "pareto_size", "Model size (KB, log scale)", "fig05_pareto_size")
    _pareto_figure(df, "latency_median_us", "pareto_latency", "Single-sample latency (µs, median, log scale)",
                   "fig06_pareto_latency")
    return df


def _pareto_figure(df: pd.DataFrame, xcol: str, front_col: str, xlabel: str, fname: str) -> None:
    """Scatter of CV macro F1 vs cost; filled = not significantly worse than the best, line = Pareto front."""
    groups = [("RF grid", P.STYLE["RandomForest"], "RandomForest grid"),
              ("XGB grid", P.STYLE["XGBoost"], "XGBoost grid")]
    fig, ax = plt.subplots(figsize=(P.ONE_COL, 2.6))
    for fam, st, label in groups:
        g = df[df["family"] == fam]
        for nw, alpha_face in ((True, 1.0), (False, 0.0)):
            gg = g[g["not_worse"] == nw]
            ax.scatter(gg[xcol], gg["cv_f1_mean"], marker=st["marker"], s=16, lw=0.8,
                       edgecolor=st["color"], facecolor=st["color"] if nw else "none",
                       label=label if nw else None, zorder=3)
    labels = {"LogisticRegression": "LR", "DecisionTree": "DT (default)", "DecisionTree (tuned)": "DT (tuned)"}
    for name in REFERENCE_POINTS:
        r = df[df["model"] == name].iloc[0]
        st = P.style_for(name)
        ax.scatter(r[xcol], r["cv_f1_mean"], marker=st["marker"], s=34, lw=0.9, edgecolor=P.TEXT,
                   facecolor=st["color"] if r["not_worse"] else "white", zorder=4, label=labels[name])
    front = df[df[front_col]].sort_values(xcol)
    ax.step(front[xcol], front["cv_f1_mean"], where="post", color=P.TEXT, lw=0.8, ls="--",
            label="Pareto front", zorder=2)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CV macro F1")
    # Very small forests (1 tree, depth 3) score far lower; zoom on the relevant band.
    # The number of hidden configurations is stated in the report caption (report_assets: nParetoHidden).
    ax.set_ylim(Y_MIN, 1.0)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=3, handletextpad=0.3, columnspacing=1.0)
    ax.text(0.02, 0.97, "filled = not significantly worse than best\nhollow = significantly worse (p < 0.05)",
            transform=ax.transAxes, fontsize=6, color=P.MUTED, va="top")
    P.save_fig(fig, fname)
