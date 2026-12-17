"""Experiment 4: cost measurement (training time, latency, throughput, size, complexity).

Protocol is documented in src/models.py. Training time is measured twice:
with 1 thread (fair comparison) and with all cores. Single-sample latency uses
the same cached measurement as the selection rule (1000 timed calls on
training rows, 1 thread). Throughput predicts the whole test-sized batch
(features only, labels are not used).
"""

import pandas as pd

from src import models as M
from src.context import Context
from src.reporting import save_table, section, show

MAIN = ["LogisticRegression", "DecisionTree", "RandomForest", "XGBoost", "LightGBM", "HistGradientBoosting",
        "SVC (RBF)", "MLP (64,32)", "KNN (k=5)",
        "DecisionTree (tuned)", "RandomForest (tuned)", "XGBoost (tuned)"]


def cost_models(ctx: Context) -> list[str]:
    """Models in the cost table: defaults, tuned, compact best and the final model."""
    names = list(MAIN)
    for extra in (ctx.compact_best_name, ctx.final_name):
        if extra and extra not in names:
            names.append(extra)
    return names


def run(ctx: Context) -> pd.DataFrame:
    """Measure and save the cost table."""
    section("4. Cost measurement")
    s = ctx.split
    rows = []
    for name in cost_models(ctx):
        c = ctx[name]
        rows.append({
            "model": name,
            "cv_f1_mean": c.cv["f1_macro"].mean(),
            "train_s_1thread": M.training_time(c.template, s.X_train, s.y_train, all_cores=False),
            "train_s_allcores": M.training_time(c.template, s.X_train, s.y_train, all_cores=True),
            **ctx.latency(name),
            "throughput_per_s": M.batch_throughput(ctx.fitted(name), s.X_test),
            **ctx.size_and_complexity(name),
        })
    df = pd.DataFrame(rows)
    df["size_kb"] = df["size_bytes"] / 1024
    save_table(df, "cost")
    cols = ["model", "cv_f1_mean", "train_s_1thread", "train_s_allcores", "latency_median_us", "latency_p99_us",
            "throughput_per_s", "size_kb", "n_trees", "total_nodes", "max_depth", "n_params"]
    show(df[cols], digits=3)
    print("Latency: median / p99 of 1000 single-row predict() calls after 100 warm-up calls, 1 thread.\n"
          "Throughput: one predict() on 2200 rows, 1 thread, median of 5. Train time: median of 5 fits.\n"
          "n_trees for boosting = rounds x 4 classes. n_params: LR/MLP weights, SVC support-vector values, "
          "KNN stored training values (after scaler).")
    return df
