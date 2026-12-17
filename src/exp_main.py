"""Experiment 1: main comparison of all models with default hyperparameters.

* repeated stratified CV (5 x 3) on the training split -> mean ± std of all metrics;
* fit on the full training split, evaluate once on the test split;
* paired tests of RF / XGBoost against DT / LR (McNemar on test, corrected t-test on CV).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src import models as M
from src import plotting as P
from src.context import Context
from src.metrics import METRIC_NAMES, compute_metrics, per_class_metrics
from src.reporting import pm, save_table, section, show
from src.stats_tests import corrected_resampled_ttest, mcnemar_exact

PAIRS = [("RandomForest", "DecisionTree"), ("RandomForest", "LogisticRegression"),
         ("XGBoost", "DecisionTree"), ("XGBoost", "LogisticRegression")]


def cv_table(ctx: Context, names: list[str]) -> pd.DataFrame:
    """CV table sorted by macro F1, with mean ± std strings for printing."""
    df = ctx.cv_frame(names).sort_values("f1_macro_mean", ascending=False)
    return df


def ttest(ctx: Context, a: str, b: str, metric: str = "f1_macro") -> dict[str, float]:
    """Corrected resampled t-test between two registered candidates."""
    n = len(ctx.split.y_train)
    n_test = n // C.CV_FOLDS
    return corrected_resampled_ttest(ctx[a].cv[metric], ctx[b].cv[metric], n - n_test, n_test)


def run(ctx: Context) -> None:
    """Run experiment 1 and register the default models in the context."""
    s = ctx.split
    section("1a. Main comparison: repeated stratified CV (5 folds x 3 repeats) on the training split")
    names = list(M.base_models())
    for name, model in M.base_models().items():
        ctx.register(name, "default", model)
    cv = cv_table(ctx, names)
    save_table(cv, "main_cv")
    pretty = pd.DataFrame({"model": cv["model"]})
    for m in METRIC_NAMES:
        pretty[m] = [pm(a, b) for a, b in zip(cv[f"{m}_mean"], cv[f"{m}_std"])]
    show(pretty)
    print("(std uses ddof=1 over the 15 folds; false_alarm = normal samples flagged as a fault)")

    section("1b. Main comparison: fit on full training split, evaluate once on the test split")
    rows, per_class, preds = [], [], {}
    for name in names:
        y_pred = ctx.fitted(name).predict(s.X_test)
        preds[name] = y_pred
        rows.append({"model": name, **compute_metrics(s.y_test, y_pred),
                     "n_errors": int((y_pred != s.y_test).sum())})
        pc = per_class_metrics(s.y_test, y_pred)
        pc.insert(0, "model", name)
        per_class.append(pc)
    test = pd.DataFrame(rows).set_index("model").loc[cv["model"]].reset_index()
    save_table(test, "main_test")
    show(test)
    per_class = pd.concat(per_class, ignore_index=True)
    save_table(per_class, "main_test_per_class")
    print("\nPer-class F1 on the test split:")
    show(per_class.pivot(index="model", columns="class", values="f1").loc[cv["model"], C.CLASS_NAMES], index=True)
    print("\nPer-class recall on the test split:")
    show(per_class.pivot(index="model", columns="class", values="recall").loc[cv["model"], C.CLASS_NAMES], index=True)

    section("1c. Paired statistical tests (A vs B)")
    stat_rows = []
    for a, b in PAIRS:
        mc = mcnemar_exact(s.y_test, preds[a], preds[b])
        tt = ttest(ctx, a, b, "f1_macro")
        tt_acc = ttest(ctx, a, b, "accuracy")
        stat_rows.append({"A": a, "B": b,
                          "test_A_right_B_wrong": mc["a_right_b_wrong"], "test_A_wrong_B_right": mc["a_wrong_b_right"],
                          "mcnemar_exact_p": mc["p_value"],
                          "cv_f1_diff_A_minus_B": tt["mean_diff"], "cv_f1_t": tt["t"], "cv_f1_corrected_p": tt["p_value"],
                          "cv_acc_diff_A_minus_B": tt_acc["mean_diff"], "cv_acc_corrected_p": tt_acc["p_value"]})
    stats_df = pd.DataFrame(stat_rows)
    save_table(stats_df, "stats_tests")
    show(stats_df)
    print("McNemar: exact binomial test on discordant test samples. "
          "t-test: Nadeau-Bengio corrected resampled t-test, 15 paired folds, df=14, two-sided.")

    _figure(cv[cv["model"] != "Dummy (most frequent)"], test)


def _figure(cv: pd.DataFrame, test: pd.DataFrame) -> None:
    """fig04: dot plot of CV macro F1 (mean ± std) with the test score.

    A dot plot is used instead of bars: all models sit between 0.97 and 1.00,
    and bars on a truncated axis would exaggerate the differences.
    """
    cv = cv.iloc[::-1]  # best at the top
    test = test.set_index("model")
    fig, ax = plt.subplots(figsize=(P.ONE_COL, 2.4))
    y = np.arange(len(cv))
    ax.errorbar(cv["f1_macro_mean"], y, xerr=cv["f1_macro_std"], fmt="o", color=P.NEUTRAL,
                ms=4, capsize=2, lw=1, label="CV mean ± std (15 folds)")
    ax.scatter(test.loc[cv["model"], "f1_macro"], y, marker="x", color="#ec4647", s=16, lw=1,
               label="Test split", zorder=3)
    ax.set_yticks(y, cv["model"])
    ax.set_xlabel("Macro F1")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.3)
    P.save_fig(fig, "fig04_model_comparison")
