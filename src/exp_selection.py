"""Experiment 8: final-model selection by a rule fixed in config.py before any test number is seen.

Rule (see config.py):
  1. eligible = CV macro F1 not significantly different from the best CV model
     (corrected resampled t-test, two-sided p >= 0.05) AND CV fault recall >= 0.999;
  2. lowest median single-sample latency (values within 10 % of the minimum tie);
  3. ties -> smallest joblib size, then best CV macro F1 under sensor noise sigma=0.05.
Everything used by the rule comes from the training split (CV folds and
latency timed on training rows). The test split is only used afterwards to
report the chosen model's metrics.
"""

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

from src import config as C
from src.context import Context
from src.metrics import compute_metrics, cv_splitter
from src.reporting import save_table, section, show
from src.stats_tests import corrected_resampled_ttest

EXCLUDE = {"Dummy (most frequent)"}


def significance_vs_best(ctx: Context) -> pd.DataFrame:
    """Corrected t-test of every candidate's CV macro F1 against the best candidate."""
    names = [n for n in ctx.candidates if n not in EXCLUDE]
    df = ctx.cv_frame(names)
    best = df.loc[df["f1_macro_mean"].idxmax(), "model"]
    n = len(ctx.split.y_train)
    n_val = n // C.CV_FOLDS
    p = []
    for name in df["model"]:
        res = corrected_resampled_ttest(ctx[name].cv["f1_macro"], ctx[best].cv["f1_macro"], n - n_val, n_val)
        p.append(1.0 if name == best else res["p_value"])
    df["p_vs_best"] = p
    df["best_model"] = best
    df["not_worse"] = df["p_vs_best"] >= C.SELECTION_ALPHA
    df["recall_ok"] = df["fault_recall_mean"] >= C.MIN_FAULT_RECALL
    df["eligible"] = df["not_worse"] & df["recall_ok"]
    return df


def _noisy_cv_f1(ctx: Context, name: str) -> float:
    """Tie-breaker: mean CV macro F1 when validation folds get Gaussian noise (sigma=0.05)."""
    s = ctx.split
    rng = np.random.default_rng(C.RANDOM_STATE)
    scores = []
    for tr, va in cv_splitter().split(s.X_train, s.y_train):
        m = clone(ctx[name].template).fit(s.X_train[tr], s.y_train[tr])
        Xn = s.X_train[va] + rng.normal(0, C.TIEBREAK_SIGMA, size=s.X_train[va].shape)
        scores.append(f1_score(s.y_train[va], m.predict(Xn), average="macro"))
    return float(np.mean(scores))


def run(ctx: Context) -> None:
    """Apply the selection rule, save the final model and its metrics."""
    section("8. Final model selection (rule fixed in config.py before test results)")
    print("Rule: eligible if CV macro F1 not significantly different from the best (corrected t-test, "
          f"p >= {C.SELECTION_ALPHA}) and CV fault recall >= {C.MIN_FAULT_RECALL};\n"
          f"      then lowest median single-sample latency (ties within {C.LATENCY_TIE_TOL:.0%}), "
          f"then smallest size, then CV macro F1 under noise sigma={C.TIEBREAK_SIGMA}.")
    df = significance_vs_best(ctx)
    print(f"Candidate pool: {len(df)} configurations; best CV macro F1: {df['best_model'].iloc[0]} "
          f"({df['f1_macro_mean'].max():.4f}).")
    print(f"Not significantly worse: {df['not_worse'].sum()}; with fault recall >= {C.MIN_FAULT_RECALL}: "
          f"{df['eligible'].sum()}.")

    # Cost of every eligible candidate (cached, same protocol for all).
    for name in df.loc[df["eligible"], "model"]:
        df.loc[df["model"] == name, ["latency_median_us", "latency_p99_us"]] = list(ctx.latency(name).values())
        sc = ctx.size_and_complexity(name)
        df.loc[df["model"] == name, ["size_bytes", "total_nodes"]] = [sc["size_bytes"], sc["total_nodes"]]

    elig = df[df["eligible"]].sort_values("latency_median_us").copy()
    lat_min = elig["latency_median_us"].min()
    elig["latency_tie"] = elig["latency_median_us"] <= lat_min * (1 + C.LATENCY_TIE_TOL)
    tied = elig[elig["latency_tie"]].sort_values("size_bytes")
    smallest = tied["size_bytes"].min()
    tied_size = tied[tied["size_bytes"] == smallest]
    if len(tied_size) > 1:
        print(f"{len(tied_size)} models tie on latency and size; breaking the tie by noisy-CV macro F1.")
        tied_size = tied_size.assign(noisy_cv_f1=[_noisy_cv_f1(ctx, n) for n in tied_size["model"]])
        tied_size = tied_size.sort_values("noisy_cv_f1", ascending=False)
    final = tied_size["model"].iloc[0]
    ctx.final_name = final

    cols = ["model", "family", "f1_macro_mean", "f1_macro_std", "fault_recall_mean", "p_vs_best",
            "latency_median_us", "latency_p99_us", "size_bytes", "total_nodes", "latency_tie"]
    save_table(df.drop(columns=["best_model"]).sort_values("f1_macro_mean", ascending=False), "selection_all_candidates")
    save_table(elig[cols], "selection_eligible")
    print("\nEligible candidates sorted by latency (first 15):")
    show(elig[cols].head(15))
    print(f"\nModels within the {C.LATENCY_TIE_TOL:.0%} latency tie band: {list(tied['model'])}")
    print(f"SELECTED FINAL MODEL: {final}")

    # Compact best = smallest eligible configuration from the RF / XGB compact grids.
    grid = elig[elig["family"].isin(["RF grid", "XGB grid"])].sort_values("size_bytes")
    ctx.compact_best_name = grid["model"].iloc[0] if len(grid) else None
    print(f"Compact best (smallest eligible RF/XGB grid configuration): {ctx.compact_best_name}")

    # Only now: test-set metrics of the selected model.
    model = ctx.fitted(final)
    y_pred = model.predict(ctx.split.X_test)
    test = compute_metrics(ctx.split.y_test, y_pred)
    row = df[df["model"] == final].iloc[0]
    params = {k: v for k, v in model.get_params().items() if not hasattr(v, "get_params")}
    out = pd.DataFrame([{
        "model": final,
        "params": json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()},
                             sort_keys=True, default=str),
        "cv_f1_macro_mean": row["f1_macro_mean"], "cv_f1_macro_std": row["f1_macro_std"],
        "cv_fault_recall_mean": row["fault_recall_mean"], "cv_p_vs_best": row["p_vs_best"],
        **{f"test_{k}": v for k, v in test.items()},
        "test_n_errors": int((y_pred != ctx.split.y_test).sum()),
        **ctx.latency(final), **ctx.size_and_complexity(final),
    }])
    save_table(out, "final_model")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        joblib.dump(model, C.FINAL_MODEL_PATH)
    print("\nFinal model, test split:")
    show(out.drop(columns=["params"]).T.reset_index().rename(columns={"index": "metric", 0: "value"}))
    print(f"Saved {C.FINAL_MODEL_PATH.relative_to(C.ROOT)}")
