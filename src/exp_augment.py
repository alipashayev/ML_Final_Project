"""Experiment 9: noise-augmented training.

Question: does training on noisy copies of the data close the robustness gap of
the small tree, and what does it cost?

For each model and each sigma_train in AUG_SIGMAS, the training data is the
original rows plus AUG_COPIES copies with Gaussian noise N(0, sigma_train),
clipped to [0, 1] (the observed feature range). Labels are repeated.
* Clean CV: the shared 5 x 3 folds; only the training part of each fold is
  augmented, the validation fold stays clean. Paired with the un-augmented
  scores for a corrected t-test.
* Test: fit on the augmented full training split, evaluate on the clean test
  split and with the same test-time noise as experiment 6 (same seeds).
This experiment does not change the pre-registered final model.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import f1_score

from src import config as C
from src import models as M
from src import plotting as P
from src.context import Context
from src.metrics import compute_metrics, cv_splitter
from src.reporting import save_table, section, show
from src.stats_tests import corrected_resampled_ttest

MODELS = ["LogisticRegression", "DecisionTree (tuned)", "XGBoost (tuned)"]  # + compact best (added at run time)


def augment(X: np.ndarray, y: np.ndarray, sigma: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Original rows plus AUG_COPIES noisy copies (clipped to [0, 1])."""
    if sigma == 0:
        return X, y
    rng = np.random.default_rng(seed)
    copies = [np.clip(X + rng.normal(0.0, sigma, size=X.shape), 0.0, 1.0) for _ in range(C.AUG_COPIES)]
    return np.vstack([X, *copies]), np.concatenate([y] * (C.AUG_COPIES + 1))


def _cv_f1(template: BaseEstimator, X: np.ndarray, y: np.ndarray, sigma: float) -> np.ndarray:
    """Clean-validation macro F1 per fold with augmentation of the training folds only."""
    scores = []
    for k, (tr, va) in enumerate(cv_splitter().split(X, y)):
        Xa, ya = augment(X[tr], y[tr], sigma, C.RANDOM_STATE + k)
        m = M.set_n_jobs(clone(template), -1).fit(Xa, ya)
        scores.append(f1_score(y[va], m.predict(X[va]), average="macro"))
    return np.array(scores)


def _noisy_test(model: BaseEstimator, X: np.ndarray, y: np.ndarray, sigma: float) -> dict[str, float]:
    """Mean test metrics under test-time noise (same seeds as experiment 6)."""
    seeds = range(C.NOISE_SEEDS) if sigma > 0 else [0]
    res = []
    for seed in seeds:
        rng = np.random.default_rng(C.RANDOM_STATE + seed)
        res.append(compute_metrics(y, model.predict(X + rng.normal(0.0, sigma, size=X.shape))))
    res = pd.DataFrame(res)
    return {"f1": res["f1_macro"].mean(), "fault_recall": res["fault_recall"].mean()}


def run(ctx: Context) -> pd.DataFrame:
    """Train every model with and without augmentation and compare."""
    section("9. Noise-augmented training (original + 2 noisy copies, clipped to [0, 1])")
    s = ctx.split
    n_tr, n_val = len(s.y_train), len(s.y_train) // C.CV_FOLDS
    names = MODELS + ([ctx.compact_best_name] if ctx.compact_best_name else [])
    rows = []
    for name in names:
        template = ctx[name].template
        base_cv = ctx[name].cv["f1_macro"]
        for sigma_tr in [0.0] + C.AUG_SIGMAS:
            cv = base_cv if sigma_tr == 0 else _cv_f1(template, s.X_train, s.y_train, sigma_tr)
            tt = corrected_resampled_ttest(cv, base_cv, n_tr - n_val, n_val)
            if sigma_tr == 0:
                model = ctx.fitted(name)
            else:
                Xa, ya = augment(s.X_train, s.y_train, sigma_tr, C.RANDOM_STATE)
                model = M.set_n_jobs(M.set_n_jobs(clone(template), -1).fit(Xa, ya), 1)
            row = {"model": name, "sigma_train": sigma_tr, "cv_f1_clean_mean": cv.mean(),
                   "cv_f1_clean_std": cv.std(ddof=1), "cv_delta_vs_noaug": cv.mean() - base_cv.mean(),
                   "cv_delta_p": 1.0 if sigma_tr == 0 else tt["p_value"],
                   "size_bytes": M.model_size_bytes(model), **M.complexity(model)}
            row.update({k: v for k, v in M.single_sample_latency(model, s.X_train).items()
                        if k == "latency_median_us"})
            for sigma_te in C.NOISE_SIGMAS:
                r = _noisy_test(model, s.X_test, s.y_test, sigma_te)
                row[f"test_f1_s{sigma_te}"] = r["f1"]
                row[f"test_fault_recall_s{sigma_te}"] = r["fault_recall"]
            rows.append(row)
    df = pd.DataFrame(rows)
    df["size_kb"] = df["size_bytes"] / 1024
    save_table(df, "augmentation")

    cols = ["model", "sigma_train", "cv_f1_clean_mean", "cv_delta_p", "size_kb", "total_nodes", "max_depth",
            "latency_median_us"] + [f"test_f1_s{x}" for x in C.NOISE_SIGMAS]
    show(df[cols])
    print("cv_delta_p: corrected t-test of clean CV macro F1 vs the same model without augmentation.")
    print("\nTest fault recall under test noise:")
    show(df[["model", "sigma_train"] + [f"test_fault_recall_s{x}" for x in C.NOISE_SIGMAS]])
    _figure(df, ctx)
    return df


def _figure(df: pd.DataFrame, ctx: Context) -> None:
    """fig11: test macro F1 vs test noise, with and without augmentation (two panels)."""
    panels = [("DecisionTree (tuned)", "(a) Tuned DT (final model)"), ("XGBoost (tuned)", "(b) Tuned XGBoost")]
    shades = {0.0: "-", 0.02: "--", 0.05: ":"}
    fig, axes = plt.subplots(1, 2, figsize=(P.ONE_COL, 2.3), sharey=True)
    lr = df[(df["model"] == "LogisticRegression") & (df["sigma_train"] == 0)].iloc[0]
    xs = C.NOISE_SIGMAS
    for ax, (name, title) in zip(axes, panels):
        st = P.style_for(name)
        # LR is a reference only: gray and dashed so it cannot be mistaken for a model curve in print.
        ax.plot(xs, [lr[f"test_f1_s{x}"] for x in xs], color=P.MUTED, ls=(0, (5, 2)),
                marker="o", ms=2.5, mfc="white", lw=1, label="LR, no aug. (ref.)")
        for sig, ls in shades.items():
            r = df[(df["model"] == name) & (df["sigma_train"] == sig)].iloc[0]
            ax.plot(xs, [r[f"test_f1_s{x}"] for x in xs], color=st["color"], ls=ls, marker=st["marker"],
                    ms=2.5, lw=1.1, label="no aug." if sig == 0 else f"aug. σ={sig}")
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xlabel("Test noise σ")
        ax.set_xticks([0, 0.05, 0.1, 0.2])
        ax.tick_params(axis="x", labelsize=6)
    axes[0].set_ylabel("Test macro F1")
    # Colour = model, line style = augmentation level; each panel has its own legend.
    for ax in axes:
        ax.legend(fontsize=5.5, loc="lower left", handlelength=2.2)
    fig.tight_layout(w_pad=0.5)
    P.save_fig(fig, "fig11_augmentation_robustness")
