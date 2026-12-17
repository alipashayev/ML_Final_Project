"""Experiment 6: robustness, which separates models once accuracy saturates.

* Gaussian sensor noise added to the test features (sigma in config, 10 seeds);
  features are in [0, 1] and the noisy values are NOT clipped.
* Failed sensor: one informative sensor replaced by its training mean.
* Learning curve: stratified subsamples of the training split (5 seeds), test macro F1.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from src import config as C
from src import models as M
from src import plotting as P
from src.context import Context, display_models
from src.metrics import compute_metrics
from src.reporting import save_table, section, show

BASE = ["LogisticRegression", "DecisionTree", "DecisionTree (tuned)", "RandomForest (tuned)", "XGBoost (tuned)"]


def run(ctx: Context) -> None:
    """Run noise, failed-sensor and learning-curve studies."""
    s = ctx.split
    models = display_models(ctx, BASE)

    # ---- Gaussian noise ---------------------------------------------------
    section("6a. Robustness to Gaussian sensor noise on the test split (10 seeds, no clipping)")
    rows = []
    for label, name, _ in models:
        model = ctx.fitted(name)
        for sigma in C.NOISE_SIGMAS:
            seeds = range(C.NOISE_SEEDS) if sigma > 0 else [0]
            res = []
            for seed in seeds:
                rng = np.random.default_rng(C.RANDOM_STATE + seed)
                Xn = s.X_test + rng.normal(0.0, sigma, size=s.X_test.shape)
                res.append(compute_metrics(s.y_test, model.predict(Xn)))
            res = pd.DataFrame(res)
            rows.append({"model": label, "sigma": sigma, "f1_mean": res["f1_macro"].mean(),
                         "f1_std": res["f1_macro"].std(ddof=1) if len(res) > 1 else 0.0,
                         "fault_recall_mean": res["fault_recall"].mean(),
                         "false_alarm_mean": res["false_alarm"].mean()})
    noise = pd.DataFrame(rows)
    save_table(noise, "robustness_noise")
    print("Test macro F1 (mean over 10 noise seeds):")
    show(noise.pivot(index="model", columns="sigma", values="f1_mean").loc[[m[0] for m in models]], index=True)
    print("\nStd over seeds:")
    show(noise.pivot(index="model", columns="sigma", values="f1_std").loc[[m[0] for m in models]], index=True)
    print("\nFault recall (mean over seeds):")
    show(noise.pivot(index="model", columns="sigma", values="fault_recall_mean").loc[[m[0] for m in models]],
         index=True)
    _noise_figure(noise, models)

    # ---- failed sensor ----------------------------------------------------
    section("6b. Failed sensor: one informative sensor replaced by its training mean (test split)")
    train_mean = s.X_train.mean(axis=0)
    rows = []
    for label, name, _ in models:
        model = ctx.fitted(name)
        clean = compute_metrics(s.y_test, model.predict(s.X_test))
        for f in C.INFORMATIVE:
            j = s.features.index(f)
            Xf = s.X_test.copy()
            Xf[:, j] = train_mean[j]
            m = compute_metrics(s.y_test, model.predict(Xf))
            rows.append({"model": label, "failed_sensor": f, "f1_clean": clean["f1_macro"], "f1_failed": m["f1_macro"],
                         "f1_drop": clean["f1_macro"] - m["f1_macro"], "fault_recall_failed": m["fault_recall"],
                         "false_alarm_failed": m["false_alarm"]})
    failed = pd.DataFrame(rows)
    save_table(failed, "robustness_failed_sensor")
    print("Macro F1 drop (clean minus failed):")
    show(failed.pivot(index="model", columns="failed_sensor", values="f1_drop")
         .loc[[m[0] for m in models], C.INFORMATIVE], index=True)
    print("\nFault recall with the failed sensor:")
    show(failed.pivot(index="model", columns="failed_sensor", values="fault_recall_failed")
         .loc[[m[0] for m in models], C.INFORMATIVE], index=True)

    # ---- learning curve ---------------------------------------------------
    section("6c. Learning curve (stratified subsamples of the training split, 5 seeds, test macro F1)")
    rows = []
    for label, name, _ in models:
        template = ctx[name].template
        for frac in C.LC_FRACTIONS:
            for seed in range(C.LC_SEEDS):
                if frac < 1.0:
                    Xs, _, ys, _ = train_test_split(s.X_train, s.y_train, train_size=frac, stratify=s.y_train,
                                                    random_state=C.RANDOM_STATE + seed)
                else:
                    Xs, ys = s.X_train, s.y_train
                model = M.set_n_jobs(clone(template), -1)
                # Vary the model seed too, so the 100 % point also shows seed variance.
                rs_keys = [k for k in model.get_params() if k == "random_state" or k.endswith("__random_state")]
                model.set_params(**{k: C.RANDOM_STATE + seed for k in rs_keys})
                model.fit(Xs, ys)
                m = compute_metrics(s.y_test, model.predict(s.X_test))
                rows.append({"model": label, "fraction": frac, "n_train": len(ys), "seed": seed,
                             "f1": m["f1_macro"], "fault_recall": m["fault_recall"]})
    lc = pd.DataFrame(rows)
    save_table(lc, "learning_curve_raw")
    lc_sum = lc.groupby(["model", "fraction", "n_train"], sort=False).agg(
        f1_mean=("f1", "mean"), f1_std=("f1", "std"), fault_recall_mean=("fault_recall", "mean")).reset_index()
    save_table(lc_sum, "learning_curve")
    show(lc_sum.pivot(index="model", columns="n_train", values="f1_mean").loc[[m[0] for m in models]], index=True)
    print("(columns = number of training samples)")
    _lc_figure(lc_sum, models)


def _noise_figure(noise: pd.DataFrame, models: list[tuple[str, str, str]]) -> None:
    """fig07: test macro F1 vs noise sigma (mean ± std over seeds)."""
    fig, ax = plt.subplots(figsize=(P.ONE_COL, 2.5))
    for label, _, key in models:
        d = noise[noise["model"] == label]
        st = P.style_for(key)
        ax.errorbar(d["sigma"], d["f1_mean"], yerr=d["f1_std"], color=st["color"], marker=st["marker"],
                    ls=st["ls"], ms=3.5, capsize=1.5, lw=1.1, label=label)
    ax.set_xlabel("Gaussian noise σ added to each feature (features in [0, 1])")
    ax.set_ylabel("Test macro F1")
    ax.set_xticks(C.NOISE_SIGMAS)
    ax.legend(loc="lower left", fontsize=6)
    P.save_fig(fig, "fig07_noise_robustness")


def _lc_figure(lc: pd.DataFrame, models: list[tuple[str, str, str]]) -> None:
    """fig08: learning curve, test macro F1 vs number of training samples (log x)."""
    fig, ax = plt.subplots(figsize=(P.ONE_COL, 2.5))
    for label, _, key in models:
        d = lc[lc["model"] == label]
        st = P.style_for(key)
        ax.errorbar(d["n_train"], d["f1_mean"], yerr=d["f1_std"], color=st["color"], marker=st["marker"],
                    ls=st["ls"], ms=3.5, capsize=1.5, lw=1.1, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Training samples (log scale)")
    ax.set_ylabel("Test macro F1")
    ax.legend(loc="lower right", fontsize=6)
    P.save_fig(fig, "fig08_learning_curve")
