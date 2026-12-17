"""Experiment 5: feature analysis.

* permutation importance on the test split (drop in macro F1) + intrinsic
  importance (impurity for sklearn trees, gain for XGBoost);
* ablation: retrain with only the 5 informative features (drop ambient
  temperature and humidity) and report metric and cost change;
* drop-one-sensor study for the final model.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config as C
from src import models as M
from src import plotting as P
from src.context import Context, display_models
from src.data import Split
from src.metrics import compute_metrics, repeated_cv
from src.reporting import pm, save_table, section, show
from src.stats_tests import corrected_resampled_ttest


def intrinsic_importance(model: BaseEstimator, n_features: int) -> np.ndarray | None:
    """Normalised impurity (sklearn trees) or gain (XGBoost) importance; None for other models."""
    est = M.final_estimator(model)
    if isinstance(est, (DecisionTreeClassifier, RandomForestClassifier)):
        return est.feature_importances_
    if isinstance(est, XGBClassifier):
        gain = est.get_booster().get_score(importance_type="gain")
        vals = np.array([gain.get(f"f{i}", 0.0) for i in range(n_features)])
        return vals / vals.sum()
    return None


def _fit_eval(template: BaseEstimator, split: Split) -> dict[str, float]:
    """Repeated CV + full-train fit + test metrics + cost for one feature subset."""
    cv = repeated_cv(template, split.X_train, split.y_train)
    model = M.set_n_jobs(clone(template), -1).fit(split.X_train, split.y_train)
    M.set_n_jobs(model, 1)
    test = compute_metrics(split.y_test, model.predict(split.X_test))
    return {"cv": cv, "test_f1": test["f1_macro"], "test_fault_recall": test["fault_recall"],
            "size_bytes": M.model_size_bytes(model), "total_nodes": M.complexity(model)["total_nodes"],
            **M.single_sample_latency(model, split.X_train)}


def run(ctx: Context) -> None:
    """Run all feature analyses."""
    s = ctx.split
    n_tr = len(s.y_train)
    n_val = n_tr // C.CV_FOLDS

    # ---- importance -------------------------------------------------------
    section("5a. Feature importance (permutation on the test split, 10 repeats, macro F1; intrinsic)")
    imp_models = display_models(ctx, ["DecisionTree (tuned)", "RandomForest (tuned)", "XGBoost (tuned)"])
    rows = []
    for label, name, _ in imp_models:
        model = ctx.fitted(name)
        pi = permutation_importance(model, s.X_test, s.y_test, scoring="f1_macro", n_repeats=C.PERM_REPEATS,
                                    random_state=C.RANDOM_STATE, n_jobs=-1)
        intr = intrinsic_importance(model, len(s.features))
        for i, f in enumerate(s.features):
            rows.append({"model": label, "feature": f, "perm_mean": pi.importances_mean[i],
                         "perm_std": pi.importances_std[i], "intrinsic": np.nan if intr is None else intr[i]})
    imp = pd.DataFrame(rows)
    save_table(imp, "feature_importance")
    print("Permutation importance (mean drop in test macro F1):")
    show(imp.pivot(index="feature", columns="model", values="perm_mean").loc[s.features], index=True)
    print("\nIntrinsic importance (impurity for DT/RF, gain for XGBoost; normalised to sum 1):")
    show(imp.pivot(index="feature", columns="model", values="intrinsic").loc[s.features], index=True)
    _importance_figure(imp, imp_models, s.features)

    # ---- 5-feature ablation ---------------------------------------------
    section("5b. Ablation: only the 5 informative features (drop Ambient Temp and Humidity)")
    s5 = s.subset(C.INFORMATIVE)
    abl_models = display_models(ctx, ["LogisticRegression", "DecisionTree (tuned)", "RandomForest (tuned)",
                                      "XGBoost (tuned)"])
    rows = []
    for label, name, _ in abl_models:
        full = ctx[name]
        full_model = ctx.fitted(name)
        full_test = compute_metrics(s.y_test, full_model.predict(s.X_test))
        r5 = _fit_eval(full.template, s5)
        tt = corrected_resampled_ttest(r5["cv"]["f1_macro"], full.cv["f1_macro"], n_tr - n_val, n_val)
        sc, lat = ctx.size_and_complexity(name), ctx.latency(name)
        rows.append({
            "model": label,
            "cv_f1_7feat": full.cv["f1_macro"].mean(), "cv_f1_5feat": r5["cv"]["f1_macro"].mean(),
            "cv_f1_delta": r5["cv"]["f1_macro"].mean() - full.cv["f1_macro"].mean(), "cv_delta_p": tt["p_value"],
            "test_f1_7feat": full_test["f1_macro"], "test_f1_5feat": r5["test_f1"],
            "test_fault_recall_7feat": full_test["fault_recall"], "test_fault_recall_5feat": r5["test_fault_recall"],
            "size_kb_7feat": sc["size_bytes"] / 1024, "size_kb_5feat": r5["size_bytes"] / 1024,
            "nodes_7feat": sc["total_nodes"], "nodes_5feat": r5["total_nodes"],
            "latency_us_7feat": lat["latency_median_us"], "latency_us_5feat": r5["latency_median_us"],
        })
    abl = pd.DataFrame(rows)
    save_table(abl, "ablation_5features")
    show(abl)
    print("cv_delta_p: corrected resampled t-test, 5 vs 7 features on the same 15 folds.")

    # ---- drop-one-sensor for the final model ----------------------------
    final = ctx.final_name
    section(f"5c. Drop-one-sensor study for the final model ({final})")
    base = ctx[final]
    base_test = compute_metrics(s.y_test, ctx.fitted(final).predict(s.X_test))
    rows = [{"dropped": "(none)", "cv_f1": pm(base.cv["f1_macro"].mean(), base.cv["f1_macro"].std(ddof=1)),
             "cv_f1_mean": base.cv["f1_macro"].mean(), "cv_f1_delta": 0.0, "cv_delta_p": 1.0,
             "cv_fault_recall": base.cv["fault_recall"].mean(),
             "test_f1": base_test["f1_macro"], "test_fault_recall": base_test["fault_recall"]}]
    for f in s.features:
        sub = s.subset([g for g in s.features if g != f])
        r = _fit_eval(base.template, sub)
        tt = corrected_resampled_ttest(r["cv"]["f1_macro"], base.cv["f1_macro"], n_tr - n_val, n_val)
        rows.append({"dropped": f, "cv_f1": pm(r["cv"]["f1_macro"].mean(), r["cv"]["f1_macro"].std(ddof=1)),
                     "cv_f1_mean": r["cv"]["f1_macro"].mean(),
                     "cv_f1_delta": r["cv"]["f1_macro"].mean() - base.cv["f1_macro"].mean(),
                     "cv_delta_p": tt["p_value"], "cv_fault_recall": r["cv"]["fault_recall"].mean(),
                     "test_f1": r["test_f1"], "test_fault_recall": r["test_fault_recall"]})
    drop = pd.DataFrame(rows)
    save_table(drop, "ablation_drop_one")
    show(drop)


def _importance_figure(imp: pd.DataFrame, models: list[tuple[str, str, str]], features: list[str]) -> None:
    """fig09: grouped horizontal bars, (a) permutation importance, (b) intrinsic importance."""
    fig, axes = plt.subplots(1, 2, figsize=(P.TWO_COL, 2.6), sharey=True)
    y = np.arange(len(features))[::-1]
    h = 0.8 / len(models)
    for k, (label, _, key) in enumerate(models):
        d = imp[imp["model"] == label].set_index("feature").loc[features]
        st = P.style_for(key)
        off = (k - (len(models) - 1) / 2) * h
        axes[0].barh(y - off, d["perm_mean"], height=h * 0.9, xerr=d["perm_std"], color=st["color"],
                     error_kw={"lw": 0.6, "capsize": 1.2}, label=label)
        axes[1].barh(y - off, d["intrinsic"].fillna(0), height=h * 0.9, color=st["color"])
    axes[0].set_yticks(y, [C.SHORT[f] for f in features])
    axes[0].set_xlabel("Permutation importance\n(drop in test macro F1)")
    axes[1].set_xlabel("Intrinsic importance\n(impurity for DT/RF, gain for XGBoost)")
    axes[0].set_title("(a) Permutation", loc="left")
    axes[1].set_title("(b) Model-intrinsic", loc="left")
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=P.MUTED, lw=0.6)
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.08),
               ncol=len(models), handlelength=1)
    P.save_fig(fig, "fig09_feature_importance")
