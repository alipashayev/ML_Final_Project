"""Experiment 7: error analysis on the test split.

Confusion matrices (counts and row-normalised) for the final model, the
default DecisionTree and LogisticRegression; list of the final model's
misclassified samples with the feature region they fall in.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text

from src import config as C
from src import models as M
from src import plotting as P
from src.context import Context, display_models
from src.reporting import save_table, section, show


def _cm_frames(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Confusion matrix as counts and as row-normalised fractions (rows = true class)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(C.CLASS_NAMES)))
    idx = pd.Index([f"true {c}" for c in C.CLASS_NAMES])
    cols = [f"pred {c}" for c in C.CLASS_NAMES]
    counts = pd.DataFrame(cm, index=idx, columns=cols)
    norm = pd.DataFrame(cm / cm.sum(axis=1, keepdims=True), index=idx, columns=cols)
    return counts, norm


def run(ctx: Context) -> None:
    """Confusion matrices, misclassified list and the region description."""
    s = ctx.split
    final = ctx.final_name
    section("7. Error analysis on the test split")
    models = {"final": final, "DecisionTree": "DecisionTree", "LogisticRegression": "LogisticRegression"}
    preds = {}
    for tag, name in models.items():
        preds[tag] = ctx.fitted(name).predict(s.X_test)
        counts, norm = _cm_frames(s.y_test, preds[tag])
        slug = tag.replace(" ", "_")
        save_table(counts, f"confusion_{slug}_counts", index=True)
        save_table(norm, f"confusion_{slug}_normalized", index=True)
        print(f"\nConfusion matrix, {name}{' (final model)' if tag == 'final' else ''} - counts:")
        show(counts, index=True)

    # Which (true, predicted) pairs are confused, per model.
    rows = []
    for tag, y_pred in preds.items():
        wrong = y_pred != s.y_test
        pairs = pd.Series(list(zip(s.y_test[wrong], y_pred[wrong]))).value_counts()
        for (t, p), n in pairs.items():
            rows.append({"model": models[tag], "true": C.CLASS_NAMES[t], "pred": C.CLASS_NAMES[p], "count": int(n)})
    pairs_df = pd.DataFrame(rows)
    save_table(pairs_df, "confused_pairs")
    print("\nConfused class pairs (true -> predicted):")
    show(pairs_df)

    # Misclassified samples of the final model, with per-class training ranges for context.
    wrong = np.where(preds["final"] != s.y_test)[0]
    mis = pd.DataFrame(s.X_test[wrong], columns=s.features)
    mis.insert(0, "test_row", wrong)
    mis["true"] = [C.CLASS_NAMES[i] for i in s.y_test[wrong]]
    mis["pred"] = [C.CLASS_NAMES[i] for i in preds["final"][wrong]]
    mis["DT_also_wrong"] = preds["DecisionTree"][wrong] != s.y_test[wrong]
    mis["LR_also_wrong"] = preds["LogisticRegression"][wrong] != s.y_test[wrong]
    save_table(mis, "misclassified_final")
    print(f"\nMisclassified test samples of the final model ({len(mis)} of {len(s.y_test)}):")
    show(mis.rename(columns=C.SHORT), digits=3)

    # Per-class training range of each informative feature (5th-95th percentile),
    # to say where the misclassified samples sit.
    rng_rows = []
    for c, cname in enumerate(C.CLASS_NAMES):
        Xc = s.X_train[s.y_train == c]
        for f in C.INFORMATIVE:
            j = s.features.index(f)
            rng_rows.append({"class": cname, "feature": C.SHORT[f], "p05": np.percentile(Xc[:, j], 5),
                             "median": np.median(Xc[:, j]), "p95": np.percentile(Xc[:, j], 95),
                             "min": Xc[:, j].min(), "max": Xc[:, j].max()})
    ranges = pd.DataFrame(rng_rows)
    save_table(ranges, "class_feature_ranges_train")
    print("\nPer-class training ranges of the informative features (min / 5th pct / median / 95th pct / max):")
    show(ranges, digits=3)
    _describe_regions(mis, ranges)
    _agreement(ctx)
    _tree_rules(ctx)
    _figure(s.y_test, preds["final"], final)


def _agreement(ctx: Context) -> None:
    """Pairwise share of identical test predictions between the analysed models."""
    s = ctx.split
    models = display_models(ctx, ["LogisticRegression", "DecisionTree", "DecisionTree (tuned)",
                                  "RandomForest (tuned)", "XGBoost (tuned)"])
    preds = {label: ctx.fitted(name).predict(s.X_test) for label, name, _ in models}
    labels = list(preds)
    agree = pd.DataFrame([[float((preds[a] == preds[b]).mean()) for b in labels] for a in labels],
                         index=labels, columns=labels)
    save_table(agree, "prediction_agreement_test", index=True)
    print("\nShare of identical predictions on the clean test split:")
    show(agree, index=True)


def _tree_rules(ctx: Context) -> None:
    """If the final model is a single decision tree, print and save its rules."""
    est = M.final_estimator(ctx.fitted(ctx.final_name))
    if not isinstance(est, DecisionTreeClassifier):
        return
    names = [C.SHORT[f] for f in ctx.split.features]
    rules = export_text(est, feature_names=names, decimals=3, class_names=C.CLASS_NAMES)
    (C.TAB_DIR / "final_model_rules.txt").write_text(rules)
    print(f"\nDecision rules of the final model ({est.tree_.node_count} nodes, depth {est.get_depth()}, "
          f"{est.get_n_leaves()} leaves):")
    print(rules)


def _describe_regions(mis: pd.DataFrame, ranges: pd.DataFrame) -> None:
    """Say, per misclassified sample, on how many informative features it lies inside
    the training [min, max] range of its true class and of the predicted class.

    A sample inside both ranges on every feature sits in the overlap region of the
    two classes, where no axis-aligned rule can separate them.
    """
    print("\nRegion of each misclassified sample (count of the 5 informative features whose value lies "
          "inside the class's training min-max range):")
    r = ranges.set_index(["class", "feature"])
    shorts = [C.SHORT[f] for f in C.INFORMATIVE]
    for _, row in mis.iterrows():
        in_true = [r.loc[(row["true"], sh), "min"] <= row[f] <= r.loc[(row["true"], sh), "max"]
                   for f, sh in zip(C.INFORMATIVE, shorts)]
        in_pred = [r.loc[(row["pred"], sh), "min"] <= row[f] <= r.loc[(row["pred"], sh), "max"]
                   for f, sh in zip(C.INFORMATIVE, shorts)]
        outside_pred = [sh for sh, ok in zip(shorts, in_pred) if not ok]
        vals = ", ".join(f"{sh}={row[f]:.3f}" for f, sh in zip(C.INFORMATIVE, shorts))
        print(f"  row {int(row['test_row']):4d} {row['true']:>8s} -> {row['pred']:<8s} "
              f"in true range {sum(in_true)}/5, in predicted range {sum(in_pred)}/5"
              f"{' (outside pred on: ' + ', '.join(outside_pred) + ')' if outside_pred else ''} | {vals}")


READABLE = {"DecisionTree (tuned)": "tuned decision tree", "DecisionTree": "decision tree",
            "RandomForest (tuned)": "tuned random forest", "XGBoost (tuned)": "tuned XGBoost"}


def _figure(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> None:
    """fig10: confusion matrix of the final model (counts, row % in brackets)."""
    counts, norm = _cm_frames(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(P.ONE_COL, 2.6))
    ax.imshow(norm.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    for i in range(len(C.CLASS_NAMES)):
        for j in range(len(C.CLASS_NAMES)):
            v, f = counts.iat[i, j], norm.iat[i, j]
            ax.text(j, i, f"{v}\n({f:.1%})", ha="center", va="center", fontsize=6.5,
                    color="white" if f > 0.5 else P.TEXT)
    ax.set_xticks(range(4), C.CLASS_NAMES)
    ax.set_yticks(range(4), C.CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Final model: {READABLE.get(name, name)} (test split)", loc="left")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    P.save_fig(fig, "fig10_confusion_final")
