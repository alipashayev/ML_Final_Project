"""Exploratory data analysis for the NEV fault-diagnosis dataset.

Reports dataset structure, class balance, time-series / leakage checks and
per-feature informativeness, and saves tables to results/tables/. The EDA
figures (fig01-fig03) are produced by src/exp_eda.py as part of src.run_all.

Usage (from the project root):
    python -m src.eda
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "NEV_fault_dataset.csv"
TAB_DIR = ROOT / "results" / "tables"

LABEL_COL = "Fault Label"
CLASS_NAMES = {0: "Normal", 1: "Motor fault", 2: "Inverter fault", 3: "Battery fault"}
RANDOM_STATE = 42


def section(title: str) -> None:
    """Print a visible section header."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def load_data() -> pd.DataFrame:
    """Load the raw CSV and cast the label to int (it is stored as 0.0/1.0/...)."""
    df = pd.read_csv(DATA_PATH)
    labels = df[LABEL_COL]
    # Make sure the float labels are really whole numbers before casting.
    assert np.allclose(labels, labels.round()), "Label column has non-integer values"
    df[LABEL_COL] = labels.round().astype(int)
    return df


# ---------------------------------------------------------------------------
# 1. Basic structure
# ---------------------------------------------------------------------------
def basic_structure(df: pd.DataFrame) -> None:
    section("1. Basic structure")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumns and dtypes:")
    for col, dtype in df.dtypes.items():
        print(f"  {col!r:30s} {dtype}")
    print("\nMissing values per column:")
    print(df.isna().sum().to_string())
    n_dup = df.duplicated().sum()
    n_dup_feat = df.drop(columns=LABEL_COL).duplicated().sum()
    print(f"\nDuplicate rows (all columns): {n_dup}")
    print(f"Duplicate rows (features only, ignoring label): {n_dup_feat}")
    pd.DataFrame([("rows", df.shape[0]), ("columns", df.shape[1]), ("missing_values", int(df.isna().sum().sum())),
                  ("duplicate_rows", int(n_dup)), ("duplicate_feature_rows", int(n_dup_feat)),
                  ("min_unique_values_per_feature", int(df.drop(columns=LABEL_COL).nunique().min()))],
                 columns=["item", "value"]).to_csv(TAB_DIR / "dataset_summary.csv", index=False)
    print("\nDescriptive statistics:")
    print(df.describe().T.to_string(float_format=lambda v: f"{v:.4f}"))


# ---------------------------------------------------------------------------
# 2. Class balance
# ---------------------------------------------------------------------------
def class_balance(df: pd.DataFrame) -> None:
    section("2. Class counts")
    counts = df[LABEL_COL].value_counts().sort_index()
    for label, n in counts.items():
        print(f"  {label} ({CLASS_NAMES.get(label, '?'):15s}): {n:5d}  ({n / len(df):.2%})")
    counts.rename("count").to_csv(TAB_DIR / "class_counts.csv")



# ---------------------------------------------------------------------------
# 3. Time-series check
# ---------------------------------------------------------------------------
def time_series_check(df: pd.DataFrame, features: list[str]) -> None:
    """Decide whether rows look like an ordered time series.

    There is no explicit time column, so we test the row order itself:
      * lag-1 autocorrelation of each feature (≈0 for i.i.d. rows, large for
        sensor streams sampled consecutively);
      * number of label changes between consecutive rows vs. what a random
        shuffle of the same labels produces (few changes = long runs = ordered);
      * correlation between row index and label (sorted / blocked data).
    """
    section("3. Time-series / ordering check")
    # Match whole words only, so e.g. "Humidity" does not count as an "id" column.
    keywords = {"time", "timestamp", "date", "datetime", "index", "idx", "id", "sample", "step", "t"}
    time_like = [c for c in df.columns if keywords & set(re.findall(r"[a-z]+", c.lower()))]
    print(f"Columns whose name suggests time/index/id: {time_like or 'none'}")

    print("\nLag-1 autocorrelation in file order (|r| ~ 0 means no temporal smoothness):")
    rows = []
    for col in features:
        r = df[col].autocorr(lag=1)
        rows.append((f"lag1_autocorr::{col}", r))
        print(f"  {col:22s} r = {r:+.4f}")

    y = df[LABEL_COL].to_numpy()
    observed_changes = int((y[1:] != y[:-1]).sum())
    rng = np.random.default_rng(RANDOM_STATE)
    shuffled_changes = np.array([(lambda s: (s[1:] != s[:-1]).sum())(rng.permutation(y)) for _ in range(1000)])
    p_low = (shuffled_changes <= observed_changes).mean()
    print(f"\nLabel changes between consecutive rows: observed = {observed_changes}")
    print(f"  under 1000 random shuffles: mean = {shuffled_changes.mean():.1f}, "
          f"std = {shuffled_changes.std():.1f}, P(shuffle <= observed) = {p_low:.3f}")

    rho, p = stats.spearmanr(np.arange(len(y)), y)
    print(f"Spearman(row index, label) = {rho:+.4f} (p = {p:.3g})")
    rows += [("time_like_columns", len(time_like)), ("label_changes_observed", observed_changes),
             ("label_changes_shuffled_mean", shuffled_changes.mean()), ("label_changes_shuffled_std", shuffled_changes.std()),
             ("label_changes_p_shuffle_le_observed", p_low), ("spearman_index_label_rho", rho),
             ("spearman_index_label_p", p)]
    pd.DataFrame(rows, columns=["check", "value"]).to_csv(TAB_DIR / "timeseries_check.csv", index=False,
                                                          float_format="%.6g")

    # Label mix in 10 consecutive blocks of rows: should be stable if rows are shuffled.
    blocks = pd.Series(np.arange(len(y)) * 10 // len(y), name="block")
    mix = pd.crosstab(blocks, y, normalize="index")
    print("\nLabel proportions in 10 consecutive row blocks:")
    print(mix.to_string(float_format=lambda v: f"{v:.3f}"))


# ---------------------------------------------------------------------------
# 4. Leakage check
# ---------------------------------------------------------------------------
def leakage_check(df: pd.DataFrame, features: list[str]) -> None:
    """Look for columns that give away the label.

    * Non-numeric columns (e.g. a text fault-type column).
    * Features that alone predict the label almost perfectly
      (5-fold CV accuracy of a depth-limited tree on that single feature).
    * Row index as a predictor (an ID-like ordering that correlates with class).
    """
    section("4. Leakage check")
    non_numeric = df.select_dtypes(exclude="number").columns.tolist()
    print(f"Non-numeric columns: {non_numeric or 'none'}")

    y = df[LABEL_COL]
    majority = y.value_counts(normalize=True).max()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tree = DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)
    print(f"\nSingle-feature depth-5 tree, 5-fold CV accuracy (majority-class rate = {majority:.4f}):")
    candidates = features + ["<row index>"]
    rows = [("non_numeric_columns", len(non_numeric)), ("majority_rate", majority)]
    for col in candidates:
        x = np.arange(len(df)).reshape(-1, 1) if col == "<row index>" else df[[col]].to_numpy()
        acc = cross_val_score(tree, x, y, cv=cv, scoring="accuracy").mean()
        rows.append((f"single_feature_tree_acc::{col}", acc))
        print(f"  {col:22s} acc = {acc:.4f}")
    pd.DataFrame(rows, columns=["check", "value"]).to_csv(TAB_DIR / "leakage_check.csv", index=False,
                                                          float_format="%.6g")

    # Unique-value counts: an ID / code column would have very few or exactly n values.
    print("\nNumber of unique values per column:")
    print(df.nunique().to_string())


# ---------------------------------------------------------------------------
# 5. Per-class statistics and feature informativeness
# ---------------------------------------------------------------------------
def feature_informativeness(df: pd.DataFrame, features: list[str]) -> None:
    section("5. Per-class statistics")
    grouped = df.groupby(LABEL_COL)[features].agg(["mean", "std"])
    # Reshape to rows = feature, columns = class_stat for readability.
    per_class = grouped.T.unstack(level=1)
    per_class.columns = [f"c{c}_{s}" for c, s in per_class.columns]
    print(per_class.to_string(float_format=lambda v: f"{v:.4f}"))
    per_class.to_csv(TAB_DIR / "per_class_mean_std.csv", float_format="%.6f")

    section("6. ANOVA F-score, Kruskal-Wallis and mutual information with the label")
    X, y = df[features].to_numpy(), df[LABEL_COL].to_numpy()
    f_scores, f_pvals = f_classif(X, y)
    mi = mutual_info_classif(X, y, random_state=RANDOM_STATE)
    # MI of a pure-noise column, as a reference for "how much MI is just estimator bias".
    noise = np.random.default_rng(RANDOM_STATE).uniform(size=(len(y), 1))
    mi_noise = mutual_info_classif(noise, y, random_state=RANDOM_STATE)[0]
    kw_p = [stats.kruskal(*[df.loc[df[LABEL_COL] == c, col] for c in sorted(df[LABEL_COL].unique())]).pvalue
            for col in features]

    info = pd.DataFrame({"anova_F": f_scores, "anova_p": f_pvals, "kruskal_p": kw_p, "mutual_info": mi},
                        index=features).sort_values("mutual_info", ascending=False)
    print(info.to_string(float_format=lambda v: f"{v:.4g}"))
    print(f"\nReference: MI of a random uniform noise column = {mi_noise:.4g}")
    info["mi_noise_reference"] = mi_noise
    ks_res = {col: stats.kstest(df[col], "uniform") for col in features}
    info["ks_uniform_stat"] = [ks_res[c].statistic for c in info.index]
    info["ks_uniform_p"] = [ks_res[c].pvalue for c in info.index]
    info["min"] = [df[c].min() for c in info.index]
    info["max"] = [df[c].max() for c in info.index]
    info.to_csv(TAB_DIR / "feature_informativeness.csv", float_format="%.6g")

    section("7. Marginal distribution shape (KS test vs. Uniform[0,1])")
    for col in features:
        ks = ks_res[col]
        print(f"  {col:22s} min={df[col].min():.4f} max={df[col].max():.4f} "
              f"KS={ks.statistic:.4f} p={ks.pvalue:.3g}")


# ---------------------------------------------------------------------------
# 8. Correlations (figures are produced by src/exp_eda.py as fig01-fig03)
# ---------------------------------------------------------------------------
def correlations(df: pd.DataFrame, features: list[str]) -> None:
    section("8. Largest absolute off-diagonal correlations")
    corr = df[features + [LABEL_COL]].corr()
    # Keep the strict upper triangle so each pair appears once.
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = upper.stack().sort_values(key=np.abs, ascending=False)
    print("(Label is nominal, so its Pearson r is only a rough indicator.)")
    print(pairs.head(8).to_string(float_format=lambda v: f"{v:+.4f}"))


def main() -> None:
    """Run all phase-1 EDA checks (also called from src.run_all)."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    features = [c for c in df.columns if c != LABEL_COL]

    basic_structure(df)
    class_balance(df)
    time_series_check(df, features)
    leakage_check(df, features)
    feature_informativeness(df, features)
    correlations(df, features)


if __name__ == "__main__":
    main()
