"""Experiment 2: hyperparameter tuning (training split only, CV on macro F1).

RandomizedSearchCV (40 iterations, stratified 5-fold) for DecisionTree,
RandomForest and XGBoost. The best configuration of each is then re-scored on
the shared 5 x 3 repeated CV so it can be compared (paired) with every other
candidate. Note: that re-score is slightly optimistic because the configuration
was chosen on overlapping folds of the same training data.
"""

import json

import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src import config as C
from src import models as M
from src.context import Context
from src.reporting import pm, save_table, section, show

SEARCH_SPACES: dict[str, tuple[BaseEstimator, dict]] = {
    "DecisionTree": (M.make_dt(), {
        "max_depth": [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, None],
        "min_samples_leaf": [1, 2, 4, 8, 16, 32],
    }),
    "RandomForest": (M.make_rf(), {
        "n_estimators": randint(25, 501),
        "max_depth": [4, 6, 8, 10, 12, 16, 20, None],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", 0.5, 0.75, None],  # 7 features: sqrt -> 2, 0.5 -> 3, 0.75 -> 5, None -> 7
    }),
    "XGBoost": (M.make_xgb(), {
        "n_estimators": randint(25, 601),
        "max_depth": randint(2, 9),
        "learning_rate": loguniform(0.01, 0.3),
        "subsample": uniform(0.6, 0.4),          # U[0.6, 1.0]
        "colsample_bytree": uniform(0.5, 0.5),   # U[0.5, 1.0]
    }),
}


def _clean(params: dict) -> dict:
    """Make numpy scalars JSON-friendly."""
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def run(ctx: Context) -> None:
    """Tune the three models and register '<name> (tuned)' candidates."""
    section("2. Hyperparameter tuning (RandomizedSearchCV, 40 iterations, stratified 5-fold, macro F1)")
    s = ctx.split
    cv = StratifiedKFold(n_splits=C.TUNING_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    rows = []
    for name, (model, space) in SEARCH_SPACES.items():
        search = RandomizedSearchCV(clone(model), space, n_iter=C.TUNING_ITER, scoring="f1_macro", cv=cv,
                                    n_jobs=-1, random_state=C.RANDOM_STATE, refit=False)
        search.fit(s.X_train, s.y_train)
        res = pd.DataFrame(search.cv_results_)
        keep = [c for c in res.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score",
                                                                       "mean_fit_time", "rank_test_score"]
        save_table(res[keep].sort_values("rank_test_score"), f"tuning_search_{name}")

        best = _clean(search.best_params_)
        tuned_name = f"{name} (tuned)"
        tuned = clone(model).set_params(**best)
        cand = ctx.register(tuned_name, "tuned", tuned)
        default = ctx[name]
        rows.append({
            "model": name,
            "best_params": json.dumps(best, sort_keys=True),
            "search_cv_f1": search.best_score_,
            "search_cv_f1_std": res.loc[search.best_index_, "std_test_score"],
            "repcv_f1_mean": cand.cv["f1_macro"].mean(), "repcv_f1_std": cand.cv["f1_macro"].std(ddof=1),
            "default_repcv_f1_mean": default.cv["f1_macro"].mean(),
            "repcv_fault_recall_mean": cand.cv["fault_recall"].mean(),
        })
    df = pd.DataFrame(rows)
    save_table(df, "tuning_best_params")
    for r in rows:
        print(f"\n{r['model']}: best params {r['best_params']}")
        print(f"  search CV macro F1 (5-fold)     : {pm(r['search_cv_f1'], r['search_cv_f1_std'])}")
        print(f"  repeated CV macro F1 (5x3)      : {pm(r['repcv_f1_mean'], r['repcv_f1_std'])}"
              f"   (default: {r['default_repcv_f1_mean']:.4f})")
        print(f"  repeated CV fault recall        : {r['repcv_fault_recall_mean']:.4f}")
