"""Shared state passed between experiments.

Every model that takes part in the comparison is registered as a Candidate with
its per-fold scores from the *same* repeated CV, so any two candidates can be
compared with a paired test. Fitting on the full training split and cost
measurements are cached so each model is fitted / timed once per run.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from src import models as M
from src.data import Split
from src.metrics import repeated_cv


@dataclass
class Candidate:
    """One model configuration and everything measured about it."""

    name: str
    family: str  # e.g. "RF grid", "XGB grid", "tuned", "default"
    template: BaseEstimator  # unfitted model
    cv: dict[str, np.ndarray]  # per-fold scores, metric -> array of length folds*repeats
    fitted: BaseEstimator | None = None
    cost: dict[str, float] = field(default_factory=dict)


class Context:
    """Holds the data split and the registry of candidates."""

    def __init__(self, split: Split) -> None:
        self.split = split
        self.candidates: dict[str, Candidate] = {}
        self.final_name: str | None = None
        self.compact_best_name: str | None = None

    # -- registration -------------------------------------------------------
    def register(self, name: str, family: str, template: BaseEstimator) -> Candidate:
        """Run the shared repeated CV for a model and store it."""
        cv = repeated_cv(template, self.split.X_train, self.split.y_train)
        cand = Candidate(name, family, template, cv)
        self.candidates[name] = cand
        return cand

    def __getitem__(self, name: str) -> Candidate:
        return self.candidates[name]

    # -- fitting and costs (cached) ----------------------------------------
    def fitted(self, name: str) -> BaseEstimator:
        """Model fitted on the full training split (all cores for speed, then reset to 1 thread)."""
        cand = self.candidates[name]
        if cand.fitted is None:
            model = M.set_n_jobs(clone(cand.template), -1)
            model.fit(self.split.X_train, self.split.y_train)
            cand.fitted = M.set_n_jobs(model, 1)
        return cand.fitted

    def size_and_complexity(self, name: str) -> dict[str, float]:
        """Joblib size and structural complexity of the fitted model."""
        cand = self.candidates[name]
        if "size_bytes" not in cand.cost:
            model = self.fitted(name)
            cand.cost["size_bytes"] = M.model_size_bytes(model)
            cand.cost.update(M.complexity(model))
        return {k: cand.cost[k] for k in ("size_bytes", "n_trees", "total_nodes", "max_depth", "n_params")}

    def latency(self, name: str) -> dict[str, float]:
        """Single-sample latency (timed on training rows, so the test set stays unseen)."""
        cand = self.candidates[name]
        if "latency_median_us" not in cand.cost:
            cand.cost.update(M.single_sample_latency(self.fitted(name), self.split.X_train))
        return {k: cand.cost[k] for k in ("latency_median_us", "latency_p99_us")}

    # -- tables -------------------------------------------------------------
    def cv_frame(self, names: list[str] | None = None) -> pd.DataFrame:
        """Mean CV metrics for the given (default: all) candidates."""
        names = names or list(self.candidates)
        rows = []
        for n in names:
            c = self.candidates[n]
            rows.append({"model": n, "family": c.family,
                         **{f"{m}_mean": float(np.mean(v)) for m, v in c.cv.items()},
                         **{f"{m}_std": float(np.std(v, ddof=1)) for m, v in c.cv.items()}})
        return pd.DataFrame(rows)


def display_models(ctx: Context, base: list[str]) -> list[tuple[str, str, str]]:
    """(label, candidate name, style key) for the models shown in analysis figures.

    Appends the compact-best and final models; if one of them is already in
    `base` it is not duplicated, its label is just annotated instead.
    """
    entries = [[b, b, b] for b in base]
    for extra, key in ((ctx.compact_best_name, "Compact best"), (ctx.final_name, "Final model")):
        if extra is None:
            continue
        match = [e for e in entries if e[1] == extra]
        tag = "final" if key == "Final model" else "compact best"
        if match:
            match[0][0] += f" [{tag}]"
        else:
            entries.append([f"{key}: {extra}", extra, key])
    return [tuple(e) for e in entries]
