"""Paired statistical tests for classifier comparison."""

import numpy as np
from scipy import stats


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    """Exact (binomial) McNemar test on one test set.

    b = samples A gets right and B gets wrong, c = the reverse. Under H0 (equal
    error rates) b ~ Binomial(b + c, 0.5). The exact version is used because the
    number of discordant samples is small on this near-saturated dataset.
    """
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = 1.0 if b + c == 0 else stats.binomtest(b, b + c, 0.5).pvalue
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(p)}


def corrected_resampled_ttest(
    scores_a: np.ndarray, scores_b: np.ndarray, n_train: int, n_test: int
) -> dict[str, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test on paired CV scores.

    The ordinary paired t-test is too liberal for CV because training sets
    overlap; the correction inflates the variance by (1/J + n_test/n_train).
    Returns the mean difference (A - B), t statistic and two-sided p-value.
    """
    d = np.asarray(scores_a) - np.asarray(scores_b)
    j = len(d)
    mean, var = d.mean(), d.var(ddof=1)
    if var == 0:
        # Identical scores on every fold: no evidence of a difference.
        return {"mean_diff": float(mean), "t": 0.0, "p_value": 1.0 if mean == 0 else 0.0}
    t = mean / np.sqrt((1 / j + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=j - 1)
    return {"mean_diff": float(mean), "t": float(t), "p_value": float(p)}
