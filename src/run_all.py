"""Single entry point that reproduces every result table and figure from scratch.

    python -m src.run_all

Order matters: the selection rule (experiment 8) only uses training-split
information and runs before every experiment that looks at test-set
robustness, importance or errors, which need to know the final model.
Console output is mirrored to results/run_all_output.txt.
"""

import sys
import time
import warnings
from typing import TextIO

import pandas as pd

from src import config as C
from src import environment, exp_augment, exp_compact, exp_cost, exp_deploy, exp_eda, exp_errors, exp_features
from src import eda, exp_main, exp_robustness, exp_selection, exp_tuning
from src.context import Context
from src.data import get_split
from src.plotting import setup_style
from src.reporting import save_table, section


class Tee:
    """Write to several streams at once (console + log file)."""

    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, text: str) -> None:
        for s in self.streams:
            s.write(text)
            s.flush()

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def main() -> None:
    """Run all experiments in dependency order, timing each stage."""
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)  # e.g. feature-name / convergence chatter
    setup_style()
    t_start = time.perf_counter()
    timings: list[tuple[str, float]] = []

    def stage(name: str, fn, *args) -> object:
        t0 = time.perf_counter()
        out = fn(*args)
        timings.append((name, time.perf_counter() - t0))
        print(f"[{name} took {timings[-1][1]:.1f} s]")
        return out

    stage("environment", environment.run)
    stage("EDA checks", eda.main)
    stage("EDA figures", exp_eda.run)
    split = get_split()
    print(f"\nSplit: train {split.X_train.shape}, test {split.X_test.shape}, random_state={C.RANDOM_STATE}")
    ctx = Context(split)
    stage("1 main comparison", exp_main.run, ctx)
    stage("2 tuning", exp_tuning.run, ctx)
    stage("3 compact study", exp_compact.run, ctx)
    stage("8 selection", exp_selection.run, ctx)
    stage("4 cost", exp_cost.run, ctx)
    stage("5 features", exp_features.run, ctx)
    stage("6 robustness", exp_robustness.run, ctx)
    stage("7 errors", exp_errors.run, ctx)
    stage("9 augmentation", exp_augment.run, ctx)
    stage("10 deployment", exp_deploy.run, ctx)

    section("Runtime per stage")
    for name, t in timings:
        print(f"  {name:20s} {t:8.1f} s")
    total = time.perf_counter() - t_start
    print(f"  {'TOTAL':20s} {total:8.1f} s")
    save_table(pd.DataFrame(timings + [("TOTAL", total)], columns=["stage", "seconds"]), "runtime")


if __name__ == "__main__":
    with open(C.CONSOLE_LOG_PATH, "w", encoding="utf-8") as log:
        sys.stdout = Tee(sys.__stdout__, log)
        try:
            main()
        finally:
            sys.stdout = sys.__stdout__
