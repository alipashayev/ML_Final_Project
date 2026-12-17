"""Console + CSV output helpers."""

import pandas as pd

from src import config as C


def section(title: str) -> None:
    """Print a visible section header."""
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    """Write results/tables/<name>.csv with full precision."""
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB_DIR / f"{name}.csv", index=index, float_format="%.6g")


def show(df: pd.DataFrame, digits: int = 4, index: bool = False) -> None:
    """Print a table with a fixed number of decimals."""
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.max_rows", 200):
        print(df.to_string(index=index, float_format=lambda v: f"{v:.{digits}f}"))


def pm(mean: float, std: float, digits: int = 4) -> str:
    """'mean ± std' string."""
    return f"{mean:.{digits}f} ± {std:.{digits}f}"
