"""Record the hardware / software environment used for all timing results."""

import os
import platform
from importlib.metadata import version

import pandas as pd

from src.reporting import save_table, section, show

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lightgbm", "matplotlib", "joblib", "threadpoolctl"]


def _cpu_model() -> str:
    """CPU model name from /proc/cpuinfo (Linux), else platform.processor()."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _physical_cores() -> int | None:
    """Number of distinct (physical id, core id) pairs in /proc/cpuinfo."""
    try:
        cores, phys, core = set(), None, None
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":")[1].strip()
                    cores.add((phys, core))
        return len(cores) or None
    except OSError:
        return None


def _ram_gb() -> float | None:
    """Total RAM in GiB from /proc/meminfo."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024**2, 1)
    except OSError:
        pass
    return None


def run() -> None:
    """Write results/tables/environment.csv."""
    section("Environment")
    rows = [
        ("cpu_model", _cpu_model()),
        ("logical_cpus", os.cpu_count()),
        ("physical_cores", _physical_cores()),
        ("ram_gib", _ram_gb()),
        ("os", platform.platform()),
        ("python", platform.python_version()),
    ] + [(p, version(p)) for p in PACKAGES]
    df = pd.DataFrame(rows, columns=["item", "value"])
    save_table(df, "environment")
    show(df)
