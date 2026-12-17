"""Check that every number in report/report.tex comes from the result files.

    python -m src.check_report_numbers      (also: make -C report check)

1. Regenerates the macros and tables from results/tables/*.csv and compares them
   with report/generated/; any difference means the report is stale.
2. Finds every macro used in report.tex and checks it is defined.
3. Finds every number typed literally in the report text (outside the
   bibliography) and checks that it is a protocol constant from src/config.py
   (or a fixed design constant listed below). Anything else is reported as an
   error, because result numbers must come from the generated macros.
Exit code 1 on any problem.
"""

import re
import sys

from src import config as C
from src.report_assets import OUT, build

TEX = C.ROOT / "report" / "report.tex"

# Literal numbers allowed in the text, with the reason. Everything here is a
# protocol or design constant, not a measured result.
ALLOWED: dict[str, str] = {}


def _allow(values, why: str) -> None:
    for v in values:
        ALLOWED.setdefault(f"{v:g}" if isinstance(v, float) else str(v), why)


_allow([C.CV_FOLDS], "config.CV_FOLDS")
_allow([C.CV_REPEATS], "config.CV_REPEATS")
_allow([C.CV_FOLDS * C.CV_REPEATS], "number of CV folds (CV_FOLDS x CV_REPEATS)")
_allow([C.TUNING_ITER], "config.TUNING_ITER")
_allow([C.LATENCY_CALLS], "config.LATENCY_CALLS")
_allow([C.LATENCY_WARMUP], "config.LATENCY_WARMUP")
_allow([C.TRAIN_TIME_RUNS], "config.TRAIN_TIME_RUNS")
_allow([C.NOISE_SEEDS], "config.NOISE_SEEDS")
_allow([C.RANDOM_STATE], "config.RANDOM_STATE")
_allow([int(C.TEST_SIZE * 100)], "config.TEST_SIZE in percent")
_allow([C.SELECTION_ALPHA, C.MIN_FAULT_RECALL, C.TIEBREAK_SIGMA], "selection rule constants in config")
_allow(C.NOISE_SIGMAS + C.AUG_SIGMAS, "noise levels in config")
_allow(C.RF_GRID_TREES + [d for d in C.RF_GRID_DEPTH if d], "RF grid in config")
_allow(C.XGB_GRID_TREES + C.XGB_GRID_DEPTH, "XGBoost grid in config")
_allow([200], "default RF size (models.make_rf)")
_allow([64, 32], "MLP hidden layers (models.base_models) / 32-bit floats")
_allow([5], "k of k-NN / depth of the leakage-check tree (eda.py)")
_allow([0, 1], "feature range [0, 1]")
_allow([10], "smallest XGBoost grid size")
_allow([2], "number of noisy copies (config.AUG_COPIES)")
_allow([3], "number of tuned models / CV repeats")
_allow([1, 15], "1/15 in the variance correction")
_allow([99], "99th percentile (latency protocol)")
_allow([9], "group number (title block)")
_allow([6210], "course number ECE6210 (title block)")


def _strip(tex: str) -> str:
    """Remove comments, the bibliography, and arguments that are not prose."""
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", tex, flags=re.S)
    tex = re.sub(r"\\(input|includegraphics|label|ref|cite|url|graphicspath|usepackage|documentclass|"
                 r"setlength|begin|end|bibitem)(\[[^\]]*\])?\{[^}]*\}(\{[^}]*\})?", " ", tex)
    tex = re.sub(r"\\[A-Za-z]+", " ", tex)  # remaining macros (incl. number macros)
    tex = re.sub(r"width=[0-9.]+", " ", tex)
    return tex


def main() -> int:
    ok = True
    # 1. generated files up to date
    fresh = build()
    for name, content in fresh.items():
        path = OUT / name
        if not path.exists() or path.read_text() != content:
            print(f"STALE: report/generated/{name} differs from what the CSVs give (run make -C report)")
            ok = False
    print(f"[1] {len(fresh)} generated files compared with a fresh build from the CSVs: "
          f"{'all identical' if ok else 'DIFFERENCES FOUND'}")

    # 2. macros used are defined
    tex = TEX.read_text()
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", fresh["numbers.tex"]))
    body = tex.split(r"\begin{document}", 1)[1]
    used = set(re.findall(r"\\([A-Za-z]+)", body)) & defined
    print(f"[2] {len(used)} number macros used in the text, {len(defined)} defined; "
          f"unused: {sorted(defined - used) or 'none'}")

    # 3. literal numbers in the prose
    text = _strip(body)
    bad = []
    seen: dict[str, str] = {}
    occurrences: list[tuple[str, str]] = []
    for m in re.finditer(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)", text):
        lit = m.group(1)
        key = f"{float(lit):g}" if "." in lit else str(int(lit))
        ctx = " ".join(text[max(0, m.start() - 40): m.end() + 30].split())
        if key in ALLOWED:
            seen.setdefault(lit, ALLOWED[key])
            occurrences.append((lit, ctx))
        else:
            bad.append((lit, ctx))
    print(f"[3] literal numbers in the prose: {len(seen)} distinct protocol constants")
    for lit, why in sorted(seen.items(), key=lambda kv: float(kv[0])):
        print(f"      {lit:>6s}  <- {why}")
    print("    every occurrence, for manual review:")
    for lit, ctx in occurrences:
        print(f"      {lit:>6s}  ...{ctx}...")
    if bad:
        ok = False
        print("    NOT ALLOWED (must come from a macro):")
        for lit, ctx in bad:
            print(f"      {lit:>8s}  ...{ctx}...")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
