"""Generate every number and table used in report/report.tex from results/tables/*.csv.

    python -m src.report_assets          (called by report/Makefile)

Writes report/generated/numbers.tex (one \\newcommand per number quoted in the
text) and report/generated/tab_*.tex (the tables). Nothing in the report is
typed by hand: the text uses the macros and the tables are \\input.
"""

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config as C

OUT = C.ROOT / "report" / "generated"
T = C.TAB_DIR


def read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(T / f"{name}.csv", **kw)


def f4(v: float) -> str:
    return f"{v:.4f}"


def f3(v: float) -> str:
    return f"{v:.3f}"


def signed(v: float, d: int) -> str:
    """Signed number with a typographic minus/plus sign: $-$0.1074, $+$0.0200."""
    return ("$-$" if v < 0 else "$+$") + f"{abs(v):.{d}f}"


def nolead(v: float, d: int = 4) -> str:
    """0.9942 -> .9942 (saves table width)."""
    s = f"{v:.{d}f}"
    return s[1:] if s.startswith("0.") else s


def pval(p: float) -> str:
    """p-value as LaTeX: 3 significant digits, scientific below 0.001."""
    if p >= 0.001:
        return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    m, e = f"{p:.1e}".split("e")
    return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"


def esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


SHORT_MODEL = {
    "Dummy (most frequent)": "Dummy", "LogisticRegression": "LR", "DecisionTree": "DT", "RandomForest": "RF",
    "XGBoost": "XGB", "LightGBM": "LightGBM", "HistGradientBoosting": "HistGB", "SVC (RBF)": "SVM (RBF)",
    "MLP (64,32)": "MLP", "KNN (k=5)": "$k$-NN", "DecisionTree (tuned)": "DT, tuned",
    "RandomForest (tuned)": "RF, tuned", "XGBoost (tuned)": "XGB, tuned",
}


def model_label(name: str) -> str:
    """Readable model name for tables; grid configs like XGB[T=10,d=4] become 'XGBoost 10x4'."""
    m = re.match(r"(RF|XGB)\[T=(\d+),d=(\w+)\]", name)
    if m:
        fam = "RF" if m.group(1) == "RF" else "XGB"
        return f"{fam} {m.group(2)}$\\times${m.group(3).replace('inf', '$\\infty$')}"
    return SHORT_MODEL.get(name, esc(name))


# ---------------------------------------------------------------------------
# Number macros
# ---------------------------------------------------------------------------
def numbers() -> dict[str, str]:
    """Every number quoted in the report text, keyed by macro name (letters only)."""
    n: dict[str, str] = {}
    ds = read("dataset_summary").set_index("item")["value"]
    cc = read("class_counts").set_index(C.LABEL_COL)["count"]
    n["nRows"] = f"{int(ds['rows']):,}"
    n["nFeat"] = str(len(C.FEATURES))
    n["nNormal"] = f"{int(cc[0]):,}"
    n["nPerFault"] = f"{int(cc[1]):,}"
    assert cc[1] == cc[2] == cc[3]
    n["nTrain"] = f"{int(round(ds['rows'] * (1 - C.TEST_SIZE))):,}"
    n["nTest"] = f"{int(round(ds['rows'] * C.TEST_SIZE)):,}"
    n["nUnique"] = f"{int(ds['min_unique_values_per_feature']):,}"

    ts = read("timeseries_check").set_index("check")["value"]
    ac = ts[[k for k in ts.index if k.startswith("lag1_autocorr")]]
    n["acMin"], n["acMax"] = signed(ac.min(), 3), signed(ac.max(), 3)
    n["labChObs"] = f"{int(ts['label_changes_observed']):,}"
    n["labChMean"] = f"{ts['label_changes_shuffled_mean']:,.1f}"
    n["labChStd"] = f"{ts['label_changes_shuffled_std']:.1f}"
    n["spearRho"] = signed(ts["spearman_index_label_rho"], 3)
    n["spearP"] = f"{ts['spearman_index_label_p']:.2f}"
    lk = read("leakage_check").set_index("check")["value"]
    n["rowIdxAcc"] = f4(lk["single_feature_tree_acc::<row index>"])
    n["majRate"] = f4(lk["majority_rate"])
    n["voltOnlyAcc"] = f4(lk["single_feature_tree_acc::Voltage (V)"])

    fi = read("feature_informativeness", index_col=0)
    for key, feat in [("Volt", "Voltage (V)"), ("Vib", "Vibration (g)"), ("Cur", "Current (A)"),
                      ("Temp", "Temperature (°C)"), ("Speed", "Motor Speed (RPM)"),
                      ("Amb", "Ambient Temp (°C)"), ("Hum", "Humidity (%)")]:
        n[f"mi{key}"] = f3(fi.loc[feat, "mutual_info"])
    n["miNoise"] = f3(fi["mi_noise_reference"].iloc[0])
    n["anovaPAmb"] = f"{fi.loc['Ambient Temp (°C)', 'anova_p']:.2f}"
    n["anovaPHum"] = f"{fi.loc['Humidity (%)', 'anova_p']:.2f}"
    n["ksPAmb"] = f"{fi.loc['Ambient Temp (°C)', 'ks_uniform_p']:.2f}"
    n["ksPHum"] = f"{fi.loc['Humidity (%)', 'ks_uniform_p']:.2f}"

    rg = read("class_feature_ranges_train").set_index(["class", "feature"])
    n["normVoltMin"] = f3(rg.loc[("Normal", "Voltage"), "min"])
    n["invVoltMin"] = f3(rg.loc[("Inverter", "Voltage"), "min"])
    n["invVoltMax"] = f3(rg.loc[("Inverter", "Voltage"), "max"])
    n["invCurMax"] = f3(rg.loc[("Inverter", "Current"), "max"])
    n["invTempMax"] = f3(rg.loc[("Inverter", "Temperature"), "max"])
    n["batVoltMax"] = f3(rg.loc[("Battery", "Voltage"), "max"])
    n["batTempMin"] = f3(rg.loc[("Battery", "Temperature"), "min"])
    n["motVibMin"] = f3(rg.loc[("Motor", "Vibration"), "min"])
    n["motTempMax"] = f3(rg.loc[("Motor", "Temperature"), "max"])
    n["invVibMax"] = f3(rg.loc[("Inverter", "Vibration"), "max"])
    n["motVoltMin"] = f3(rg.loc[("Motor", "Voltage"), "min"])
    n["normVibMax"] = f3(rg.loc[("Normal", "Vibration"), "max"])
    # One sentence for both lower voltage bounds, so equal values are not repeated ("0.750 and 0.750").
    if n["normVoltMin"] == n["motVoltMin"]:
        n["voltFloorSentence"] = f"Normal and motor-fault voltage never falls below {n['normVoltMin']}."
    else:
        n["voltFloorSentence"] = (f"Normal and motor-fault voltage never falls below {n['normVoltMin']} "
                                  f"and {n['motVoltMin']}, respectively.")
    grid = read("compact_grid")
    n["paretoYMin"] = f"{C.PARETO_Y_MIN:.2f}"
    n["nParetoHidden"] = str(int((grid["cv_f1_mean"] < C.PARETO_Y_MIN).sum()))

    # Final tree structure and thresholds (from the saved model).
    tree = joblib.load(C.FINAL_MODEL_PATH)
    tr = tree.tree_
    n["treeNodes"], n["treeLeaves"], n["treeDepth"] = str(tr.node_count), str(tree.get_n_leaves()), str(tree.get_depth())
    n["thrRoot"] = f3(tr.threshold[0])
    n["thrVib"] = f3(tr.threshold[tr.children_right[0]])

    # Main comparison.
    cv = read("main_cv").set_index("model")
    te = read("main_test").set_index("model")
    sel = read("selection_all_candidates").set_index("model")
    for key, name in [("rf", "RandomForest"), ("lr", "LogisticRegression"), ("dt", "DecisionTree"),
                      ("xgb", "XGBoost"), ("knn", "KNN (k=5)"), ("dummy", "Dummy (most frequent)")]:
        n[f"{key}CvF"] = f4(cv.loc[name, "f1_macro_mean"])
        n[f"{key}TestF"] = f4(te.loc[name, "f1_macro"])
        n[f"{key}Err"] = str(int(te.loc[name, "n_errors"]))
    for key, name in [("dtT", "DecisionTree (tuned)"), ("rfT", "RandomForest (tuned)"), ("xgbT", "XGBoost (tuned)")]:
        n[f"{key}CvF"] = f4(sel.loc[name, "f1_macro_mean"])
        n[f"{key}CvSd"] = f4(sel.loc[name, "f1_macro_std"])
    n["lrFalseAlarm"] = f4(te.loc["LogisticRegression", "false_alarm"])
    n["lrTestFR"] = f4(te.loc["LogisticRegression", "fault_recall"])

    st = read("stats_tests").set_index(["A", "B"])
    for key, pair in [("RfDt", ("RandomForest", "DecisionTree")), ("XgbDt", ("XGBoost", "DecisionTree")),
                      ("RfLr", ("RandomForest", "LogisticRegression")), ("XgbLr", ("XGBoost", "LogisticRegression"))]:
        r = st.loc[pair]
        n[f"pCv{key}"] = pval(r["cv_f1_corrected_p"])
        n[f"pMc{key}"] = pval(r["mcnemar_exact_p"])
        n[f"b{key}"], n[f"c{key}"] = str(int(r["test_A_right_B_wrong"])), str(int(r["test_A_wrong_B_right"]))
        n[f"d{key}"] = f4(r["cv_f1_diff_A_minus_B"])
    n["pLrMax"] = pval(max(st.loc[("RandomForest", "LogisticRegression"), ["cv_f1_corrected_p", "mcnemar_exact_p"]].max(),
                           st.loc[("XGBoost", "LogisticRegression"), ["cv_f1_corrected_p", "mcnemar_exact_p"]].max()))

    # Tuning.
    tp = read("tuning_best_params").set_index("model")
    dtp, rfp, xgp = (json.loads(tp.loc[m, "best_params"]) for m in ("DecisionTree", "RandomForest", "XGBoost"))
    n["dtTDepth"], n["dtTLeaf"] = str(dtp["max_depth"]), str(dtp["min_samples_leaf"])
    n["rfTTrees"], n["rfTDepth"], n["rfTLeaf"] = str(rfp["n_estimators"]), str(rfp["max_depth"]), str(rfp["min_samples_leaf"])
    n["rfTMaxFeat"] = str(rfp["max_features"])
    n["xgbTTrees"], n["xgbTDepth"], n["xgbTLr"] = str(xgp["n_estimators"]), str(xgp["max_depth"]), f3(xgp["learning_rate"])

    # Selection.
    n["poolSize"] = str(len(sel))
    n["nNotWorse"] = str(int(sel["not_worse"].sum()))
    n["nEligible"] = str(int(sel["eligible"].sum()))
    best_text = {"RandomForest (tuned)": "the tuned RF", "XGBoost (tuned)": "the tuned XGBoost",
                 "DecisionTree (tuned)": "the tuned DT", "RandomForest": "the default RF"}
    n["bestName"] = best_text.get(sel["f1_macro_mean"].idxmax(), model_label(sel["f1_macro_mean"].idxmax()))
    n["bestCvF"] = f4(sel["f1_macro_mean"].max())
    n["dtTpBest"] = f"{sel.loc['DecisionTree (tuned)', 'p_vs_best']:.2f}"
    n["dtpBest"] = pval(sel.loc["DecisionTree", "p_vs_best"])
    el = read("selection_eligible").sort_values("latency_median_us")
    n["selFirstLat"] = f"{el['latency_median_us'].iloc[0]:.1f}"
    n["selSecondLat"] = f"{el['latency_median_us'].iloc[1]:.1f}"
    n["selSecondName"] = model_label(el["model"].iloc[1])
    n["tieTol"] = f"{C.LATENCY_TIE_TOL * 100:.0f}"

    fm = read("final_model").iloc[0]
    n["finalTestF"], n["finalTestAcc"] = f4(fm["test_f1_macro"]), f4(fm["test_accuracy"])
    n["finalTestFR"], n["finalTestFA"] = f4(fm["test_fault_recall"]), f4(fm["test_false_alarm"])
    n["finalErr"] = str(int(fm["test_n_errors"]))
    n["finalSizeKB"] = f"{fm['size_bytes'] / 1024:.1f}"
    n["finalLat"] = f"{fm['latency_median_us']:.1f}"

    # Compact grid.
    cg = read("compact_grid").set_index("model")
    grid = cg[cg["family"].isin(["RF grid", "XGB grid"])]
    n["nGrid"] = str(len(grid))
    n["nGridNotWorse"] = str(int(grid["not_worse"].sum()))
    n["rfOneThreeF"] = f3(cg.loc["RF[T=1,d=3]", "cv_f1_mean"])
    front = cg[cg["pareto_size"]].sort_values("size_kb")
    big = front.iloc[-1]
    n["frontBigName"] = model_label(front.index[-1])
    n["frontBigKB"] = f"{big['size_kb']:.0f}"
    n["frontBigF"] = f4(big["cv_f1_mean"])
    n["frontBigLat"] = f"{big['latency_median_us']:.0f}"
    cb = cg.loc["XGB[T=10,d=4]"]
    n["compactName"] = model_label("XGB[T=10,d=4]")
    n["compactKB"], n["compactF"] = f"{cb['size_kb']:.1f}", f4(cb["cv_f1_mean"])
    n["lrKB"] = f"{cg.loc['LogisticRegression', 'size_kb']:.1f}"

    # Cost.
    co = read("cost").set_index("model")
    n["rfKB"] = f"{co.loc['RandomForest', 'size_kb']:,.0f}"
    n["rfLat"] = f"{co.loc['RandomForest', 'latency_median_us']:,.0f}"
    n["rfTLat"] = f"{co.loc['RandomForest (tuned)', 'latency_median_us']:,.0f}"
    n["lrLat"] = f"{co.loc['LogisticRegression', 'latency_median_us']:.0f}"
    n["sizeRatio"] = f"{co.loc['RandomForest', 'size_kb'] / co.loc['DecisionTree (tuned)', 'size_kb']:,.0f}"
    n["latRatio"] = f"{co.loc['RandomForest', 'latency_median_us'] / co.loc['DecisionTree (tuned)', 'latency_median_us']:,.0f}"
    n["lgbmOne"], n["lgbmAll"] = f3(co.loc["LightGBM", "train_s_1thread"]), f3(co.loc["LightGBM", "train_s_allcores"])
    n["dtNodesDefault"] = str(int(co.loc["DecisionTree", "total_nodes"]))

    # Feature analysis.
    ab = read("ablation_5features")
    n["ablMaxDelta"] = f4(ab["cv_f1_delta"].abs().max())
    n["ablMinP"] = f"{ab['cv_delta_p'].min():.2f}"
    d1 = read("ablation_drop_one").set_index("dropped")
    for key, feat in [("Volt", "Voltage (V)"), ("Vib", "Vibration (g)"), ("Temp", "Temperature (°C)"),
                      ("Cur", "Current (A)"), ("Speed", "Motor Speed (RPM)")]:
        n[f"drop{key}"] = signed(d1.loc[feat, "cv_f1_delta"], 4)
    n["dropSpeedP"] = f"{d1.loc['Motor Speed (RPM)', 'cv_delta_p']:.3f}"

    # Robustness.
    nz = read("robustness_noise")
    lab_final = [m for m in nz["model"].unique() if m.startswith("DecisionTree (tuned)")][0]

    def noise(model: str, sigma: float) -> float:
        return nz[(nz["model"] == model) & np.isclose(nz["sigma"], sigma)]["f1_mean"].iloc[0]
    n["nzFinalFive"], n["nzFinalTwo"] = f4(noise(lab_final, 0.05)), f4(noise(lab_final, 0.02))
    n["nzLrFive"], n["nzXgbTFive"] = f4(noise("LogisticRegression", 0.05)), f4(noise("XGBoost (tuned)", 0.05))
    n["nzFinalTwenty"], n["nzLrTwenty"] = f4(noise(lab_final, 0.2)), f4(noise("LogisticRegression", 0.2))
    fs = read("robustness_failed_sensor")
    vib = fs[fs["failed_sensor"] == "Vibration (g)"]["fault_recall_failed"]
    n["failVibFRmin"], n["failVibFRmax"] = f4(vib.min()), f4(vib.max())
    fv = fs[(fs["failed_sensor"] == "Voltage (V)")].set_index("model")
    n["failVoltFinal"] = f4(fv.loc[lab_final, "f1_failed"])
    ag = read("prediction_agreement_test", index_col=0)
    rf_lab = [c for c in ag.columns if c.startswith("RandomForest (tuned)")][0]
    n["agreeDtRf"] = f"{ag.loc[lab_final, rf_lab] * 100:.0f}"
    lc = read("learning_curve")
    lc_small = lc[lc["n_train"] == lc["n_train"].min()].set_index("model")
    n["lcSmallN"] = str(int(lc["n_train"].min()))
    n["lcSmallRf"], n["lcSmallFinal"] = f4(lc_small.loc["RandomForest (tuned)", "f1_mean"]), f4(lc_small.loc[lab_final, "f1_mean"])
    big_n = lc[lc["n_train"] >= 2200]
    spread = big_n[big_n["model"] != "LogisticRegression"].groupby("n_train")["f1_mean"].agg(lambda s: s.max() - s.min())
    n["lcBigSpread"] = f3(spread.max())
    n["lcBigN"] = f"{2200:,}"

    # Augmentation.
    au = read("augmentation")

    def aug(model: str, s_tr: float, col: str) -> float:
        return au[(au["model"] == model) & np.isclose(au["sigma_train"], s_tr)][col].iloc[0]
    dt, xg, cp = "DecisionTree (tuned)", "XGBoost (tuned)", "XGB[T=10,d=4]"
    for key, s_tr in [("Two", 0.02), ("Five", 0.05)]:
        n[f"augDt{key}Nz"] = f4(aug(dt, s_tr, "test_f1_s0.05"))
        n[f"augDt{key}Cv"] = f4(aug(dt, s_tr, "cv_f1_clean_mean"))
        n[f"augDt{key}P"] = pval(aug(dt, s_tr, "cv_delta_p"))
        n[f"augDt{key}Nodes"] = str(int(aug(dt, s_tr, "total_nodes")))
        n[f"augDt{key}KB"] = f"{aug(dt, s_tr, 'size_kb'):.1f}"
        n[f"augDt{key}Clean"] = f4(aug(dt, s_tr, "test_f1_s0.0"))
        n[f"augXgb{key}Nz"] = f4(aug(xg, s_tr, "test_f1_s0.05"))
        n[f"augXgb{key}Cv"] = f4(aug(xg, s_tr, "cv_f1_clean_mean"))
        n[f"augCp{key}Nz"] = f4(aug(cp, s_tr, "test_f1_s0.05"))
        n[f"augCp{key}Clean"] = f4(aug(cp, s_tr, "test_f1_s0.0"))
        n[f"augCp{key}KB"] = f"{aug(cp, s_tr, 'size_kb'):.1f}"
        n[f"augLr{key}Nz"] = f4(aug("LogisticRegression", s_tr, "test_f1_s0.05"))
    n["augDtTwoTwenty"] = f4(aug(dt, 0.02, "test_f1_s0.2"))
    n["augDtFiveTwenty"] = f4(aug(dt, 0.05, "test_f1_s0.2"))
    n["augDtFiveFR"] = f4(aug(dt, 0.05, "test_fault_recall_s0.0"))
    n["augSigmas"] = " and ".join(str(s) for s in C.AUG_SIGMAS)

    # Deployment.
    dp = read("deploy_latency")
    sk, py = dp.iloc[0], dp.iloc[1]
    n["depSkLat"], n["depPyLat"] = f"{sk['median_us']:.1f}", f"{py['median_us']:.3f}"
    n["depPyP"] = f"{py['p99_us']:.3f}"
    n["depPySpeed"] = f"{py['speedup_vs_sklearn']:,.0f}"
    n["depPyRows"] = f"{int(py['identical_test_rows']):,}"
    if len(dp) > 2:
        c_row = dp.iloc[2]
        n["depCNs"] = f"{c_row['ns_per_prediction']:.2f}"
        n["depCNsMin"], n["depCNsMax"] = f"{c_row['ns_min_run']:.2f}", f"{c_row['ns_max_run']:.2f}"
        n["depCRows"] = f"{int(c_row['identical_test_rows']):,}"
        n["gccVersion"] = esc(str(c_row["compiler"]).split(")")[-1].strip())
    py_src = C.TREE_PY_PATH.read_text()
    n["genComparisons"] = str(py_src.count("if ") )
    n["genLeaves"] = str(py_src.count("return "))

    # Errors.
    mis = read("misclassified_final")
    n["errBatInv"] = str(int(((mis["true"] == "Battery") & (mis["pred"] == "Inverter")).sum()))
    n["errDtAlso"] = str(int(mis["DT_also_wrong"].sum()))
    in_both = 0
    for _, r in mis.iterrows():
        inside = all(rg.loc[(cls, C.SHORT[f]), "min"] <= r[f] <= rg.loc[(cls, C.SHORT[f]), "max"]
                     for cls in (r["true"], r["pred"]) for f in C.INFORMATIVE)
        in_both += int(inside)
    n["errInBoth"] = str(in_both)
    n["augDtTwoLoss"] = f4(aug(dt, 0.0, "cv_f1_clean_mean") - aug(dt, 0.02, "cv_f1_clean_mean"))

    # Environment and runtime.
    env = read("environment").set_index("item")["value"]
    n["cpuModel"] = esc(str(env["cpu_model"]))
    n["cpuCores"], n["cpuThreads"], n["ramGiB"] = str(env["physical_cores"]), str(env["logical_cpus"]), str(env["ram_gib"])
    n["pyVersion"], n["sklVersion"] = str(env["python"]), str(env["scikit-learn"])
    n["xgbVersion"] = str(env["xgboost"])
    rt = read("runtime").set_index("stage")["seconds"]
    n["runtimeMin"] = f"{rt['TOTAL'] / 60:.1f}"

    # Derived quantities quoted in the text.
    n["nBase"] = str(len(cv))
    n["frontRatio"] = f"{big['size_kb'] / cg.loc['DecisionTree (tuned)', 'size_kb']:.0f}"
    n["lrParams"] = str(int(co.loc["LogisticRegression", "n_params"]))
    trees = ["RandomForest", "LightGBM", "HistGradientBoosting", "XGBoost", "DecisionTree"]
    n["treeSpread"] = f4(cv.loc[trees, "f1_macro_mean"].max() - cv.loc[trees, "f1_macro_mean"].min())
    fr = pd.concat([cv.loc[trees, "fault_recall_mean"],
                    sel.loc[["DecisionTree (tuned)", "RandomForest (tuned)", "XGBoost (tuned)"], "fault_recall_mean"]])
    n["treeFRmin"], n["treeFRmax"] = f4(fr.min()), f4(fr.max())
    lat_front = cg[cg["pareto_latency"]].sort_values("latency_median_us")
    n["latFrontN"] = str(len(lat_front))
    text_name = {"DecisionTree": "the default DT", "DecisionTree (tuned)": "the tuned DT", "LogisticRegression": "LR"}
    names = [text_name.get(m, model_label(m)) for m in lat_front.index]
    n["latFrontNames"] = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    from src.data import get_split
    split = get_split()
    n["meanVolt"] = f3(split.X_train[:, C.FEATURES.index("Voltage (V)")].mean())
    n["failVoltFA"] = f4(fv.loc[lab_final, "false_alarm_failed"])
    n["failVoltFR"] = f4(fv.loc[lab_final, "fault_recall_failed"])
    n["genMaxPath"] = str(max(len(l) - len(l.lstrip()) for l in py_src.splitlines()
                              if l.strip().startswith("return")) // 4 - 1)
    return n


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def tab_main() -> str:
    cv = read("main_cv").set_index("model")
    te = read("main_test").set_index("model")
    sel = read("selection_all_candidates").set_index("model")
    final_model = read("final_model")["model"].iloc[0]
    order = [m for m in cv.sort_values("f1_macro_mean", ascending=False).index if m != "Dummy (most frequent)"]
    rows = []

    def row(name: str, cvsrc: pd.DataFrame, test: pd.Series | None) -> str:
        r = cvsrc.loc[name]
        lab = model_label(name) + ("$^\\ast$" if name == final_model else "")
        test_f = nolead(test["f1_macro"]) if test is not None else "--"
        err = str(int(test["n_errors"])) if test is not None else "--"
        return (f"{lab} & {nolead(r['f1_macro_mean'])}\\,$\\pm$\\,{nolead(r['f1_macro_std'])} & "
                f"{nolead(r['fault_recall_mean'])} & {nolead(r['false_alarm_mean'])} & {test_f} & {err} \\\\")
    for m in order:
        rows.append(row(m, cv, te.loc[m]))
    rows.append(r"\midrule")
    fm = read("final_model").iloc[0]
    for m in ["DecisionTree (tuned)", "RandomForest (tuned)", "XGBoost (tuned)"]:
        test = pd.Series({"f1_macro": fm["test_f1_macro"], "n_errors": fm["test_n_errors"]}) if m == final_model else None
        rows.append(row(m, sel, test))
    rows.append(r"\midrule")
    rows.append(row("Dummy (most frequent)", cv, te.loc["Dummy (most frequent)"]))
    return (r"\begin{tabular}{@{}lccccr@{}}" "\n" r"\toprule" "\n"
            r"Model & CV macro F1 & CV FR & CV FA & Test F1 & Err. \\" "\n" r"\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")


def tab_stats() -> str:
    st = read("stats_tests")
    rows = []
    for _, r in st.iterrows():
        rows.append(f"{model_label(r['A'])} vs {model_label(r['B'])} & {signed(r['cv_f1_diff_A_minus_B'], 4)} & "
                    f"{pval(r['cv_f1_corrected_p'])} & {int(r['test_A_right_B_wrong'])}/{int(r['test_A_wrong_B_right'])} & "
                    f"{pval(r['mcnemar_exact_p'])} \\\\")
    return (r"\begin{tabular}{@{}lcccc@{}}" "\n" r"\toprule" "\n"
            r"Comparison (A vs B) & $\Delta$F1 (CV) & $p$ (CV) & $b/c$ (test) & $p$ (McN.) \\" "\n" r"\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")


def tab_cost() -> str:
    co = read("cost").set_index("model")
    final_model = read("final_model")["model"].iloc[0]
    order = ["DecisionTree (tuned)", "DecisionTree", "LogisticRegression", "XGB[T=10,d=4]", "XGBoost (tuned)",
             "XGBoost", "RandomForest", "RandomForest (tuned)", "LightGBM", "HistGradientBoosting", "SVC (RBF)",
             "MLP (64,32)", "KNN (k=5)"]
    rows = []
    for m in order:
        r = co.loc[m]
        if not np.isnan(r["total_nodes"]):
            cx = f"{int(r['total_nodes']):,} n"
        else:
            cx = f"{int(r['n_params']):,} p"
        lab = model_label(m) + ("$^\\ast$" if m == final_model else "")
        rows.append(f"{lab} & {r['train_s_1thread']:.3f} & {r['latency_median_us']:,.0f} & {r['latency_p99_us']:,.0f} & "
                    f"{r['size_kb']:,.1f} & {cx} \\\\")
    return (r"\begin{tabular}{@{}lrrrrr@{}}" "\n" r"\toprule" "\n"
            r"Model & Train (s) & Lat. ($\mu$s) & p99 ($\mu$s) & Size (KB) & Compl. \\" "\n" r"\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")


def tab_aug() -> str:
    au = read("augmentation")
    nz = read("robustness_noise")
    sig_cols = [0.0, 0.05, 0.1, 0.2]
    rows = []
    names = ["LogisticRegression", "DecisionTree (tuned)", "XGBoost (tuned)", "XGB[T=10,d=4]"]
    for k, m in enumerate(names):
        if k:
            rows.append(r"\midrule")
        for _, r in au[au["model"] == m].iterrows():
            st = "--" if r["sigma_train"] == 0 else f"{r['sigma_train']:g}"
            nodes = "--" if np.isnan(r["total_nodes"]) else f"{int(r['total_nodes']):,}"
            lab = model_label(m) if r["sigma_train"] == 0 else ""
            cells = " & ".join(nolead(r[f"test_f1_s{s}"]) for s in sig_cols)
            rows.append(f"{lab} & {st} & {nolead(r['cv_f1_clean_mean'])} & {nodes} & {r['size_kb']:,.1f} & {cells} \\\\")
    head = " & ".join(f"{s:g}" for s in sig_cols)
    return (r"\begin{tabular}{@{}lcccrcccc@{}}" "\n" r"\toprule" "\n"
            r" & & Clean & & Size & \multicolumn{4}{c}{Test macro F1 at test noise $\sigma$} \\" "\n"
            r"\cmidrule(l){6-9}" "\n"
            f"Model & $\\sigma_\\text{{train}}$ & CV F1 & Nodes & (KB) & {head} \\\\" "\n" r"\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")


def tab_failed() -> str:
    fs = read("robustness_failed_sensor")
    models = [m for m in fs["model"].unique() if not m.startswith("DecisionTree [") and m != "DecisionTree"]
    keep = [m for m in models if m.startswith(("LogisticRegression", "DecisionTree (tuned)", "XGBoost (tuned)",
                                                "Compact best"))]
    rows = []
    for m in keep:
        d = fs[fs["model"] == m].set_index("failed_sensor")
        name = re.sub(r" \[.*\]", "", m).replace("Compact best: ", "")
        lab = model_label(name) + ("$^\\ast$" if "[final]" in m else "")
        rows.append(lab + " & " + " & ".join(nolead(d.loc[f, "f1_failed"], 3) for f in C.INFORMATIVE) + r" \\")
    head = " & ".join(C.SHORT[f].replace("Motor speed", "Speed").replace("Temperature", "Temp.")
                      .replace("Vibration", "Vibr.") for f in C.INFORMATIVE)
    return (r"\begin{tabular}{@{}lccccc@{}}" "\n" r"\toprule" "\n"
            f"Failed sensor $\\rightarrow$ & {head} \\\\" "\n" r"\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")


def tab_deploy() -> str:
    dp = read("deploy_latency")
    rows = []
    for _, r in dp.iterrows():
        if "ns_per_prediction" in r and not np.isnan(r.get("ns_per_prediction", np.nan)):
            lat = f"{r['ns_per_prediction']:.2f} ns"
            p99 = "--"
        else:
            lat = f"{r['median_us']:.3f} $\\mu$s" if r["median_us"] < 1 else f"{r['median_us']:.1f} $\\mu$s"
            p99 = f"{r['p99_us']:.3f} $\\mu$s" if r["p99_us"] < 1 else f"{r['p99_us']:.1f} $\\mu$s"
        impl = esc(r["implementation"]).replace("scikit-learn predict() (1 row)", "scikit-learn \\texttt{predict}")
        impl = impl.replace("generated Python if-else", "Generated Python if-else").replace(
            "generated C, gcc -O2 (hot loop)", "Generated C, gcc -O2 (hot loop)")
        rows.append(f"{impl} & {lat} & {p99} & {int(r['identical_test_rows']):,}/{int(r['n_test_rows']):,} \\\\")
    return (r"\begin{tabular}{@{}lccc@{}}" "\n" r"\toprule" "\n"
            r"Implementation & Median & p99 & Same pred. \\" "\n" r"\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")


TABLES = {"tab_main": tab_main, "tab_stats": tab_stats, "tab_cost": tab_cost, "tab_aug": tab_aug,
          "tab_failed": tab_failed, "tab_deploy": tab_deploy}


def build() -> dict[str, str]:
    """All generated files as {filename: content}."""
    files = {f"{k}.tex": "% Generated by src/report_assets.py. Do not edit.\n" + fn() for k, fn in TABLES.items()}
    lines = ["% Generated by src/report_assets.py from results/tables/*.csv. Do not edit."]
    for k, v in numbers().items():
        assert re.fullmatch(r"[A-Za-z]+", k), k
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    files["numbers.tex"] = "\n".join(lines) + "\n"
    return files


def readme_table() -> str:
    """Markdown results table for README.md (test metrics + cost)."""
    te = read("main_test").set_index("model")
    nz = read("robustness_noise")
    clean = nz[nz["sigma"] == 0].copy()
    clean["base"] = clean["model"].str.replace(r" \[.*\]", "", regex=True)
    clean = clean.set_index("base")
    co = read("cost").set_index("model")
    final_model = read("final_model")["model"].iloc[0]
    rows = ["| Model | Test macro F1 | Test fault recall | Test false-alarm rate | Latency, sklearn (µs) | Size (KB) |",
            "|---|---|---|---|---|---|"]
    for m in [final_model, "RandomForest", "RandomForest (tuned)", "XGBoost", "XGBoost (tuned)", "LogisticRegression"]:
        if m in te.index:
            f1, fr, fa = te.loc[m, "f1_macro"], te.loc[m, "fault_recall"], te.loc[m, "false_alarm"]
        else:
            f1, fr, fa = clean.loc[m, "f1_mean"], clean.loc[m, "fault_recall_mean"], clean.loc[m, "false_alarm_mean"]
        name = m.replace("DecisionTree", "Decision tree").replace("RandomForest", "Random forest").replace(
            "LogisticRegression", "Logistic regression")
        if m == final_model:
            name = f"**{name.replace(' (tuned)', ', tuned')} (final model)**"
        rows.append(f"| {name} | {f1:.4f} | {fr:.4f} | {fa:.4f} | {co.loc[m, 'latency_median_us']:,.0f} | "
                    f"{co.loc[m, 'size_kb']:,.1f} |")
    dp = read("deploy_latency")
    if len(dp) > 2:
        rows.append("")
        rows.append(f"Final model exported to C (`results/final_model_tree.c`, gcc -O2, hot loop): "
                    f"{dp.iloc[2]['ns_per_prediction']:.2f} ns per prediction; generated pure Python: "
                    f"{dp.iloc[1]['median_us']:.3f} µs per call. Both give the same predictions as scikit-learn on all "
                    f"{int(dp.iloc[1]['n_test_rows']):,} test rows.")
    return "\n".join(rows)


def update_readme() -> None:
    """Replace the generated block between the markers in README.md."""
    path = C.ROOT / "README.md"
    if not path.exists():
        return
    text = path.read_text()
    start, end = "<!-- RESULTS_TABLE_START -->", "<!-- RESULTS_TABLE_END -->"
    if start in text and end in text:
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        path.write_text(f"{head}{start}\n{readme_table()}\n{end}{tail}")


KEY_NUMBERS_PATH = C.ROOT / "slides" / "key_numbers.md"


def _md(v: str) -> str:
    """Turn a LaTeX macro value into plain Markdown text (5.0\times10^{-8} -> 5.0×10⁻⁸ style, $-$ -> −)."""
    m = re.fullmatch(r"\\ensuremath\{(.+)\\times10\^\{(-?\d+)\}\}", v)
    if m:
        return f"{m.group(1)}×10^{m.group(2)}"
    return v.replace("$-$", "−").replace("$+$", "+").replace("$\\times$", "×")


def _tree_thresholds() -> list[float]:
    """Thresholds of the exported final tree, in code order. Fails loudly if the tree shape changed."""
    code = C.TREE_PY_PATH.read_text()
    hits = re.findall(r"x\[(\d)\] <= ([0-9.]+)", code)
    if [int(i) for i, _ in hits] != [0, 3, 0, 1, 2, 0, 4]:
        raise RuntimeError("final tree changed shape: update the plain-English rules in key_numbers()")
    return [float(t) for _, t in hits]


def key_numbers() -> str:
    """slides/key_numbers.md: presentation cheat sheet, built from the same macros as the report."""
    n = {k: _md(v) for k, v in numbers().items()}
    aug = read("augmentation").set_index(["model", "sigma_train"])
    fs = read("robustness_failed_sensor").set_index(["model", "failed_sensor"])
    nz = lambda m, s: f"{aug.loc[(m, s), 'test_f1_s0.05']:.4f}"
    fv = lambda m: f"{fs.loc[(m, 'Voltage (V)'), 'f1_failed']:.4f}"
    t = [f"{x:.3f}" for x in _tree_thresholds()]
    compact = [m for m in aug.index.get_level_values(0).unique() if m.startswith("XGB[")][0]
    return f"""# Key numbers for the presentation

Generated by `python -m src.report_assets` from `results/tables/*.csv`, with the same values as
`report/report.pdf`. Do not edit by hand; rerun the script instead.

## Dataset
- {n['nRows']} samples, {n['nFeat']} numeric features (min-max scaled to [0, 1]), 4 classes:
  Normal {n['nNormal']}, Motor / Inverter / Battery fault {n['nPerFault']} each.
- Stratified split: {n['nTrain']} training rows, {n['nTest']} test rows (20%, seed 42).
- No missing values, no duplicates, no time order (lag-1 autocorrelation {n['acMin']} to {n['acMax']}).
- Synthetic, rule-generated: each fault class is a box in feature space.
- Mutual information with the label: voltage {n['miVolt']}, vibration {n['miVib']}, current {n['miCur']},
  temperature {n['miTemp']}, motor speed {n['miSpeed']}; ambient temperature {n['miAmb']} and humidity
  {n['miHum']} are pure noise (noise reference {n['miNoise']}).

## Main comparison (macro F1)
| Model | CV (5×3 folds) | Test |
|---|---|---|
| Logistic regression | {n['lrCvF']} | {n['lrTestF']} |
| Decision tree, default | {n['dtCvF']} | {n['dtTestF']} |
| **Decision tree, tuned (final)** | **{n['dtTCvF']}** | **{n['finalTestF']}** |
| Random forest, default | {n['rfCvF']} | {n['rfTestF']} |
| XGBoost, default | {n['xgbCvF']} | {n['xgbTestF']} |

Best CV model: {n['bestName']} ({n['bestCvF']}). Tuned DT vs best: p = {n['dtTpBest']} (not significant).

## Paired tests (CV: corrected resampled t-test; test set: exact McNemar)
| Comparison | p (CV) | p (McNemar) |
|---|---|---|
| RF vs LR | {n['pCvRfLr']} | {n['pMcRfLr']} |
| XGBoost vs LR | {n['pCvXgbLr']} | {n['pMcXgbLr']} |
| RF vs default DT | {n['pCvRfDt']} | {n['pMcRfDt']} |
| XGBoost vs default DT | {n['pCvXgbDt']} | {n['pMcXgbDt']} |

Midterm criterion: only partly met. RF beats LR on both tests, beats the default DT only on CV,
and ties the tuned DT.

## Final model: tuned decision tree (pre-registered rule)
- Test: accuracy {n['finalTestAcc']}, macro F1 {n['finalTestF']}, fault recall {n['finalTestFR']},
  false-alarm rate {n['finalTestFA']}.
- {n['finalErr']} errors, all battery faults predicted as inverter faults (overlap region).
- {n['treeNodes']} nodes, {n['treeLeaves']} leaves, depth {n['treeDepth']}.

## Cost: tuned DT vs default RF (scikit-learn, 1 thread, 1 row per call)
| | Size | Latency (median) |
|---|---|---|
| Tuned DT | {n['finalSizeKB']} KB | {n['finalLat']} µs |
| Default RF (200 trees) | {n['rfKB']} KB | {n['rfLat']} µs |
| Ratio | {n['sizeRatio']}× smaller | {n['latRatio']}× faster |

## Export of the final tree
- scikit-learn `predict`: {n['depSkLat']} µs per row.
- Generated pure Python if-else: {n['depPyLat']} µs median ({n['depPySpeed']}× faster than `predict`).
- Generated C (`results/final_model_tree.c`, gcc {n['gccVersion']} -O2, hot loop): {n['depCNs']} ns per
  prediction (runs ranged {n['depCNsMin']}–{n['depCNsMax']} ns).
- Both exports give the same prediction as scikit-learn on all {n['depPyRows']} test rows.
- {n['genComparisons']} comparisons, {n['genLeaves']} return statements, at most {n['genMaxPath']} comparisons per prediction.

## The tree's rules in plain English
1. If voltage > {t[0]}: vibration ≤ {t[6]} → **Normal**, otherwise → **Motor fault**.
2. If voltage ≤ {t[0]}, it is a **Battery fault** if any of these holds:
   temperature > {t[1]}, voltage ≤ {t[2]}, current > {t[3]}, motor speed > {t[4]}, or voltage > {t[5]}.
3. Otherwise → **Inverter fault** (voltage between {t[2]} and {t[5]}, and low current, temperature and motor speed).

## Noise robustness: test macro F1 at test noise σ = 0.05 (10 seeds)
| Model | No augmentation | Aug. σ_train = 0.02 | Aug. σ_train = 0.05 |
|---|---|---|---|
| Tuned DT (final) | {nz('DecisionTree (tuned)', 0.0)} | {nz('DecisionTree (tuned)', 0.02)} | {nz('DecisionTree (tuned)', 0.05)} |
| Tuned XGBoost | {nz('XGBoost (tuned)', 0.0)} | {nz('XGBoost (tuned)', 0.02)} | {nz('XGBoost (tuned)', 0.05)} |
| Compact XGBoost (10 rounds, depth 4) | {nz(compact, 0.0)} | {nz(compact, 0.02)} | {nz(compact, 0.05)} |
| Logistic regression | {nz('LogisticRegression', 0.0)} | {nz('LogisticRegression', 0.02)} | {nz('LogisticRegression', 0.05)} |

- Cost of σ_train = 0.02 for the tree: {n['augDtTwoNodes']} instead of {n['treeNodes']} nodes,
  {n['augDtTwoKB']} KB, clean CV macro F1 {n['augDtTwoCv']} instead of {n['dtTCvF']} (p = {n['augDtTwoP']}).
- Recommendation: deploy the tree trained with σ_train = 0.02; if real sensor noise is larger,
  use the augmented compact XGBoost.

## Failed sensor (sensor replaced by its training mean)
- Voltage fails: the tuned DT collapses to macro F1 {n['failVoltFinal']} with false-alarm rate {n['failVoltFA']}
  (the mean voltage {n['meanVolt']} lies below the normal range). LR keeps {fv('LogisticRegression')},
  tuned XGBoost {fv('XGBoost (tuned)')}.
- Vibration fails: every model misses the motor faults (fault recall {n['failVibFRmin']}–{n['failVibFRmax']}).
- A deployed system needs a separate sensor-plausibility check.

## Figures for slides (`results/figures/`, PNG and PDF)
- `fig02_feature_boxplots` – class boxes, evidence of synthetic data, two noise features.
- `fig04_model_comparison` – CV macro F1 of all models.
- `fig05_pareto_size`, `fig06_pareto_latency` – accuracy vs size and latency.
- `fig10_confusion_final` – the 14 battery→inverter errors.
- `fig11_augmentation_robustness` – noise curves with and without augmentation.
- `fig07_noise_robustness`, `fig08_learning_curve`, `fig09_feature_importance` – backup slides.
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in build().items():
        (OUT / name).write_text(content)
    update_readme()
    KEY_NUMBERS_PATH.parent.mkdir(exist_ok=True)
    KEY_NUMBERS_PATH.write_text(key_numbers())
    print(f"Wrote {len(TABLES)} tables and numbers.tex to {OUT.relative_to(C.ROOT)}/, "
          "updated README.md and slides/key_numbers.md")


if __name__ == "__main__":
    main()
