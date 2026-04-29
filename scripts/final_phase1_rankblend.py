#!/usr/bin/env python3
"""
Phase 1 Competitive Non-Leakage Pipeline
Retroviral Wall Challenge / RT Prime Editing

Leakage-safe activity + efficiency rank-blend pipeline.

Run:
    python scripts/final_phase1_rankblend.py --data-dir data --out-dir outputs/final
"""

import argparse
import json
import random
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*n_jobs.*")
warnings.filterwarnings("ignore", message=".*lbfgs.*")
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge, ElasticNet
from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score, matthews_corrcoef
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)


def parse_bool(value: str) -> bool:
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def build_args():
    parser = argparse.ArgumentParser(description="Run leakage-safe RT rank-blend pipeline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/final"))
    parser.add_argument("--phase1-mode", choices=["cv_selected", "public_aggressive"], default="cv_selected")
    parser.add_argument("--use-esm-pca", type=parse_bool, default=True)
    parser.add_argument("--esm-n-components", type=int, default=5)
    parser.add_argument("--final-test-strategy", choices=["full_train", "lofo_bagging", "blend"], default="blend")
    parser.add_argument("--w-cls", type=float, default=0.55)
    parser.add_argument("--w-reg", type=float, default=0.45)
    parser.add_argument("--top-n-models", type=int, default=5)
    parser.add_argument("--max-features", type=int, default=80)
    parser.add_argument("--no-diagnostics", action="store_true")
    return parser.parse_args()


def find_file(data_dir: Path, filename: str) -> Path:
    direct = data_dir / filename
    if direct.exists():
        return direct
    matches = list(data_dir.rglob(filename))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find {filename} under {data_dir}")


def safe_ap(y, s):
    y = np.asarray(y)
    s = np.asarray(s)
    if len(np.unique(y)) < 2:
        return np.nan
    return average_precision_score(y, s)


def safe_auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, s)


def safe_spearman(y, s):
    y = np.asarray(y)
    s = np.asarray(s)
    if len(y) < 3 or len(np.unique(y)) < 2 or len(np.unique(s)) < 2:
        return np.nan
    return spearmanr(y, s).correlation


def rank01(s):
    s = np.asarray(s, dtype=float)
    r = pd.Series(s).rank(method="average").values
    return (r - r.min()) / max(r.max() - r.min(), 1e-12)


def metric_report(y_active, y_eff, score, name):
    y_active = np.asarray(y_active)
    y_eff = np.asarray(y_eff)
    score = np.asarray(score)
    return {
        "model": name,
        "AP_all": safe_ap(y_active, score),
        "ROC_AUC_all": safe_auc(y_active, score),
        "Spearman_eff_all": safe_spearman(y_eff, score),
        "Spearman_eff_active_only": safe_spearman(y_eff[y_active == 1], score[y_active == 1]),
        "BalancedAcc_at_median": balanced_accuracy_score(y_active, score >= np.median(score)),
        "MCC_at_median": matthews_corrcoef(y_active, score >= np.median(score)),
        "mean_active_score": float(np.mean(score[y_active == 1])),
        "mean_inactive_score": float(np.mean(score[y_active == 0])),
    }


def add_engineered(df):
    out = df.copy()
    eps = 1e-6
    if "protein_length_aa" in out.columns and "foldseek_best_TM" in out.columns:
        out["eng_length_to_best_TM"] = out["protein_length_aa"] / (out["foldseek_best_TM"] + eps)
        out["eng_best_TM_per_length"] = out["foldseek_best_TM"] / (out["protein_length_aa"] + eps)
    if "foldseek_best_TM" in out.columns and "foldseek_TM_MMLV" in out.columns:
        out["eng_best_minus_MMLV_TM"] = out["foldseek_best_TM"] - out["foldseek_TM_MMLV"]
    if "foldseek_best_TM" in out.columns and "foldseek_TM_Retron" in out.columns:
        out["eng_best_minus_Retron_TM"] = out["foldseek_best_TM"] - out["foldseek_TM_Retron"]
    if "foldseek_TM_MMLV" in out.columns and "foldseek_TM_Retron" in out.columns:
        out["eng_MMLV_minus_Retron_TM"] = out["foldseek_TM_MMLV"] - out["foldseek_TM_Retron"]
    if "foldseek_TM_HIV1" in out.columns and "foldseek_TM_Group2Intron" in out.columns:
        out["eng_HIV1_minus_Group2_TM"] = out["foldseek_TM_HIV1"] - out["foldseek_TM_Group2Intron"]
    if "triad_best_rmsd" in out.columns:
        out["eng_is_broken_triad"] = out["triad_best_rmsd"].isna().astype(float)
    if "connection_mean_pot" in out.columns:
        out["eng_missing_connection_pot"] = out["connection_mean_pot"].isna().astype(float)
    if "pocket_hydrophobic_per_res" in out.columns and "sasa_per_res" in out.columns:
        out["eng_pocket_hydro_x_sasa"] = out["pocket_hydrophobic_per_res"] * out["sasa_per_res"]
    if "perplexity" in out.columns and "log_likelihood" in out.columns:
        out["eng_ll_minus_perplexity"] = out["log_likelihood"] - out["perplexity"]
    return out


def main():
    args = build_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pd.set_option("display.max_columns", 250)
    pd.set_option("display.max_rows", 250)
    pd.set_option("display.width", 240)

    PHASE1_MODE = args.phase1_mode
    USE_ESM_PCA = args.use_esm_pca
    ESM_N_COMPONENTS = args.esm_n_components
    FINAL_TEST_STRATEGY = args.final_test_strategy
    W_CLS = args.w_cls
    W_REG = args.w_reg
    TOP_N_MODELS_FOR_ENSEMBLE = args.top_n_models
    MAX_FEATURES_FOR_PHASE1 = args.max_features
    WRITE_DIAGNOSTICS = not args.no_diagnostics

    train_path = find_file(args.data_dir, "train.csv")
    test_path = find_file(args.data_dir, "test.csv")
    sub_path = find_file(args.data_dir, "sample_submission.csv")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    sample_submission = pd.read_csv(sub_path)

    try:
        esm_path = find_file(args.data_dir, "esm2_embeddings.npz")
        esm = np.load(esm_path, allow_pickle=True)
        esm_names = esm["names"]
        esm_embeddings = esm["embeddings"].astype(np.float32)
        esm_df = pd.DataFrame(esm_embeddings, index=esm_names)
        HAS_ESM = True
    except Exception as e:
        print("ESM not available:", repr(e))
        HAS_ESM = False
        esm_df = None

    print("Resolved paths:")
    print("train:", train_path)
    print("test:", test_path)
    print("sample_submission:", sub_path)
    print("ESM available:", HAS_ESM)
    print("\nShapes:")
    print("train:", train.shape)
    print("test:", test.shape)
    print("sample_submission:", sample_submission.shape)
    print("\nLabel summary:")
    print(train["active"].value_counts())
    print("Active rate:", train["active"].mean())
    print(train["pe_efficiency_pct"].describe())
    print("\nLeakage-awareness checks only; not used for prediction:")
    print("rt_name overlap:", len(set(train["rt_name"]).intersection(set(test["rt_name"]))))
    print("sequence overlap:", len(set(train["sequence"]).intersection(set(test["sequence"]))))

    FORBIDDEN = {"rt_name", "sequence", "active", "pe_efficiency_pct", "rt_family"}
    FOLDSEEK = [
        "foldseek_best_TM", "foldseek_best_LDDT", "foldseek_best_fident",
        "foldseek_TM_HIV1", "foldseek_TM_MMLV", "foldseek_TM_MMLVPE",
        "foldseek_TM_Retron", "foldseek_TM_LTRRetrotransposon",
        "foldseek_TM_Group2Intron", "foldseek_TM_Telomerase",
    ]
    MECH = [
        "triad_found_bin", "triad_best_rmsd", "D1_D2_dist", "D2_D3_dist",
        "hydrophobic_per_res", "salt_per_res", "hbonds_per_res",
        "pocket_hydrophobic_per_res", "pocket_hbonds_per_res", "sasa_per_res",
        "apolar_ratio", "mean_rsasa", "pocket_mean_rsasa", "nterm_avg_sasa",
        "rama_fav", "rama_out", "hairpin_confidence", "hairpin_pass",
        "yxdd_hydrophobic_fraction", "yxdd_mean_hydrophobicity", "yxdd_std_hydrophobicity",
        "yxdd_y_is_strand", "yxdd_x_is_turn", "yxdd_d1_is_turn", "yxdd_d2_is_strand",
    ]
    ELECTRO = [
        "overall_mean_pot", "fingers_mean_pot", "motif12_mean_pot", "lpqg_sp_3A_mean_pot",
        "yxdd_5A_mean_pot", "palm_mean_pot", "thumb_mean_pot", "connection_mean_pot",
    ]
    BIOPHYS = [
        "protein_length_aa", "seq_length", "n_residues", "perplexity", "log_likelihood",
        "instability_index", "gravy", "net_charge", "camsol", "helix_beta_ratio",
        "t40_raw", "t45_raw", "t50_raw", "t55_raw", "t60_raw", "t65_raw",
        "t70_raw", "t75_raw", "t80_raw", "thermophilicity_num",
    ]

    train_fe = add_engineered(train)
    test_fe = add_engineered(test)
    ENG = [c for c in train_fe.columns if c.startswith("eng_") and c in test_fe.columns]

    def existing(cols):
        return [c for c in cols if c in train_fe.columns and c in test_fe.columns and c not in FORBIDDEN]

    feature_sets_base = {
        "foldseek_only": existing(FOLDSEEK),
        "foldseek_drop_fident": existing([c for c in FOLDSEEK if c != "foldseek_best_fident"]),
        "selected_public_safe": existing(FOLDSEEK + [
            "triad_best_rmsd", "D1_D2_dist", "pocket_hydrophobic_per_res", "camsol",
            "perplexity", "instability_index", "net_charge", "protein_length_aa",
        ] + ENG),
        "foldseek_mech_electro": existing(FOLDSEEK + MECH + ELECTRO),
        "foldseek_mech_biophys_eng": existing(FOLDSEEK + MECH + BIOPHYS + ENG),
        "all_selected_no_esm": existing(FOLDSEEK + MECH + ELECTRO + BIOPHYS + ENG),
    }
    feature_sets_base = {k: v[:MAX_FEATURES_FOR_PHASE1] for k, v in feature_sets_base.items()}

    print("\nBase feature sets:")
    for k, v in feature_sets_base.items():
        print(k, len(v))
        print(" ", v)

    logo = LeaveOneGroupOut()

    def get_esm_arrays(train_indices=None, val_indices=None, test_mode=False):
        if not (USE_ESM_PCA and HAS_ESM):
            return None
        train_names = train_fe["rt_name"].values
        test_names = test_fe["rt_name"].values
        if test_mode:
            E_train = esm_df.loc[train_names].values
            E_test = esm_df.loc[test_names].values
            scaler = StandardScaler()
            pca = PCA(n_components=min(ESM_N_COMPONENTS, len(E_train) - 1), random_state=RANDOM_STATE)
            E_train_p = pca.fit_transform(scaler.fit_transform(E_train))
            E_test_p = pca.transform(scaler.transform(E_test))
            return E_train_p, E_test_p, pca.explained_variance_ratio_
        else:
            E_all = esm_df.loc[train_names].values
            E_tr = E_all[train_indices]
            E_va = E_all[val_indices]
            scaler = StandardScaler()
            pca = PCA(n_components=min(ESM_N_COMPONENTS, len(train_indices) - 1), random_state=RANDOM_STATE)
            E_tr_p = pca.fit_transform(scaler.fit_transform(E_tr))
            E_va_p = pca.transform(scaler.transform(E_va))
            return E_tr_p, E_va_p, pca.explained_variance_ratio_

    def preprocess_fit_transform(cols, train_idx, val_idx=None, test_mode=False):
        pre = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
        ])
        X_tr = pre.fit_transform(train_fe.iloc[train_idx][cols])
        if test_mode:
            X_te = pre.transform(test_fe[cols])
            if USE_ESM_PCA and HAS_ESM:
                E_tr, E_te, _ = get_esm_arrays(test_mode=True)
                if len(train_idx) != len(train_fe):
                    E_all = esm_df.loc[train_fe["rt_name"].values].values
                    E_tr_raw = E_all[train_idx]
                    E_te_raw = esm_df.loc[test_fe["rt_name"].values].values
                    scaler = StandardScaler()
                    pca = PCA(n_components=min(ESM_N_COMPONENTS, len(train_idx) - 1), random_state=RANDOM_STATE)
                    E_tr = pca.fit_transform(scaler.fit_transform(E_tr_raw))
                    E_te = pca.transform(scaler.transform(E_te_raw))
                X_tr = np.hstack([X_tr, E_tr])
                X_te = np.hstack([X_te, E_te])
            return X_tr, X_te, pre
        else:
            X_va = pre.transform(train_fe.iloc[val_idx][cols])
            if USE_ESM_PCA and HAS_ESM:
                E_tr, E_va, _ = get_esm_arrays(train_idx, val_idx, test_mode=False)
                X_tr = np.hstack([X_tr, E_tr])
                X_va = np.hstack([X_va, E_va])
            return X_tr, X_va, pre

    classifiers = {
        "logreg_C025": LogisticRegression(penalty="l2", C=0.25, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE, max_iter=5000),
        "logreg_C010": LogisticRegression(penalty="l2", C=0.10, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE, max_iter=5000),
        "linear_svm_C02": SVC(kernel="linear", C=0.20, class_weight="balanced", probability=True, random_state=RANDOM_STATE),
        "extra_trees_d2": ExtraTreesClassifier(n_estimators=500, max_depth=2, min_samples_leaf=4, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "random_forest_d2": RandomForestClassifier(n_estimators=500, max_depth=2, min_samples_leaf=4, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }
    regressors = {
        "ridge_a10": Ridge(alpha=10.0),
        "ridge_a3": Ridge(alpha=3.0),
        "elasticnet": ElasticNet(alpha=0.05, l1_ratio=0.2, random_state=RANDOM_STATE, max_iter=10000),
        "extra_trees_reg_d2": ExtraTreesRegressor(n_estimators=500, max_depth=2, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1),
        "random_forest_reg_d2": RandomForestRegressor(n_estimators=500, max_depth=2, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1),
    }
    USE_PLS = True
    PLS_COMPONENTS = [2, 3, 5]

    if HAS_XGB:
        classifiers["xgb_tiny"] = XGBClassifier(
            n_estimators=120, max_depth=2, learning_rate=0.03,
            subsample=0.80, colsample_bytree=0.80,
            reg_alpha=1.0, reg_lambda=8.0, min_child_weight=3,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
        )
        regressors["xgb_reg_tiny"] = XGBRegressor(
            n_estimators=120, max_depth=2, learning_rate=0.03,
            subsample=0.80, colsample_bytree=0.80,
            reg_alpha=1.0, reg_lambda=8.0, min_child_weight=3,
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    if HAS_LGBM:
        classifiers["lgbm_tiny"] = LGBMClassifier(
            n_estimators=100, max_depth=2, num_leaves=4, learning_rate=0.03,
            min_child_samples=6, reg_alpha=1.0, reg_lambda=8.0,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )
        regressors["lgbm_reg_tiny"] = LGBMRegressor(
            n_estimators=100, max_depth=2, num_leaves=4, learning_rate=0.03,
            min_child_samples=6, reg_alpha=1.0, reg_lambda=8.0,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )
    if HAS_CATBOOST:
        classifiers["catboost_tiny"] = CatBoostClassifier(
            iterations=120, depth=2, learning_rate=0.03, l2_leaf_reg=12,
            loss_function="Logloss", auto_class_weights="Balanced",
            verbose=False, random_seed=RANDOM_STATE,
        )
        regressors["catboost_reg_tiny"] = CatBoostRegressor(
            iterations=120, depth=2, learning_rate=0.03, l2_leaf_reg=12,
            loss_function="RMSE", verbose=False, random_seed=RANDOM_STATE,
        )

    print("\nClassifiers:", list(classifiers.keys()))
    print("Regressors:", list(regressors.keys()), "+ PLS" if USE_PLS else "")

    def fit_predict_classifier(clf, X_tr, y_tr, X_va):
        model = clone(clf)
        model.fit(X_tr, y_tr)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X_va)[:, 1], model
        raw = model.decision_function(X_va)
        return 1.0 / (1.0 + np.exp(-raw)), model

    def fit_predict_regressor(reg, X_tr, y_tr_eff, X_va):
        model = clone(reg)
        y_log = np.log1p(y_tr_eff)
        model.fit(X_tr, y_log)
        pred_log = model.predict(X_va)
        pred_log = np.asarray(pred_log).reshape(-1)
        pred_eff = np.expm1(np.clip(pred_log, 0, None))
        return pred_eff, model

    def fit_predict_pls(n_comp, X_tr, y_tr_eff, X_va):
        max_comp = max(1, min(n_comp, X_tr.shape[0] - 1, X_tr.shape[1]))
        model = PLSRegression(n_components=max_comp)
        y_log = np.log1p(y_tr_eff)
        model.fit(X_tr, y_log)
        pred_log = model.predict(X_va).reshape(-1)
        pred_eff = np.expm1(np.clip(pred_log, 0, None))
        return pred_eff, model

    def evaluate_combo(fs_name, clf_name, reg_name):
        cols = feature_sets_base[fs_name]
        y_active = train_fe["active"].values
        y_eff = train_fe["pe_efficiency_pct"].values
        groups = train_fe["rt_family"].values
        oof_cls = np.zeros(len(train_fe))
        oof_reg = np.zeros(len(train_fe))
        oof_final = np.zeros(len(train_fe))
        fold_rows = []
        clf = classifiers[clf_name]
        is_pls = reg_name.startswith("pls_")
        reg = None if is_pls else regressors[reg_name]
        pls_n = int(reg_name.split("_")[1]) if is_pls else None
        for fold, (tr_idx, va_idx) in enumerate(logo.split(train_fe, y_active, groups), start=1):
            X_tr, X_va, _ = preprocess_fit_transform(cols, tr_idx, va_idx, test_mode=False)
            p_active, _ = fit_predict_classifier(clf, X_tr, y_active[tr_idx], X_va)
            if is_pls:
                pred_eff, _ = fit_predict_pls(pls_n, X_tr, y_eff[tr_idx], X_va)
            else:
                pred_eff, _ = fit_predict_regressor(reg, X_tr, y_eff[tr_idx], X_va)
            fold_score = W_CLS * rank01(p_active) + W_REG * rank01(pred_eff)
            oof_cls[va_idx] = p_active
            oof_reg[va_idx] = pred_eff
            oof_final[va_idx] = fold_score
            fold_rows.append({
                "model": f"{fs_name}__{clf_name}__{reg_name}",
                "fold": fold,
                "heldout_family": groups[va_idx][0],
                "n_val": len(va_idx),
                "active_n_val": int(np.sum(y_active[va_idx])),
                "AP": safe_ap(y_active[va_idx], fold_score),
                "ROC_AUC": safe_auc(y_active[va_idx], fold_score),
                "Spearman_eff": safe_spearman(y_eff[va_idx], fold_score),
            })
        model_id = f"{fs_name}__{clf_name}__{reg_name}"
        rep = metric_report(y_active, y_eff, oof_final, model_id)
        rep.update({"feature_set": fs_name, "clf": clf_name, "reg": reg_name, "n_features": len(cols), "uses_esm_pca": USE_ESM_PCA and HAS_ESM})
        return oof_final, oof_cls, oof_reg, pd.DataFrame(fold_rows), rep

    print("\n==================== LOFO RANK-BLEND EVALUATION ====================")
    all_reports = []
    all_folds = []
    oof_final_store = {}
    oof_cls_store = {}
    oof_reg_store = {}

    feature_grid = list(feature_sets_base.keys())
    clf_grid = ["logreg_C025", "logreg_C010", "extra_trees_d2", "random_forest_d2"]
    if HAS_LGBM:
        clf_grid.append("lgbm_tiny")
    if HAS_CATBOOST:
        clf_grid.append("catboost_tiny")
    if HAS_XGB:
        clf_grid.append("xgb_tiny")

    reg_grid = ["ridge_a10", "ridge_a3", "elasticnet", "extra_trees_reg_d2"]
    if HAS_LGBM:
        reg_grid.append("lgbm_reg_tiny")
    if HAS_CATBOOST:
        reg_grid.append("catboost_reg_tiny")
    if HAS_XGB:
        reg_grid.append("xgb_reg_tiny")
    if USE_PLS:
        reg_grid += [f"pls_{n}" for n in PLS_COMPONENTS]

    for fs in feature_grid:
        for clf_name in clf_grid:
            for reg_name in reg_grid:
                try:
                    oof, oof_c, oof_r, folds, rep = evaluate_combo(fs, clf_name, reg_name)
                    all_reports.append(rep)
                    all_folds.append(folds)
                    oof_final_store[rep["model"]] = oof
                    oof_cls_store[rep["model"]] = oof_c
                    oof_reg_store[rep["model"]] = oof_r
                    print(rep["model"], "AP=", round(rep["AP_all"], 4), "Spearman=", round(rep["Spearman_eff_all"], 4))
                except Exception as e:
                    print("FAILED", fs, clf_name, reg_name, repr(e))

    results = pd.DataFrame(all_reports).sort_values(["AP_all", "Spearman_eff_all"], ascending=False)
    fold_results = pd.concat(all_folds, ignore_index=True)
    print("\nTop models:")
    print(results.head(80))
    print("\nPer-family top models:")
    top_ids = results.head(10)["model"].tolist()
    print(fold_results[fold_results["model"].isin(top_ids)].sort_values(["model", "heldout_family"]))

    candidate = results.copy()
    candidate["selection_score"] = (
        candidate["AP_all"].fillna(0)
        + 0.65 * candidate["Spearman_eff_all"].fillna(0)
        + 0.20 * candidate["Spearman_eff_active_only"].fillna(0)
        + 0.10 * candidate["MCC_at_median"].fillna(0)
        - 0.0015 * candidate["n_features"].fillna(0)
    )
    if PHASE1_MODE == "public_aggressive":
        candidate["selection_score"] = (
            candidate["AP_all"].fillna(0)
            + 0.85 * candidate["Spearman_eff_all"].fillna(0)
            + 0.25 * candidate["Spearman_eff_active_only"].fillna(0)
            - 0.0005 * candidate["n_features"].fillna(0)
        )
    candidate = candidate.sort_values("selection_score", ascending=False)
    print("\nCandidate ranking:")
    print(candidate.head(50))

    ensemble_ids = candidate.head(TOP_N_MODELS_FOR_ENSEMBLE)["model"].tolist()
    print("\nSelected ensemble ids:")
    for m in ensemble_ids:
        print(" -", m)

    oof_ensemble = np.mean([rank01(oof_final_store[m]) for m in ensemble_ids], axis=0)
    ens_report = metric_report(train_fe["active"].values, train_fe["pe_efficiency_pct"].values, oof_ensemble, "phase1_rankblend_ensemble")
    print("\nOOF ensemble report:")
    print(pd.Series(ens_report))

    def fit_predict_full_model(model_id):
        fs, clf_name, reg_name = model_id.split("__")
        cols = feature_sets_base[fs]
        y_active = train_fe["active"].values
        y_eff = train_fe["pe_efficiency_pct"].values
        all_idx = np.arange(len(train_fe))
        X_tr, X_te, _ = preprocess_fit_transform(cols, all_idx, test_mode=True)
        p_test, _ = fit_predict_classifier(classifiers[clf_name], X_tr, y_active, X_te)
        if reg_name.startswith("pls_"):
            pred_eff, _ = fit_predict_pls(int(reg_name.split("_")[1]), X_tr, y_eff, X_te)
        else:
            pred_eff, _ = fit_predict_regressor(regressors[reg_name], X_tr, y_eff, X_te)
        score = W_CLS * rank01(p_test) + W_REG * rank01(pred_eff)
        return score, p_test, pred_eff

    def fit_predict_lofo_bagged_model(model_id):
        fs, clf_name, reg_name = model_id.split("__")
        cols = feature_sets_base[fs]
        y_active = train_fe["active"].values
        y_eff = train_fe["pe_efficiency_pct"].values
        groups = train_fe["rt_family"].values
        test_scores = []
        test_p_scores = []
        test_eff_scores = []
        for fold, (tr_idx, va_idx) in enumerate(logo.split(train_fe, y_active, groups), start=1):
            X_tr, X_te, _ = preprocess_fit_transform(cols, tr_idx, test_mode=True)
            p_test, _ = fit_predict_classifier(classifiers[clf_name], X_tr, y_active[tr_idx], X_te)
            if reg_name.startswith("pls_"):
                pred_eff, _ = fit_predict_pls(int(reg_name.split("_")[1]), X_tr, y_eff[tr_idx], X_te)
            else:
                pred_eff, _ = fit_predict_regressor(regressors[reg_name], X_tr, y_eff[tr_idx], X_te)
            score = W_CLS * rank01(p_test) + W_REG * rank01(pred_eff)
            test_scores.append(score)
            test_p_scores.append(p_test)
            test_eff_scores.append(pred_eff)
        return (
            np.mean([rank01(s) for s in test_scores], axis=0),
            np.mean(test_p_scores, axis=0),
            np.mean(test_eff_scores, axis=0),
        )

    member_full = {}
    member_bag = {}
    member_components = []
    for model_id in ensemble_ids:
        full_score, full_p, full_eff = fit_predict_full_model(model_id)
        bag_score, bag_p, bag_eff = fit_predict_lofo_bagged_model(model_id)
        member_full[model_id] = full_score
        member_bag[model_id] = bag_score
        member_components.append(pd.DataFrame({
            "rt_name": test_fe["rt_name"].values,
            "model": model_id,
            "full_score": full_score,
            "bag_score": bag_score,
            "full_p_active": full_p,
            "bag_p_active": bag_p,
            "full_pred_eff": full_eff,
            "bag_pred_eff": bag_eff,
        }))

    full_ensemble = np.mean([rank01(member_full[m]) for m in ensemble_ids], axis=0)
    bag_ensemble = np.mean([rank01(member_bag[m]) for m in ensemble_ids], axis=0)
    if FINAL_TEST_STRATEGY == "full_train":
        final_score = rank01(full_ensemble)
    elif FINAL_TEST_STRATEGY == "lofo_bagging":
        final_score = rank01(bag_ensemble)
    elif FINAL_TEST_STRATEGY == "blend":
        final_score = rank01(0.55 * rank01(full_ensemble) + 0.45 * rank01(bag_ensemble))
    else:
        raise ValueError(f"Unknown FINAL_TEST_STRATEGY: {FINAL_TEST_STRATEGY}")

    print("\nTest score summaries:")
    print("full ensemble")
    print(pd.Series(full_ensemble).describe())
    print("bag ensemble")
    print(pd.Series(bag_ensemble).describe())
    print("final")
    print(pd.Series(final_score).describe())

    submission = sample_submission[["rt_name"]].copy()
    score_df = pd.DataFrame({"rt_name": test_fe["rt_name"].values, "predicted_score": final_score})
    submission = submission.merge(score_df, on="rt_name", how="left")
    if submission["predicted_score"].isna().any():
        raise ValueError("Missing predictions for sample_submission rows")
    out_path = args.out_dir / "submission.csv"
    submission.to_csv(out_path, index=False)
    print("\nSubmission written:", out_path)
    print(submission.head(30))

    if WRITE_DIAGNOSTICS:
        diag_dir = args.out_dir / "phase1_nonleakage_rankblend_diagnostics"
        diag_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(diag_dir / "lofo_rankblend_results.csv", index=False)
        fold_results.to_csv(diag_dir / "lofo_per_family_results.csv", index=False)
        candidate.to_csv(diag_dir / "candidate_ranking.csv", index=False)
        pd.DataFrame(oof_final_store).to_csv(diag_dir / "oof_final_matrix.csv", index=False)
        pd.DataFrame(oof_cls_store).to_csv(diag_dir / "oof_classifier_matrix.csv", index=False)
        pd.DataFrame(oof_reg_store).to_csv(diag_dir / "oof_regressor_matrix.csv", index=False)
        submission.to_csv(diag_dir / "submission_copy.csv", index=False)
        pd.concat(member_components, ignore_index=True).to_csv(diag_dir / "test_member_components.csv", index=False)
        pd.DataFrame({"model": ensemble_ids}).to_csv(diag_dir / "selected_ensemble_models.csv", index=False)
        metadata = {
            "phase": "Phase 1 competitive non-leakage",
            "phase1_mode": PHASE1_MODE,
            "use_esm_pca": USE_ESM_PCA and HAS_ESM,
            "esm_n_components": ESM_N_COMPONENTS if USE_ESM_PCA and HAS_ESM else 0,
            "final_test_strategy": FINAL_TEST_STRATEGY,
            "w_cls": W_CLS,
            "w_reg": W_REG,
            "ensemble_ids": ensemble_ids,
            "uses_rt_name_as_feature": False,
            "uses_sequence_as_feature": False,
            "uses_rt_family_as_feature": False,
            "uses_direct_label_copying": False,
            "uses_train_test_identity_matching": False,
            "oof_ensemble_report": ens_report,
            "random_state": RANDOM_STATE,
        }
        with open(diag_dir / "model_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        print("\nDiagnostics written:", diag_dir)
        for p in sorted(diag_dir.glob("*")):
            print(" -", p.name)

    print("""
Phase 1 non-leakage rank-blend pipeline complete.
This pipeline is designed to compete better on public score than pure activity probability while avoiding direct leakage.
""")


if __name__ == "__main__":
    main()
