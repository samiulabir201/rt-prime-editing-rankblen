#!/usr/bin/env python3
"""
Lightweight investigation script for the RT prime editing dataset.

Run:
    python scripts/investigate_data.py --data-dir data --out-dir outputs/analysis
"""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kruskal, mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/analysis"))
    return p.parse_args()


def find_file(data_dir: Path, name: str) -> Path:
    direct = data_dir / name
    if direct.exists():
        return direct
    matches = list(data_dir.rglob(name))
    if matches:
        return matches[0]
    raise FileNotFoundError(name)


def safe_spearman(y, x):
    y = np.asarray(y)
    x = np.asarray(x)
    if len(y) < 3 or len(np.unique(y)) < 2 or len(np.unique(x)) < 2:
        return np.nan
    return spearmanr(y, x).correlation


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(find_file(args.data_dir, "train.csv"))
    test = pd.read_csv(find_file(args.data_dir, "test.csv"))
    feature_dictionary = pd.read_csv(find_file(args.data_dir, "feature_dictionary.csv"))
    family_splits = pd.read_csv(find_file(args.data_dir, "family_splits.csv"))

    print("Loaded train", train.shape)
    print("Loaded test", test.shape)

    # Basic audit
    basic = {
        "train_shape": train.shape,
        "test_shape": test.shape,
        "duplicate_rt_name_count": int(train["rt_name"].duplicated().sum()),
        "duplicate_sequence_count": int(train["sequence"].duplicated().sum()),
        "active_count": int(train["active"].sum()),
        "inactive_count": int((1 - train["active"]).sum()),
        "active_rate": float(train["active"].mean()),
        "train_test_rt_name_overlap": int(len(set(train["rt_name"]).intersection(set(test["rt_name"])))),
        "train_test_sequence_overlap": int(len(set(train["sequence"]).intersection(set(test["sequence"])))),
    }
    with open(args.out_dir / "basic_audit.json", "w") as f:
        json.dump(basic, f, indent=2)

    # Family summary
    family_summary = train.groupby("rt_family").agg(
        n=("rt_name", "count"),
        active_n=("active", "sum"),
        active_rate=("active", "mean"),
        mean_eff=("pe_efficiency_pct", "mean"),
        median_eff=("pe_efficiency_pct", "median"),
        max_eff=("pe_efficiency_pct", "max"),
        mean_length=("protein_length_aa", "mean"),
    ).sort_values(["active_rate", "n"], ascending=[False, False])
    family_summary.to_csv(args.out_dir / "family_summary.csv")

    # Missingness
    missing = pd.DataFrame({
        "missing_n": train.isna().sum(),
        "missing_rate": train.isna().mean(),
    }).query("missing_n > 0").sort_values("missing_rate", ascending=False)
    missing.to_csv(args.out_dir / "missingness_table.csv")

    miss_rows = []
    for col in missing.index:
        flag = train[col].isna().astype(int)
        if flag.nunique() < 2:
            continue
        miss_rows.append({
            "feature": col,
            "missing_rate": float(flag.mean()),
            "active_rate_when_missing": float(train.loc[flag == 1, "active"].mean()) if (flag == 1).any() else np.nan,
            "active_rate_when_present": float(train.loc[flag == 0, "active"].mean()) if (flag == 0).any() else np.nan,
            "missing_flag_ap_for_active": average_precision_score(train["active"], flag),
        })
    pd.DataFrame(miss_rows).sort_values("missing_rate", ascending=False).to_csv(args.out_dir / "missingness_activity_association.csv", index=False)

    # Feature associations
    numeric_cols = [
        c for c in train.columns
        if pd.api.types.is_numeric_dtype(train[c]) and c not in ["active", "pe_efficiency_pct"]
    ]
    assoc_rows = []
    for col in numeric_cols:
        x = train[col]
        mask = x.notna()
        if mask.sum() < 5 or x[mask].nunique() <= 1:
            continue
        try:
            u_p = mannwhitneyu(train.loc[mask & (train["active"] == 1), col], train.loc[mask & (train["active"] == 0), col]).pvalue
        except Exception:
            u_p = np.nan
        family_values = []
        for fam, df in train.groupby("rt_family"):
            vals = df[col].dropna().values
            if len(vals):
                family_values.append(vals)
        try:
            fam_stat, fam_p = kruskal(*family_values) if len(family_values) >= 2 else (np.nan, np.nan)
        except Exception:
            fam_stat, fam_p = np.nan, np.nan
        assoc_rows.append({
            "feature": col,
            "spearman_active": safe_spearman(train.loc[mask, "active"], x[mask]),
            "spearman_efficiency": safe_spearman(train.loc[mask, "pe_efficiency_pct"], x[mask]),
            "mannwhitney_p_active_vs_inactive": u_p,
            "missing_rate": float(x.isna().mean()),
            "kruskal_family_stat": fam_stat,
            "kruskal_family_p": fam_p,
        })
    assoc = pd.DataFrame(assoc_rows)
    assoc["abs_spearman_active"] = assoc["spearman_active"].abs()
    assoc["abs_spearman_efficiency"] = assoc["spearman_efficiency"].abs()
    assoc.sort_values(["abs_spearman_active", "abs_spearman_efficiency"], ascending=False).to_csv(
        args.out_dir / "feature_target_family_association.csv", index=False
    )

    # YXDD motif summary
    if "yxdd_seq" in train.columns:
        yxdd = train.groupby("yxdd_seq", dropna=False).agg(
            n=("rt_name", "count"),
            active_n=("active", "sum"),
            active_rate=("active", "mean"),
            mean_eff=("pe_efficiency_pct", "mean"),
        ).sort_values(["active_rate", "n"], ascending=[False, False])
        yxdd.to_csv(args.out_dir / "yxdd_motif_summary.csv")

    # ESM diagnostics
    try:
        esm = np.load(find_file(args.data_dir, "esm2_embeddings.npz"), allow_pickle=True)
        names = esm["names"]
        emb = esm["embeddings"].astype(np.float32)
        esm_df = pd.DataFrame(emb, index=names)
        E = esm_df.loc[train["rt_name"].values].values
        D = cosine_distances(E)
        np.fill_diagonal(D, np.inf)
        nn_idx = D.argmin(axis=1)
        nn_rows = []
        for i, j in enumerate(nn_idx):
            nn_rows.append({
                "rt_name": train.iloc[i]["rt_name"],
                "family": train.iloc[i]["rt_family"],
                "active": int(train.iloc[i]["active"]),
                "nearest_neighbor": train.iloc[j]["rt_name"],
                "nn_family": train.iloc[j]["rt_family"],
                "nn_active": int(train.iloc[j]["active"]),
                "cosine_distance": float(D[i, j]),
                "same_family": bool(train.iloc[i]["rt_family"] == train.iloc[j]["rt_family"]),
                "same_active": bool(train.iloc[i]["active"] == train.iloc[j]["active"]),
            })
        nn = pd.DataFrame(nn_rows)
        nn.to_csv(args.out_dir / "esm_nearest_neighbor_diagnostics.csv", index=False)
        scaler = StandardScaler()
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(scaler.fit_transform(E))
        pd.DataFrame({
            "rt_name": train["rt_name"],
            "rt_family": train["rt_family"],
            "active": train["active"],
            "esm_pc1": coords[:, 0],
            "esm_pc2": coords[:, 1],
        }).to_csv(args.out_dir / "esm_pca2_coordinates.csv", index=False)
        with open(args.out_dir / "esm_summary.json", "w") as f:
            json.dump({
                "nearest_neighbor_same_family_rate": float(nn["same_family"].mean()),
                "nearest_neighbor_same_active_rate": float(nn["same_active"].mean()),
                "pca2_explained_variance": [float(x) for x in pca.explained_variance_ratio_],
            }, f, indent=2)
    except Exception as e:
        print("Skipping ESM diagnostics:", repr(e))

    feature_dictionary.to_csv(args.out_dir / "feature_dictionary_copy.csv", index=False)
    family_splits.to_csv(args.out_dir / "family_splits_copy.csv", index=False)

    print("Analysis outputs written to", args.out_dir)
    for p in sorted(args.out_dir.glob("*")):
        print(" -", p.name)


if __name__ == "__main__":
    main()
