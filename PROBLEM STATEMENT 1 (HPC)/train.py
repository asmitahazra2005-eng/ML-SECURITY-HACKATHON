"""
train.py - one-class anomaly detector for backdoor inference traces (HPCs).

Trains ONLY on clean traces. Ensemble of Isolation Forest, One-Class SVM and
Elliptic Envelope (Mahalanobis). Threshold and score normalisation come from
out-of-fold (cross-validated) clean scores, so they are not over-optimistic.

Usage:
    python train.py --csv trace.csv --out backdoor_hpc_detector.joblib
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.svm import OneClassSVM

SEED = 42
TARGET_FPR = 0.05          # threshold = (1 - TARGET_FPR) quantile of clean OOF scores
N_FOLDS = 5


def make_scaler():
    # log handles the heavy tail in `cycles`; RobustScaler resists outliers
    return Pipeline([("log", FunctionTransformer(np.log1p, validate=False)),
                     ("robust", RobustScaler())])


def make_models():
    return {
        "iso_forest": IsolationForest(n_estimators=500, random_state=SEED, n_jobs=-1),
        "ocsvm": OneClassSVM(kernel="rbf", gamma="scale", nu=0.05),
        "elliptic_envelope": EllipticEnvelope(support_fraction=0.9, contamination=0.05,
                                              random_state=SEED),
    }


def raw_scores(models, Xs):
    # higher = more anomalous (same convention as detect.py)
    return {
        "iso": -models["iso_forest"].score_samples(Xs),
        "ocsvm": -models["ocsvm"].decision_function(Xs),
        "ee": models["elliptic_envelope"].mahalanobis(Xs),
    }


def fit_all(X_raw):
    scaler = make_scaler().fit(X_raw)
    Xs = scaler.transform(X_raw)
    models = make_models()
    for m in models.values():
        m.fit(Xs)
    return scaler, models


def combine(raw, norm_stats):
    parts = []
    for k, s in raw.items():
        lo, hi = norm_stats[k]
        parts.append((s - lo) / ((hi - lo) if (hi - lo) > 1e-9 else 1.0))
    return np.mean(parts, axis=0)


def synthetic_anomalies(X, rng):
    """Rough sanity-check anomalies. NOT real backdoor data."""
    sd = X.std(axis=0)
    out = {}
    for c in X.columns:
        for k in (2, 3):
            A = X.copy()
            A[c] = A[c] + k * sd[c]
            out[f"shift {c} +{k}sd"] = A
    B = X.copy()                                   # break feature correlation
    B["LLC-loads"] = rng.permutation(B["LLC-loads"].values)
    out["decorrelate LLC-loads"] = B
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="trace.csv")
    ap.add_argument("--out", default="backdoor_hpc_detector.joblib")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    feature_names = list(df.columns)
    df = df.replace([np.inf, -np.inf], np.nan)
    medians = df.median()
    df = df.fillna(medians)
    X = df[feature_names]
    Xv = X.values.astype(np.float64)
    print(f"[info] {Xv.shape[0]} clean rows, features = {feature_names}")

    # ---- out-of-fold raw scores on clean data
    oof = {"iso": np.zeros(len(Xv)), "ocsvm": np.zeros(len(Xv)), "ee": np.zeros(len(Xv))}
    for tr, te in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(Xv):
        sc, ms = fit_all(Xv[tr])
        r = raw_scores(ms, sc.transform(Xv[te]))
        for k in oof:
            oof[k][te] = r[k]

    norm_stats = {k: (float(np.percentile(v, 1)), float(np.percentile(v, 99)))
                  for k, v in oof.items()}
    oof_ens = combine(oof, norm_stats)
    threshold = float(np.percentile(oof_ens, 100 * (1 - TARGET_FPR)))
    print(f"[info] threshold = {threshold:.4f} "
          f"(clean OOF FPR = {(oof_ens > threshold).mean():.3f})")

    # ---- final fit on all clean data
    scaler, models = fit_all(Xv)
    artifact = {"scaler": scaler, "iso_forest": models["iso_forest"],
                "ocsvm": models["ocsvm"], "elliptic_envelope": models["elliptic_envelope"],
                "norm_stats": norm_stats, "feature_names": feature_names,
                "threshold": threshold, "train_medians": medians.to_dict()}
    joblib.dump(artifact, args.out)
    print(f"[info] saved {args.out}")

    # ---- synthetic sanity check (held-out clean = OOF scores; anomalies = scored by final model)
    rng = np.random.default_rng(SEED)
    report = {}
    for name, A in synthetic_anomalies(X, rng).items():
        sa = combine(raw_scores(models, scaler.transform(A.values)), norm_stats)
        y = np.r_[np.zeros(len(oof_ens)), np.ones(len(sa))]
        report[name] = {"AUROC": round(float(roc_auc_score(y, np.r_[oof_ens, sa])), 3),
                        "TPR@thr": round(float((sa > threshold).mean()), 3)}
    print("[sanity check on SYNTHETIC anomalies - rough only]")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
