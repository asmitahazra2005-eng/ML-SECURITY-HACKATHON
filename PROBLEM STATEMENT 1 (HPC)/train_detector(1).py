"""
train_detector.py
==================
Trains an anomaly detector for backdoor-attack detection using Hardware
Performance Counter (HPC) traces collected from BENIGN inferences only.

Problem recap
-------------
- Only clean (benign) HPC traces are available for training (strict
  anomaly-detection scenario -- no backdoor traces are ever seen).
- At evaluation time, the detector will see a mix of clean and backdoor
  traces and must flag the backdoor ones as anomalies.
- Metrics used by the grader: Accuracy, TPR, FPR, F1, AUROC.

Method
------
1.  Load the benign trace CSV (any number of numeric HPC columns is
    supported -- the script auto-detects them).
2.  Split the benign data into a TRAIN set (fit the models) and a
    CALIBRATION set (never seen by the models, used only to set the
    decision threshold on real clean data).
3.  Standardize features (zero mean / unit variance) using statistics
    from the TRAIN split only.
4.  Fit three complementary one-class models on the scaled TRAIN data:
        - Isolation Forest   : isolates points via random partitioning;
                                anomalies need fewer splits to isolate.
        - One-Class SVM (RBF): learns a smooth boundary enclosing the
                                bulk of the benign distribution.
        - Elliptic Envelope  : fits a robust Gaussian and flags points
                                far away in Mahalanobis distance --
                                a natural fit for continuous, roughly
                                Gaussian HPC counters.
    Each gives a different "view" of what makes a trace unusual, so an
    attacker who evades one geometry is less likely to evade all three.
5.  Convert every model's raw output into a common "anomaly score" (higher
    = more anomalous), min-max normalize each using TRAIN statistics, and
    average them into a single ENSEMBLE SCORE.
6.  Since no real backdoor traces exist, synthetic anomalies are injected
    (feature shifts / feature scaling meant to emulate the effect a
    trigger computation would have on counters like cycles or cache
    references) purely to SANITY-CHECK the ensemble and report proxy
    AUROC / TPR / FPR / F1 numbers. They are NEVER used to fit the models
    or the decision threshold, to avoid overfitting to a guessed attack
    pattern.
7.  The deployment decision threshold is fixed as a percentile of the
    ensemble score computed on the real, held-out CALIBRATION split, so
    the false-positive rate on clean traffic is controlled directly
    (e.g. "flag the top 5% most unusual clean traces as suspicious" ->
    threshold gives ~5% FPR on clean data by construction).
8.  Everything needed for inference (scaler, the three fitted models,
    per-model normalization stats, the ensemble weights, the threshold,
    and the expected feature column order) is bundled into one artifact:
        backdoor_hpc_detector.joblib
    which `detect.py` loads to score new traces.

Usage
-----
    python train_detector.py --csv trace.csv --target-fpr 0.05
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.metrics import roc_auc_score, f1_score

SEED = 42
ARTIFACT_PATH = "backdoor_hpc_detector.joblib"


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_benign_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Keep only numeric HPC columns; drop anything like an index/label column
    # that might accidentally be present.
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    dropped = set(df.columns) - set(numeric_df.columns)
    if dropped:
        print(f"[info] ignoring non-numeric columns: {sorted(dropped)}")
    numeric_df = numeric_df.dropna()
    print(f"[info] loaded {len(numeric_df)} benign traces, "
          f"{numeric_df.shape[1]} HPC features: {list(numeric_df.columns)}")
    return numeric_df


# --------------------------------------------------------------------------- #
# Synthetic anomalies (SANITY CHECK ONLY -- never used to fit model/threshold)
# --------------------------------------------------------------------------- #
def make_synthetic_anomalies(X_benign: np.ndarray, rng: np.random.Generator,
                              n_samples: int) -> np.ndarray:
    """
    Emulate the plausible side-effects of a backdoor trigger on HPC counters:
    a trigger typically adds extra branches / memory accesses / compute, so
    it tends to *shift* and/or *scale* one or more counters relative to a
    clean run. We generate synthetic points by perturbing random benign rows
    with random per-feature shifts and scalings of varying magnitude.
    This is only used to estimate proxy detection metrics before the real
    private evaluation -- it does NOT teach the model what a real trigger
    looks like.
    """
    n_features = X_benign.shape[1]
    feature_std = X_benign.std(axis=0) + 1e-9
    base_idx = rng.integers(0, len(X_benign), size=n_samples)
    synth = X_benign[base_idx].copy()

    for i in range(n_samples):
        n_perturbed = rng.integers(1, max(2, n_features // 2 + 1))
        cols = rng.choice(n_features, size=n_perturbed, replace=False)
        for c in cols:
            mode = rng.choice(["shift", "scale"])
            direction = rng.choice([-1.0, 1.0])
            if mode == "shift":
                magnitude = rng.uniform(3.0, 10.0)  # in units of std-dev
                synth[i, c] += direction * magnitude * feature_std[c]
            else:
                factor = rng.uniform(1.3, 3.0)
                synth[i, c] *= factor if direction > 0 else 1.0 / factor
    return synth


# --------------------------------------------------------------------------- #
# Ensemble anomaly scoring
# --------------------------------------------------------------------------- #
class HPCAnomalyEnsemble:
    """Wraps IsolationForest + OneClassSVM + EllipticEnvelope into one
    normalized, averaged anomaly score in [0, ~1]."""

    def __init__(self, seed: int = SEED):
        self.seed = seed
        self.scaler = StandardScaler()
        self.iso = IsolationForest(
            n_estimators=300, contamination="auto",
            random_state=seed, n_jobs=-1,
        )
        self.ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
        self.ee = EllipticEnvelope(contamination=0.05, random_state=seed)
        self._norm_stats = {}  # per-model (min, max) of raw anomaly score on TRAIN

    def fit(self, X_train_raw: np.ndarray):
        X = self.scaler.fit_transform(X_train_raw)
        self.iso.fit(X)
        self.ocsvm.fit(X)
        self.ee.fit(X)

        raw = self._raw_scores(X, already_scaled=True)
        for name, scores in raw.items():
            self._norm_stats[name] = (float(scores.min()), float(scores.max()))
        return self

    def _raw_scores(self, X, already_scaled=False):
        """Return dict of RAW anomaly scores (higher = more anomalous) per model."""
        Xs = X if already_scaled else self.scaler.transform(X)
        return {
            # score_samples: higher = more normal -> negate
            "iso": -self.iso.score_samples(Xs),
            # decision_function: higher = more normal (inside boundary) -> negate
            "ocsvm": -self.ocsvm.decision_function(Xs),
            # mahalanobis distance: higher = more anomalous already
            "ee": self.ee.mahalanobis(Xs),
        }

    def score(self, X_raw: np.ndarray) -> np.ndarray:
        """Ensemble anomaly score (average of min-max normalized per-model
        scores, using normalization stats fit on TRAIN data). Output is
        roughly in [0, 1] for in-distribution ranges but can exceed 1 for
        strong anomalies (min-max is not clipped)."""
        raw = self._raw_scores(X_raw, already_scaled=False)
        normalized = []
        for name, scores in raw.items():
            lo, hi = self._norm_stats[name]
            denom = (hi - lo) if (hi - lo) > 1e-9 else 1.0
            normalized.append((scores - lo) / denom)
        return np.mean(normalized, axis=0)


# --------------------------------------------------------------------------- #
# Metrics helper
# --------------------------------------------------------------------------- #
def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    acc = (tp + tn) / len(y_true)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auroc = roc_auc_score(y_true, y_score)
    except ValueError:
        auroc = float("nan")
    return {"accuracy": acc, "tpr": tpr, "fpr": fpr, "f1": f1, "auroc": auroc,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="trace.csv", help="Path to benign HPC trace CSV")
    parser.add_argument("--target-fpr", type=float, default=0.05,
                         help="Desired false-positive rate on CLEAN traces "
                              "(sets the detection threshold). Default 0.05")
    parser.add_argument("--calib-frac", type=float, default=0.2,
                         help="Fraction of benign data held out to calibrate "
                              "the threshold (never used to fit the models).")
    parser.add_argument("--n-synthetic", type=int, default=400,
                         help="Number of synthetic anomalies for the sanity-check report.")
    parser.add_argument("--out", default=ARTIFACT_PATH, help="Output artifact path")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)

    # 1. Load data
    df = load_benign_data(args.csv)
    feature_names = list(df.columns)
    X = df.values.astype(np.float64)

    # 2. Split: TRAIN (fit models) vs CALIBRATION (set threshold on real clean data)
    X_train, X_calib = train_test_split(
        X, test_size=args.calib_frac, random_state=SEED, shuffle=True
    )
    print(f"[info] train={len(X_train)} rows, calibration={len(X_calib)} rows")

    # 3-5. Fit ensemble
    model = HPCAnomalyEnsemble(seed=SEED)
    model.fit(X_train)
    print("[info] fitted IsolationForest + OneClassSVM + EllipticEnvelope ensemble")

    # 7. Threshold from REAL benign calibration data only
    calib_scores = model.score(X_calib)
    threshold = float(np.quantile(calib_scores, 1.0 - args.target_fpr))
    realized_fpr = float(np.mean(calib_scores > threshold))
    print(f"[info] threshold={threshold:.4f} -> realized FPR on calibration "
          f"clean data = {realized_fpr:.3f} (target {args.target_fpr:.3f})")

    # 6. Synthetic-anomaly sanity check (NOT used to fit threshold/models)
    X_synth = make_synthetic_anomalies(X_calib, rng, args.n_synthetic)
    y_eval = np.concatenate([np.zeros(len(X_calib)), np.ones(len(X_synth))])
    X_eval = np.vstack([X_calib, X_synth])
    scores_eval = model.score(X_eval)
    preds_eval = (scores_eval > threshold).astype(int)
    metrics = binary_metrics(y_eval, preds_eval, scores_eval)

    print("\n[proxy sanity-check metrics -- synthetic anomalies, NOT the real grader set]")
    print(f"  Accuracy : {metrics['accuracy']:.3f}")
    print(f"  TPR      : {metrics['tpr']:.3f}")
    print(f"  FPR      : {metrics['fpr']:.3f}")
    print(f"  F1       : {metrics['f1']:.3f}")
    print(f"  AUROC    : {metrics['auroc']:.3f}")
    print("  (confusion: TP={tp} FP={fp} TN={tn} FN={fn})".format(**metrics))

    # 8. Save artifact
    artifact = {
        "scaler": model.scaler,
        "iso_forest": model.iso,
        "ocsvm": model.ocsvm,
        "elliptic_envelope": model.ee,
        "norm_stats": model._norm_stats,
        "threshold": threshold,
        "feature_names": feature_names,
        "target_fpr": args.target_fpr,
        "seed": SEED,
    }
    joblib.dump(artifact, args.out)
    print(f"\n[info] saved detector artifact to: {args.out}")

    with open("training_report.json", "w") as f:
        json.dump({
            "feature_names": feature_names,
            "n_train": len(X_train),
            "n_calibration": len(X_calib),
            "threshold": threshold,
            "target_fpr": args.target_fpr,
            "realized_fpr_on_calibration": realized_fpr,
            "synthetic_sanity_check_metrics": metrics,
        }, f, indent=2)
    print("[info] wrote training_report.json")


if __name__ == "__main__":
    sys.exit(main())
