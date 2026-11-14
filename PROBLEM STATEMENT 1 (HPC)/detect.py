"""
detect.py - score HPC traces with the trained backdoor detector.

Usage:
    python detect.py --csv anomaly_trace.csv --model backdoor_hpc_detector.joblib
    python detect.py --csv labelled.csv --label-col label     # also prints metrics
Output: predictions.csv with `anomaly_score` and `is_backdoor` (1 = backdoor).
"""
import argparse
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score


def raw_scores(a, Xs):
    return {"iso": -a["iso_forest"].score_samples(Xs),
            "ocsvm": -a["ocsvm"].decision_function(Xs),
            "ee": a["elliptic_envelope"].mahalanobis(Xs)}


def ensemble_score(a, X_raw):
    Xs = a["scaler"].transform(X_raw)
    parts = []
    for k, s in raw_scores(a, Xs).items():
        lo, hi = a["norm_stats"][k]
        parts.append((s - lo) / ((hi - lo) if (hi - lo) > 1e-9 else 1.0))
    return np.mean(parts, axis=0)


def binary_metrics(y, p, s):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    try:
        auroc = roc_auc_score(y, s)
    except ValueError:
        auroc = float("nan")
    return {"accuracy": (tp + tn) / len(y),
            "tpr": tp / (tp + fn) if tp + fn else float("nan"),
            "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "f1": f1_score(y, p, zero_division=0), "auroc": auroc,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="CSV of traces to score")
    ap.add_argument("--model", default="backdoor_hpc_detector.joblib")
    ap.add_argument("--label-col", default=None,
                    help="optional ground-truth column (1=backdoor, 0=clean)")
    ap.add_argument("--out", default="predictions.csv")
    return ap


def main(argv=None):
    ap = build_parser()
    # notebooks pass explicit argv and may carry extra kernel flags
    args = ap.parse_known_args(argv)[0] if argv is not None else ap.parse_args()

    a = joblib.load(args.model)
    feats, thr = a["feature_names"], a["threshold"]
    df = pd.read_csv(args.csv)
    missing = [c for c in feats if c not in df.columns]
    if missing:
        print(f"[error] input CSV is missing required HPC columns: {missing}")
        sys.exit(1)

    X = df[feats].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(pd.Series(a.get("train_medians", X.median().to_dict())))
    X = X.fillna(0.0).values

    scores = ensemble_score(a, X)
    preds = (scores > thr).astype(int)
    out = df.copy()
    out["anomaly_score"] = scores
    out["is_backdoor"] = preds
    out.to_csv(args.out, index=False)
    print(f"[info] scored {len(df)} traces -> {args.out}")
    print(f"[info] flagged {preds.sum()} / {len(preds)} as backdoor (threshold={thr:.4f})")

    if args.label_col:
        if args.label_col not in df.columns:
            print(f"[warn] label column '{args.label_col}' not found; skipping metrics")
        else:
            m = binary_metrics(df[args.label_col].values.astype(int), preds, scores)
            print(f"Accuracy {m['accuracy']:.3f} | TPR {m['tpr']:.3f} | FPR {m['fpr']:.3f} | "
                  f"F1 {m['f1']:.3f} | AUROC {m['auroc']:.3f}")
            print(f"TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']}")


if __name__ == "__main__":
    if "ipykernel" in sys.modules:   # Colab / Jupyter
        main(["--csv", "anomaly_trace.csv", "--model", "backdoor_hpc_detector.joblib"])
    else:
        main()
