#!/usr/bin/env python3
"""Train on YOUR local CSV uploaded to Colab — demonstrates the inputs= (upload) flow.

The CSV is uploaded by colab-fleet to /content/<basename>; pass its remote path via --csv.
Last column is treated as the target.

  gpu_submit(".../examples/train_on_csv.py", accel="cpu",
             deps="scikit-learn pandas joblib",
             inputs="/path/to/your/data.csv",      # uploaded to /content/data.csv
             args="--csv /content/data.csv",
             outputs="/content/model.pkl,/content/metrics.json", timeout=1800)

Keep a single uploaded file under ~80MB (the colab upload API 500s on larger files) — subset or
compress first if needed.
"""
import argparse
import json

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="remote CSV path, e.g. /content/data.csv")
    ap.add_argument("--test-size", type=float, default=0.2)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    X, y = df.iloc[:, :-1].values, df.iloc[:, -1].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=a.test_size, random_state=0)

    clf = GradientBoostingClassifier(random_state=0)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    metrics = {"n_rows": int(len(df)), "n_features": int(X.shape[1]),
               "accuracy": float(accuracy_score(yte, pred))}
    try:
        metrics["roc_auc"] = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    except Exception:
        pass

    joblib.dump(clf, "/content/model.pkl")
    with open("/content/metrics.json", "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[train] {metrics}  -> wrote /content/model.pkl, /content/metrics.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
