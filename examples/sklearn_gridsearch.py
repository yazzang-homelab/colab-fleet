#!/usr/bin/env python3
"""Embarrassingly-parallel hyperparameter sweep — the canonical colab-fleet use case.

Trains a RandomForest across a parameter grid in parallel (joblib) on a built-in dataset,
then writes the leaderboard + best params to /content/result.json. No local data needed.

Run it (managed flow, because it has deps + outputs):

  gpu_submit(".../examples/sklearn_gridsearch.py", accel="cpu",
             deps="scikit-learn joblib",
             args="--folds 5",
             outputs="/content/result.json", timeout=1200)

Swap in your own X, y and estimator and you have a real offloaded sweep. The win on free Colab
is the clean RAM headroom + isolation from your dev box, not raw core count (free CPU ~= 2 vCPU).
"""
import argparse
import json
import time

from joblib import Parallel, delayed
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


def evaluate(params: dict, X, y, folds: int) -> dict:
    clf = RandomForestClassifier(random_state=0, n_jobs=1, **params)
    scores = cross_val_score(clf, X, y, cv=folds, scoring="roc_auc")
    return {"params": params, "auc_mean": float(scores.mean()), "auc_std": float(scores.std())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=-1, help="-1 = all cores")
    a = ap.parse_args()

    X, y = load_breast_cancer(return_X_y=True)
    grid = [
        {"n_estimators": n, "max_depth": d}
        for n in (100, 200, 400, 800)
        for d in (None, 4, 8, 16)
    ]
    print(f"[sweep] {len(grid)} candidates × {a.folds}-fold CV, jobs={a.jobs}", flush=True)

    t0 = time.time()
    results = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(evaluate)(p, X, y, a.folds) for p in grid
    )
    results.sort(key=lambda r: r["auc_mean"], reverse=True)
    elapsed = round(time.time() - t0, 1)

    out = {
        "n_candidates": len(grid),
        "folds": a.folds,
        "elapsed_secs": elapsed,
        "best": results[0],
        "leaderboard": results[:10],
    }
    with open("/content/result.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[sweep] done in {elapsed}s — best AUC={results[0]['auc_mean']:.4f} "
          f"{results[0]['params']}  -> wrote /content/result.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
