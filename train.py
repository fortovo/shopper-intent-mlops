"""Model and threshold selection. This stage never opens the test set."""
import hashlib
import json
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from features import FEATURES, NUMERIC, TARGET, augment, preprocessor
from monitoring import reference


def tracking():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("shopper-intent")


def classifier(config, seed):
    family, options = config["family"], {k:v for k,v in config.items() if k != "family"}
    if family == "logistic":
        return LogisticRegression(max_iter=800, random_state=seed, **options)
    if family == "forest":
        return RandomForestClassifier(n_jobs=2, random_state=seed, **options)
    if family == "boosting":
        return HistGradientBoostingClassifier(learning_rate=.07, l2_regularization=1,
                    early_stopping=False, random_state=seed, **options)
    raise ValueError(family)


def fit(data, config, params, seed):
    # Estimate medians, scales and categories on original training rows only.
    prep = preprocessor().fit(data[FEATURES])
    sampled = augment(data, params["sampling_ratio"], params["jitter"], seed)
    model = classifier(config, seed)
    model.fit(prep.transform(sampled[FEATURES]), sampled[TARGET])
    return Pipeline([("features", prep), ("classifier", model)])


def select(data, params, config):
    kfold = StratifiedKFold(params["folds"], shuffle=True, random_state=params["seed"])
    scores, aps = [], []
    for i, (tr, val) in enumerate(kfold.split(data, data[TARGET])):
        model = fit(data.iloc[tr], config, params, params["seed"] + i)
        y = data.iloc[val][TARGET]
        p = model.predict_proba(data.iloc[val][FEATURES])[:, 1]
        scores.append([f1_score(y, p >= t) for t in params["thresholds"]])
        aps.append(average_precision_score(y, p))
    idx = np.argmax(np.mean(scores, axis=0))
    folds = np.array(scores)[:, idx]
    return dict(threshold=params["thresholds"][idx], cv_f1=float(folds.mean()),
                cv_std=float(folds.std()), cv_ap=float(np.mean(aps)),
                **{f"fold_{k+1}":float(f) for k,f in enumerate(folds)})


def train():
    params = yaml.safe_load(Path("params.yaml").read_text())
    data = pd.read_csv("split/train.csv")
    tracking()
    results = []
    digest = hashlib.sha256(Path("split/train.csv").read_bytes()).hexdigest()
    for i, config in enumerate(params["candidates"]):
        with mlflow.start_run(run_name=f"{i+1}-{config['family']}"):
            mlflow.log_params({**config, "train_sha": digest, **{k:v for k,v in params.items()
                              if k != "candidates"}})
            metrics = select(data, params, config)
            mlflow.log_metrics(metrics)
            results.append(dict(candidate=i+1, **config, **metrics))
            print(config, metrics["threshold"], metrics["cv_f1"], flush=True)
    pd.DataFrame(results).to_csv("experiments.csv", index=False)
    best = max(results, key=lambda x:x["cv_f1"])
    model = fit(data, params["candidates"][best["candidate"]-1], params, params["seed"])
    version = hashlib.sha256((digest + json.dumps(best, sort_keys=True)).encode()
                             + Path("params.yaml").read_bytes()
                             + Path("features.py").read_bytes()
                             + Path("train.py").read_bytes()).hexdigest()[:12]
    Path("build").mkdir(exist_ok=True)
    joblib.dump(dict(model=model, version=version, best=best,
                     reference=reference(data[NUMERIC].to_numpy())),
                "build/model.joblib", compress=3)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        train()
