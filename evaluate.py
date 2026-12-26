"""Single holdout evaluation for the frozen pipeline and threshold."""
import json
from pathlib import Path
import joblib
import mlflow
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from features import FEATURES, TARGET
from train import tracking


def evaluate():
    bundle = joblib.load("build/model.joblib")
    test = pd.read_csv("split/test.csv")
    y = test[TARGET]
    scores = bundle["model"].predict_proba(test[FEATURES])[:, 1]
    pred = scores >= bundle["best"]["threshold"]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    metrics = dict(f1=f1_score(y, pred), accuracy=accuracy_score(y, pred),
                   precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred),
                   roc_auc=roc_auc_score(y, scores), average_precision=average_precision_score(y, scores),
                   tn=tn, fp=fp, fn=fn, tp=tp, baseline_accuracy=1-y.mean(), baseline_f1=0)
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    tracking()
    with mlflow.start_run(run_name="holdout-" + bundle["version"]):
        mlflow.log_params({"version":bundle["version"], **{k:v for k,v in bundle["best"].items()
                           if not k.startswith(("cv_", "fold_"))}})
        mlflow.log_metrics(metrics)
        for file in ["params.yaml", "experiments.csv", "metrics.json", "profile.json",
                     "statistics.csv", "build/model.joblib"]:
            mlflow.log_artifact(file)
    print(bundle["version"], metrics)


if __name__ == "__main__":
    evaluate()
