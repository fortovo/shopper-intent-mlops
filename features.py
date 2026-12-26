"""Feature contract, train-only preprocessing and resampling."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

COUNTS = ["Administrative", "Informational", "ProductRelated"]
DURATIONS = [name + "_Duration" for name in COUNTS]
RATES = ["BounceRates", "ExitRates", "SpecialDay"]
CODES = ["OperatingSystems", "Browser", "Region", "TrafficType"]
CATEGORIES = CODES + ["Month", "VisitorType", "Weekend"]
NUMERIC = COUNTS + DURATIONS + RATES
FEATURES = NUMERIC + CATEGORIES
TARGET = "Revenue"


def preprocessor():
    numeric = make_pipeline(SimpleImputer(strategy="median"),
                            FunctionTransformer(np.log1p), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORIES)])


def augment(frame, ratio, jitter, seed):
    """Random minority oversampling with small multiplicative duration noise."""
    rng = np.random.default_rng(seed)
    buyers = frame[frame[TARGET] == 1]
    n = max(0, round((len(frame)-len(buyers))*ratio) - len(buyers))
    extra = buyers.sample(n=n, replace=True, random_state=seed).copy()
    extra[DURATIONS] = extra[DURATIONS] * rng.uniform(1-jitter, 1+jitter, (n, 3))
    return pd.concat([frame, extra], ignore_index=True)
