import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from features import CATEGORIES, CODES, COUNTS, DURATIONS, FEATURES, RATES, TARGET


def prepare():
    params = yaml.safe_load(Path("params.yaml").read_text())
    df = pd.read_csv("shoppers.csv")
    if set(df) != set(FEATURES + [TARGET, "PageValues"]):
        raise ValueError("Unexpected columns")
    stats = df.describe(include="all").T
    stats["dtype"] = df.dtypes
    stats["missing"] = df.isna().sum()
    stats.to_csv("statistics.csv")
    summary = dict(rows=len(df), missing=int(df.isna().sum().sum()),
                   duplicates=int(df.duplicated().sum()), buyers=int(df[TARGET].sum()))
    df = df.drop_duplicates().dropna(subset=[TARGET]).drop(columns="PageValues")
    if not df[TARGET].isin([True, False]).all():
        raise ValueError("Invalid labels")
    df[TARGET] = df[TARGET].astype(int)
    df["Weekend"] = df["Weekend"].astype(int)
    for c in COUNTS + DURATIONS + CODES + RATES:
        invalid = df[c] < (1 if c in CODES else 0)
        if c in RATES:
            invalid |= df[c] > 1
        if invalid.any():
            raise ValueError(f"{c}: {invalid.sum()} invalid values")
    # Identical feature vectors across splits would compromise the holdout.
    if df.duplicated(FEATURES).any():
        raise ValueError("Repeated feature rows: use grouped splitting")
    train, test = train_test_split(df, test_size=params["test_fraction"],
                                   random_state=params["seed"], stratify=df[TARGET])
    Path("split").mkdir(exist_ok=True)
    for name, part in [("train", train), ("test", test)]:
        part.to_csv(f"split/{name}.csv", index=False)
        summary[name] = dict(rows=len(part), buyers=int(part[TARGET].sum()))
    summary["levels"] = {c: train[c].value_counts().to_dict() for c in CATEGORIES}
    Path("profile.json").write_text(json.dumps(summary, indent=2))
    print({k: v for k, v in summary.items() if k != "levels"})


if __name__ == "__main__":
    prepare()
