"""Generate reproducible demonstration traffic against a local API."""
import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

from features import FEATURES


def call(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request("http://127.0.0.1:8000/" + path, data=body,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=15) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drift", action="store_true")
    args = parser.parse_args()
    print(call("health"))
    print(call("predict", json.loads(Path("example.json").read_text())))
    try:
        call("predict", {})
    except HTTPError as exc:
        assert exc.code == 422
    else:
        raise AssertionError("Expected HTTP 422")
    if args.drift:
        rows = pd.read_csv("split/train.csv")[FEATURES].sample(1500, random_state=30)
        rows["Weekend"] = rows["Weekend"].astype(bool)
        for i, row in enumerate(rows.to_dict("records")):
            if i >= 500:
                row.update(Administrative=80, Informational=60, ProductRelated=1400,
                           ProductRelated_Duration=100000)
            call("predict", row)
        assert call("monitor")["investigate"]
    print(call("monitor"))


if __name__ == "__main__":
    main()
