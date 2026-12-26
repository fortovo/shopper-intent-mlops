"""Fetch the original Kaggle CSV and check its exact version."""
import hashlib
import io
import os
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "imakash3011/online-shoppers-purchasing-intention-dataset")
SHA = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"


def fetch():
    archive = os.getenv("KAGGLE_ARCHIVE")
    if archive:
        source = Path(archive)
    else:
        with urlopen(URL, timeout=60) as response:
            source = io.BytesIO(response.read())
    with ZipFile(source) as bundle:
        data = bundle.read("online_shoppers_intention.csv")
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected Kaggle version. Check the source before updating SHA.")
    Path("shoppers.csv").write_bytes(data)


if __name__ == "__main__":
    fetch()
