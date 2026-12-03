"""Retrieve the original public snapshot or validate a local copy."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

MANIFEST = Path(__file__).with_name("data_sha256.json")
URL = "https://www.kaggle.com/api/v1/datasets/download/rohanrao/formula-1-world-championship-1950-2020"


def prepare(directory, archive=None):
    directory = Path(directory)
    hashes = json.loads(MANIFEST.read_text())
    def matches(path, digest):
        return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest
    if all(matches(directory / name, sha) for name, sha in hashes.items()):
        return
    if archive:
        payload = Path(archive).read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=120) as reply:
            payload = reply.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        files = {n: bundle.read(n) for n in hashes}
    if any(hashlib.sha256(v).hexdigest() != hashes[n] for n, v in files.items()):
        raise ValueError("The snapshot differs from Milestone 1. Supply the original formula1_dataset.zip with --zip.")
    directory.mkdir(exist_ok=True, parents=True)
    for name, body in files.items():
        (directory / name).write_bytes(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="data")
    parser.add_argument("--zip")
    args = parser.parse_args()
    prepare(args.dir, args.zip)
    print("Verified all 11 source tables.")
