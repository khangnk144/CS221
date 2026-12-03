"""Download pinned HF model files into plain local folders.

Usage: python download_models.py --config CONFIG --out OUT_DIR [--only REPO_ID ...]
Each file lands at OUT_DIR/<repo_id>/<file>; written to <file>.part then renamed;
files already present with the right size and sha256 are skipped (resumable).
"""
import argparse
import hashlib
import json
import logging
import os
import urllib.request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("download_models")
HUB = "https://huggingface.co"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ok(path, spec):
    return (os.path.isfile(path) and os.path.getsize(path) == spec["bytes"]
            and sha256(path) == spec["sha256"])


def fetch(repo, revision, spec, out_dir):
    path = os.path.join(out_dir, repo, spec["name"])
    if ok(path, spec):
        log.info("skip (verified) %s/%s", repo, spec["name"])
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = f"{HUB}/{repo}/resolve/{revision}/{spec['name']}"
    log.info("get %s (%d bytes)", url, spec["bytes"])
    urllib.request.urlretrieve(url, path + ".part")
    os.replace(path + ".part", path)
    if not ok(path, spec):
        raise RuntimeError(f"size/sha256 mismatch for {path} (expected {spec['sha256']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    models = json.load(open(a.config))["models"]
    for repo, m in models.items():
        if a.only and repo not in a.only:
            continue
        for spec in m["files"]:
            fetch(repo, m["revision"], spec, a.out)
        with open(os.path.join(a.out, repo, "REVISION"), "w") as f:
            f.write(m["revision"] + "\n")
    log.info("all requested models verified in %s", a.out)


if __name__ == "__main__":
    main()
