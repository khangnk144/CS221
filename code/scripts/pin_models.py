"""Pin new HF models into models.json: resolve the current commit of each repo, download the files
transformers 4.2.1 needs (pytorch_model.bin, config, tokenizer files) and record size + sha256.

Usage: python pin_models.py --config CONFIG --out OUT_DIR REPO_ID [REPO_ID ...]
Repos already in CONFIG are left untouched. Files are fetched with download_models.fetch (resumable,
atomic). CONFIG is rewritten atomically after each repo, so an interrupted run keeps finished pins.
"""
import argparse
import hashlib
import json
import logging
import os
import urllib.request

from download_models import HUB, fetch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pin_models")
WANTED = ["config.json", "pytorch_model.bin", "vocab.txt", "vocab.json", "merges.txt",
          "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def api(repo):
    with urllib.request.urlopen(f"{HUB}/api/models/{repo}/revision/main?blobs=true") as r:
        return json.load(r)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def pin(repo, out_dir):
    info = api(repo)
    revision = info["sha"]
    files = {s["rfilename"]: s for s in info["siblings"]}
    if "pytorch_model.bin" not in files:
        raise RuntimeError(f"{repo}@{revision} has no pytorch_model.bin (transformers 4.2.1 cannot load "
                           f"safetensors); files: {sorted(files)}")
    specs = []
    for name in WANTED:
        if name not in files:
            continue
        s = files[name]
        size = s.get("lfs", {}).get("size", s.get("size"))
        lfs_sha = s.get("lfs", {}).get("sha256")
        path = os.path.join(out_dir, repo, name)
        # Unknown sha256 for small non-LFS files: download first, then record what we got.
        spec = {"name": name, "bytes": size, "sha256": lfs_sha}
        if lfs_sha is None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            urllib.request.urlretrieve(f"{HUB}/{repo}/resolve/{revision}/{name}", path + ".part")
            os.replace(path + ".part", path)
            spec["bytes"], spec["sha256"] = os.path.getsize(path), sha256(path)
        else:
            fetch(repo, revision, spec, out_dir)
        specs.append(spec)
    with open(os.path.join(out_dir, repo, "REVISION"), "w") as f:
        f.write(revision + "\n")
    log.info("pinned %s @ %s: %s", repo, revision, [s["name"] for s in specs])
    return {"revision": revision, "files": specs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("repos", nargs="+")
    a = ap.parse_args()
    for repo in a.repos:
        cfg = json.load(open(a.config))
        if repo in cfg["models"]:
            log.info("skip %s (already pinned)", repo)
            continue
        cfg["models"][repo] = pin(repo, a.out)
        tmp = a.config + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cfg, f, indent=1)
        os.replace(tmp, a.config)


if __name__ == "__main__":
    main()
