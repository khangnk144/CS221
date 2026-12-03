"""D11: tải 4 bộ tiếng Anh mới từ HF Hub ở revision ghim (config D11_data.json), ghi provenance.

    python download_new_en.py --config ../configs/D11_data.json

Mỗi file: tải về <file>.tmp-<pid> rồi đổi tên; ghi <file>.provenance.json (url, bytes, sha256, số dòng, cột, giờ UTC).
Chạy lại: file + provenance đã có và sha256 khớp thì bỏ qua. Cần pandas + pyarrow (env cs221-diffcse).
"""
import argparse
import json
import logging
import os
import urllib.request

import pandas as pd

import provenance

logger = logging.getLogger("download_new_en")


def read_table(path):
    """Đọc .jsonl.gz, .jsonl hoặc .parquet thành DataFrame (eval_new_datasets.py cũng dùng hàm này)."""
    if path.endswith(".jsonl.gz"):
        return pd.read_json(path, lines=True, compression="gzip")
    if path.endswith(".jsonl"):  # ViSTS (D12, configs/D12_vists_data.json)
        # precise_float: bộ parse mặc định đọc lệch 1 ulp (2.647 -> 2.6470000000000002), phá thế hòa của điểm gold
        return pd.read_json(path, lines=True, precise_float=True)
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    raise ValueError("Không biết đọc định dạng file %s" % path)


def local_path(dest_root, key, entry):
    return os.path.join(dest_root, key, entry["revision"], os.path.basename(entry["file"]))


def fetch(key, entry, url, path):
    meta_path = path + ".provenance.json"
    if os.path.isfile(path) and os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("sha256") == provenance.sha256(path) and old.get("url") == url:
            logger.info("Bỏ qua %s: %s đã có, sha256 khớp provenance", key, path)
            return old
        logger.warning("%s: file hoặc url khác provenance cũ (%s); tải lại", key, meta_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = "%s.tmp-%d" % (path, os.getpid())
    logger.info("Tải %s -> %s", url, path)
    urllib.request.urlretrieve(url, temporary)
    os.replace(temporary, path)
    table = read_table(path)
    meta = dict(key=key, repo=entry["repo"], revision=entry["revision"], file=entry["file"], url=url,
                path=path, bytes=os.path.getsize(path), sha256=provenance.sha256(path), rows=len(table),
                columns=list(table.columns), license=entry["license"], utc_time=provenance.utc_now())
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(temporary, meta_path)
    return meta


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    options = parser.parse_args()
    with open(options.config, encoding="utf-8") as f:
        config = json.load(f)
    for key, entry in config["datasets"].items():
        url = config["url_template"].format(**entry)
        meta = fetch(key, entry, url, local_path(config["dest_root"], key, entry))
        logger.info("%s: %d dòng, cột %s, %d bytes, sha256 %s", key, meta["rows"], meta["columns"],
                    meta["bytes"], meta["sha256"])


if __name__ == "__main__":
    main()
