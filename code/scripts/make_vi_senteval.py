"""D12: SentEval data copy for Vietnamese training (not run) whose STS-B files are the Vietnamese STS-B (dev = checkpoint selection).

    python make_vi_senteval.py --config ../configs/D12_vi_senteval.json

1. download the pinned TSV (temp name + rename; skipped when present with matching provenance sha256);
2. copy <senteval_src> to <out_dir>/downstream.tmp, write Vietnamese sts-{train,dev,test}.csv in SentEval's
   STSBenchmark format (genre, file, year, sid, score, sentence1, sentence2; tab separated; no header; score kept
   verbatim), NFC + whitespace collapse of the sentences, check that STSBenchmarkEval.loadFile's parsing reads
   back exactly the written rows, then rename to <out_dir>/downstream and write <out_dir>/provenance.json.
Existing <out_dir>/downstream with provenance.json -> nothing done. Standard library only.
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
import logging
import os
import shutil
import unicodedata
import urllib.request

logger = logging.getLogger("make_vi_senteval")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def write_json(path, payload):
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def fetch(src):
    path, meta_path = src["dest"], src["dest"] + ".provenance.json"
    if os.path.isfile(path) and os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            if json.load(f).get("sha256") == sha256(path):
                logger.info("source present: %s", path)
                return
        logger.warning("%s differs from %s; downloading again", path, meta_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.tmp-%d" % (path, os.getpid())
    logger.info("download %s -> %s", src["url"], path)
    urllib.request.urlretrieve(src["url"], tmp)
    os.replace(tmp, path)
    write_json(meta_path, dict(src, bytes=os.path.getsize(path), sha256=sha256(path), utc_time=utc_now()))


def clean(sentence):
    return " ".join(unicodedata.normalize("NFC", sentence).split())


def read_back(path):
    """Same parsing as SentEval STSBenchmarkEval.loadFile (strip, split on tab, columns 4/5/6)."""
    rows = []
    with io.open(path, "r", encoding="utf-8") as f:
        for line in f:
            text = line.strip().split("\t")
            rows.append((" ".join(text[5].split()), " ".join(text[6].split()), float(text[4])))
    return rows


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    options = parser.parse_args()
    os.umask(0)
    with open(options.config, encoding="utf-8") as f:
        cfg = json.load(f)
    src = cfg["source"]
    final = os.path.join(cfg["out_dir"], "downstream")
    prov_path = os.path.join(cfg["out_dir"], "provenance.json")
    if os.path.isdir(final) and os.path.isfile(prov_path):
        logger.info("nothing to do: %s and %s exist", final, prov_path)
        return
    if os.path.exists(final):
        raise RuntimeError("%s exists without %s; inspect by hand (not removed automatically)" % (final, prov_path))
    fetch(src)
    with open(src["dest"], encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader)
        if header != src["columns"]:
            raise ValueError("unexpected header %s (expected %s)" % (header, src["columns"]))
        table = [dict(zip(header, r)) for r in reader]
    bad = [r for r in table if len(r) != len(header)]
    if bad:
        raise ValueError("%d rows with a wrong number of columns, e.g. %s" % (len(bad), bad[0]))

    tmp = final + ".tmp"
    if os.path.exists(tmp):
        logger.warning("removing unfinished %s from an interrupted run", tmp)
        shutil.rmtree(tmp)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    shutil.copytree(cfg["senteval_src"], tmp)
    stsb = os.path.join(tmp, "STS", "STSBenchmark")
    stats = {}
    for split, name in cfg["splits"].items():
        rows = [r for r in table if r["split"] == split]
        if len(rows) != cfg["expected_rows"][split]:
            raise ValueError("split %s: %d rows, expected %d" % (split, len(rows), cfg["expected_rows"][split]))
        changed_nfc = sum(1 for r in rows for k in ("sentence1", "sentence2")
                          if unicodedata.normalize("NFC", r[k]) != r[k])
        out_rows = []
        for r in rows:
            s1, s2 = clean(r["sentence1"]), clean(r["sentence2"])
            if not s1 or not s2:
                raise ValueError("split %s sid %s: empty sentence after cleaning" % (split, r["sid"]))
            float(r["score"])
            out_rows.append([r["genre"], r["dataset"], r["year"], r["sid"], r["score"], s1, s2])
        path = os.path.join(stsb, name)
        os.chmod(path, 0o666)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("".join("\t".join(c) + "\n" for c in out_rows))
        back = read_back(path)
        expect = [(r[5], r[6], float(r[4])) for r in out_rows]
        if back != expect:
            raise ValueError("%s: SentEval-style read-back differs from the written rows" % path)
        stats[split] = dict(file=os.path.join(final, "STS", "STSBenchmark", name), rows=len(out_rows),
                            sentences_changed_by_nfc=changed_nfc, sha256=sha256(path))
        logger.info("%s: %d rows -> %s (NFC changed %d sentences)", split, len(out_rows), name, changed_nfc)
    with open(os.path.join(stsb, "README_vi.txt"), "w", encoding="utf-8") as f:
        f.write("sts-{train,dev,test}.csv in this folder are the Vietnamese STS-B (%s @ %s), written by "
                "make_vi_senteval.py (%s). LICENSE.txt/readme.txt are the original English STS-B files.\n"
                % (src["repo"], src["revision"], utc_now()))
    os.replace(tmp, final)
    os.system("chmod -R a+rwX %s" % final)
    write_json(prov_path, dict(config=os.path.abspath(options.config), config_contents=cfg,
                               source_sha256=sha256(src["dest"]), senteval_src=cfg["senteval_src"],
                               task_path_for_train_py=cfg["out_dir"], splits=stats, utc_time=utc_now()))
    logger.info("done: %s (train.py --senteval_data_dir %s)", final, cfg["out_dir"])


if __name__ == "__main__":
    main()
