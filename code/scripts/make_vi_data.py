"""D12: Vietnamese Wikipedia dump -> 1,000,000 training sentences (one per line), like wiki1m_for_simcse.txt.

    <env cs221-vidata>/bin/python make_vi_data.py --config ../configs/D12_vi_data.json

Stages (each resumable; outputs are written under a temporary name and renamed; a finished stage is skipped):
  0. check the dump: size + sha1 against the config (sha1 cached in <work_dir>/dump_check.json).
  1. wikiextractor 3.0.6 (--json --no-templates) -> <work_dir>/extracted/ (DONE marker inside; an unfinished
     extracted.tmp/ from an interrupted run is removed and redone, wikiextractor itself is not resumable).
  2. per extracted file, in parallel: article -> paragraphs (wikiextractor lines) -> Unicode NFC + whitespace
     collapse -> sentence split (config "split") -> filters (config "filters") -> <work_dir>/sentences/<file>.txt
     + .stats.json (one per input file; existing ones are kept).
  3. exact dedupe over all shards in sorted order (first occurrence kept) -> <work_dir>/candidates.txt + stats.
  4. random sample of n_sentences (random.Random(seed).sample over candidate indices, written in candidate order)
     -> out_file, <out_file>.provenance.json (same keys as gpu_queue.train_file_provenance + generation info),
     <out_file>.stats.json, <out_file>.samples<n_show>.txt (n_show lines drawn with the same seed).
Only the standard library is used (wikiextractor runs as a subprocess with config["wikiextractor_python"]).
"""
import argparse
import collections
import datetime
import glob
import hashlib
import json
import logging
import multiprocessing
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import unicodedata

logger = logging.getLogger("make_vi_data")
CFG = None  # set in each worker by init_worker


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def file_hash(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def code_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.check_output(["git", "-C", here, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", here, "status", "--porcelain", "--untracked-files=no"],
                                        text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        logger.exception("cannot read the git commit of %s; provenance records commit = null", here)
        return dict(commit=None, dirty=None)
    return dict(commit=commit, dirty=bool(dirty))


# ---------------- stage 0 / 1 ----------------
def check_dump(cfg):
    dump, work = cfg["dump"], cfg["work_dir"]
    path = dump["path"]
    if not os.path.isfile(path):
        raise FileNotFoundError("dump missing: %s (download it first, see external/_download/README.md)" % path)
    size = os.path.getsize(path)
    if size != dump["bytes"]:
        raise ValueError("dump %s has %d bytes, config says %d" % (path, size, dump["bytes"]))
    cache = os.path.join(work, "dump_check.json")
    if os.path.isfile(cache):
        with open(cache) as f:
            old = json.load(f)
        if old.get("bytes") == size and old.get("mtime") == os.path.getmtime(path) and old.get("sha1") == dump["sha1"]:
            logger.info("dump already checked (%s): sha1 %s", cache, dump["sha1"])
            return
    sha1 = file_hash(path, "sha1")
    if sha1 != dump["sha1"]:
        raise ValueError("dump %s sha1 %s != config %s" % (path, sha1, dump["sha1"]))
    write_json(cache, dict(path=path, bytes=size, mtime=os.path.getmtime(path), sha1=sha1,
                           sha256=file_hash(path, "sha256"), checked_utc=utc_now()))
    logger.info("dump OK: %s, %d bytes, sha1 %s", path, size, sha1)


def extract(cfg):
    work = cfg["work_dir"]
    final, tmp = os.path.join(work, "extracted"), os.path.join(work, "extracted.tmp")
    if os.path.isfile(os.path.join(final, "DONE")):
        logger.info("stage 1 skipped: %s/DONE exists", final)
        return final
    if os.path.exists(final):
        raise RuntimeError("%s exists without DONE; inspect it by hand (not removed automatically)" % final)
    if os.path.exists(tmp):
        logger.warning("removing unfinished wikiextractor output %s from an interrupted run; extracting again", tmp)
        shutil.rmtree(tmp)
    cmd = [cfg["wikiextractor_python"], "-m", "wikiextractor.WikiExtractor"] + cfg["wikiextractor_args"] + \
          ["-o", tmp, cfg["dump"]["path"]]
    log_path = os.path.join(work, "wikiextractor.log")
    logger.info("stage 1: %s (log %s)", " ".join(cmd), log_path)
    start = utc_now()
    with open(log_path, "a") as log:
        log.write("### %s %s\n" % (start, " ".join(cmd)))
        log.flush()
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    if rc != 0:
        raise RuntimeError("wikiextractor exited %d, see %s (partial output left in %s)" % (rc, log_path, tmp))
    files = sorted(glob.glob(os.path.join(tmp, "*", "wiki_*")))
    write_json(os.path.join(tmp, "DONE"), dict(cmd=cmd, start_utc=start, end_utc=utc_now(), n_files=len(files)))
    os.replace(tmp, final)
    logger.info("stage 1 done: %d files in %s", len(files), final)
    return final


# ---------------- stage 2: split + filter ----------------
def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def split_sentences(paragraph, cfg):
    """Rule-based splitter (config 'split'); returns the list of sentences of one paragraph."""
    closers = cfg["filters"]["trailing_closers"]
    openers = cfg["filters"]["openers"]
    abbreviations = set(cfg["split"]["abbreviations"])
    pattern = re.compile(r"[.!?…]+[%s]*\s+" % re.escape(closers))
    sentences, start = [], 0
    for m in pattern.finditer(paragraph):
        rest = paragraph[m.end():].lstrip(openers)
        if not rest or not (rest[0].isupper() or rest[0].isdigit()):
            continue
        before = paragraph[start:m.end()].split()
        last = before[-1] if before else ""
        word = last.rstrip(closers)
        if word in abbreviations or (len(word) == 2 and word[0].isalpha() and word[1] == "."):
            continue
        sentences.append(paragraph[start:m.end()].strip())
        start = m.end()
    tail = paragraph[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def reject_reason(s, cfg):
    """None if the sentence passes every filter, else the name of the first failed filter."""
    f = cfg["filters"]
    tokens = s.split()
    if not f["min_chars"] <= len(s) <= f["max_chars"]:
        return "chars"
    if not f["min_tokens"] <= len(tokens) <= f["max_tokens"]:
        return "tokens"
    if any(c in s for c in f["reject_chars"]) or any(x in s for x in f["reject_substrings"]):
        return "markup"
    if s.rstrip(f["trailing_closers"])[-1:] not in f["end_chars"]:
        return "no_final_punct"
    first = s.lstrip(f["openers"])[:1]
    if not (first.isupper() or first.isdigit()):
        return "bad_start"
    if s.count("(") != s.count(")") or s.count("\"") % 2 or s.count("“") != s.count("”"):
        return "unbalanced"
    letters = sum(c.isalpha() for c in s)
    if letters < f["min_letter_ratio"] * sum(not c.isspace() for c in s):
        return "letter_ratio"
    vi = sum(1 for t in tokens if any(c.isalpha() and ord(c) > 127 for c in t))
    if vi < f["min_vi_token_ratio"] * len(tokens):
        return "not_vietnamese"
    return None


def init_worker(cfg):
    global CFG
    CFG = cfg


def process_file(args):
    src, out = args
    if os.path.isfile(out) and os.path.isfile(out + ".stats.json"):
        with open(out + ".stats.json") as f:
            return json.load(f)
    cfg = CFG
    stats = collections.Counter()
    kept = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            stats["articles"] += 1
            if any(x in doc["title"] for x in cfg["skip_title_substrings"]):
                stats["articles_skipped_title"] += 1
                continue
            if not doc["text"].strip():
                stats["articles_empty"] += 1
                continue
            for paragraph in doc["text"].split("\n"):
                paragraph = normalize(paragraph)
                if not paragraph:
                    continue
                stats["paragraphs"] += 1
                for s in split_sentences(paragraph, cfg):
                    stats["sentences_split"] += 1
                    why = reject_reason(s, cfg)
                    if why:
                        stats["reject_" + why] += 1
                    else:
                        kept.append(s)
    stats["sentences_kept"] = len(kept)
    tmp = "%s.tmp-%d" % (out, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("".join(s + "\n" for s in kept))
    os.replace(tmp, out)
    result = dict(src=src, **stats)
    write_json(out + ".stats.json", result)
    return result


def split_all(cfg, extracted):
    out_dir = os.path.join(cfg["work_dir"], "sentences")
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(extracted, "*", "wiki_*")))
    jobs = [(src, os.path.join(out_dir, "%s_%s.txt" % (os.path.basename(os.path.dirname(src)), os.path.basename(src))))
            for src in files]
    logger.info("stage 2: %d extracted files -> %s (%d workers)", len(jobs), out_dir, cfg["workers"])
    with multiprocessing.Pool(cfg["workers"], initializer=init_worker, initargs=(cfg,)) as pool:
        results = pool.map(process_file, jobs, chunksize=1)
    total = collections.Counter()
    for r in results:
        total.update({k: v for k, v in r.items() if k != "src"})
    logger.info("stage 2 done: %s", dict(total))
    return [out for _, out in jobs], dict(total)


# ---------------- stage 3 / 4 ----------------
def dedupe(cfg, shard_files, split_stats):
    final = os.path.join(cfg["work_dir"], "candidates.txt")
    if os.path.isfile(final) and os.path.isfile(final + ".stats.json"):
        logger.info("stage 3 skipped: %s exists", final)
        with open(final + ".stats.json") as f:
            return final, json.load(f)
    seen, n_in, n_out = set(), 0, 0
    tmp = "%s.tmp-%d" % (final, os.getpid())
    with open(tmp, "w", encoding="utf-8") as out:
        for path in shard_files:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    n_in += 1
                    if line in seen:
                        continue
                    seen.add(line)
                    out.write(line)
                    n_out += 1
    os.replace(tmp, final)
    stats = dict(split_stats, sentences_before_dedupe=n_in, candidates_after_dedupe=n_out,
                 duplicates_removed=n_in - n_out, sha256=file_hash(final, "sha256"), utc=utc_now())
    write_json(final + ".stats.json", stats)
    logger.info("stage 3 done: %d -> %d unique candidate sentences (%s)", n_in, n_out, final)
    return final, stats


def rows_like_datasets(path):
    """Row count exactly as gpu_queue.train_file_provenance / datasets 1.2.1 text loader count them."""
    rows = 0
    with open(path, encoding="utf-8") as f:
        while True:
            batch = f.read(10 << 20)
            if not batch:
                break
            batch += f.readline()
            rows += len(batch.splitlines())
    return rows


def sample(cfg, candidates, cand_stats, args_config):
    out = cfg["out_file"]
    prov_path = out + ".provenance.json"
    if os.path.isfile(out) and os.path.isfile(prov_path):
        logger.info("stage 4 skipped: %s and %s exist", out, prov_path)
        return
    with open(candidates, encoding="utf-8") as f:
        lines = f.readlines()
    n = cfg["n_sentences"]
    if len(lines) < n:
        raise ValueError("only %d candidates < n_sentences %d" % (len(lines), n))
    rng = random.Random(cfg["seed"])
    picked = sorted(rng.sample(range(len(lines)), n))
    chosen = [lines[i] for i in picked]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = "%s.tmp-%d" % (out, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(chosen)
    rows = rows_like_datasets(tmp)
    if rows != n:
        raise ValueError("%s: %d rows as counted by the datasets loader != %d (a line holds a splitlines() break?)"
                         % (tmp, rows, n))
    os.replace(tmp, out)
    show = random.Random(cfg["seed"]).sample(chosen, cfg["n_show"])
    show_path = "%s.samples%d.txt" % (out[:-len(".txt")], cfg["n_show"])
    with open(show_path + ".tmp", "w", encoding="utf-8") as f:
        f.writelines(show)
    os.replace(show_path + ".tmp", show_path)
    chars = [len(s.rstrip("\n")) for s in chosen]
    tokens = [len(s.split()) for s in chosen]

    def describe(v):
        q = statistics.quantiles(v, n=100)
        return dict(min=min(v), p1=q[0], p5=q[4], p25=q[24], median=statistics.median(v), p75=q[74], p95=q[94],
                    p99=q[98], max=max(v), mean=statistics.mean(v))
    stats = dict(cand_stats, n_sentences=n, seed=cfg["seed"], chars=describe(chars), whitespace_tokens=describe(tokens),
                 samples_file=show_path)
    write_json(out[:-len(".txt")] + ".stats.json", stats)
    prov = dict(path=out, sha256=file_hash(out, "sha256"), rows_splitlines=rows, bytes=os.path.getsize(out),
                measured_utc=utc_now(), generator=dict(script=os.path.abspath(__file__), code=code_commit(),
                                                      config=os.path.abspath(args_config), config_contents=cfg,
                                                      candidates=candidates,
                                                      candidates_sha256=cand_stats["sha256"], python=sys.executable))
    write_json(prov_path, prov)
    logger.info("stage 4 done: %s (%d rows, sha256 %s); stats %s; samples %s", out, rows, prov["sha256"],
                out[:-len(".txt")] + ".stats.json", show_path)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(name)s: %(message)s")
    logging.Formatter.converter = __import__("time").gmtime
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    options = parser.parse_args()
    os.umask(0)
    with open(options.config, encoding="utf-8") as f:
        cfg = json.load(f)
    os.makedirs(cfg["work_dir"], exist_ok=True)
    check_dump(cfg)
    extracted = extract(cfg)
    shard_files, split_stats = split_all(cfg, extracted)
    candidates, cand_stats = dedupe(cfg, shard_files, split_stats)
    sample(cfg, candidates, cand_stats, options.config)


if __name__ == "__main__":
    main()
