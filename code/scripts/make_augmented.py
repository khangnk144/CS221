"""C00: static augmented CSVs for SimCSE with additional positives/negatives (DiffCSE paper Appendix B / Table 15), full 1M budget.

    python make_augmented.py --config ../configs/C00_aug.json [--stages augment,assemble,check]
    python make_augmented.py --config ../configs/C00_aug.json --max-rows 1000 --output-dir <smoke dir>

Rows = datasets 1.2.1 text-loader rows of the input file (utf-8 text, str.splitlines). Each row is tokenised with
the training tokenizer and cut to max_seq_length like train.py; the cut window is augmented once (fixed seed):
  mlm    : upstream collator masking (Bernoulli p on non-special tokens, 80% [MASK] / 10% random id / 10% kept),
           then generator argmax at every position (as diffcse/models.py does for x'').
  insert : k = stochastic_round(ratio * n) [MASK] tokens at k uniformly chosen positions of the n + k long
           sequence, filled by generator argmax at those positions only.
  delete : k = stochastic_round(ratio * n) wordpieces deleted at uniformly chosen positions (no generator).
  (n = wordpieces in the cut window; stochastic rounding makes E[k] = ratio * n exactly, also for short rows.)
Augmented wordpieces are merged back to text (" ".join, " ##" removed). Outputs per type: pos CSV (orig, aug) and
neg CSV (orig, orig, aug), header row, csv.writer quoting.

Resumable: per (type, chunk) a .jsonl written to a temp name and renamed, then a .done.json marker; finished chunks
and existing CSVs are skipped. manifest.json / checks.json / SHA256SUMS / examples.* are rewritten by the check stage.
"""
import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import shutil
import socket
import sys
import tempfile
import time

import numpy as np
import torch
from pandas._libs.parsers import STR_NA_VALUES  # strings pandas.read_csv (datasets 1.2.1 csv loader) turns into None

import provenance

logger = logging.getLogger("make_augmented")
TYPES = ("mlm", "insert", "delete")
TYPE_CODE = {"mlm": 0, "insert": 1, "delete": 2}
# Config keys that change the generated data; chunk markers store their hash so a resume never mixes settings.
DATA_KEYS = ("input_sha256", "input_rows", "tokenizer", "generator", "max_seq_length", "seed", "chunk_rows",
             "generator_batch_size", "mlm", "insert_ratio", "delete_ratio")  # mlm draws are per batch shape


def data_hash(cfg):
    return hashlib.sha256(json.dumps({k: cfg[k] for k in DATA_KEYS}, sort_keys=True).encode()).hexdigest()


def atomic_json(path, obj):
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def read_rows(path):
    """Same rows as datasets 1.2.1 'text' loader: open(..., encoding='utf-8') then str.splitlines()."""
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


def detok(tokenizer, ids):
    """WordPiece merge: join with spaces, glue '##' pieces to the previous piece; a leading '##' is dropped."""
    text = " ".join(tokenizer.convert_ids_to_tokens(ids)).replace(" ##", "").strip()
    return text[2:] if text.startswith("##") else text


def stochastic_round(x, rng):
    """floor(x) or floor(x) + 1 with P(+1) = frac(x), so E = x."""
    return int(np.floor(x + rng.random()))


def generator_argmax(generator, batch_ids, device, pad_id):
    """batch_ids: list of id lists (with [CLS]/[SEP]). Returns padded argmax predictions (numpy)."""
    lens = np.array([len(x) for x in batch_ids])
    ids = np.full((len(batch_ids), lens.max()), pad_id, dtype=np.int64)
    for i, x in enumerate(batch_ids):
        ids[i, :len(x)] = x
    attention = (np.arange(lens.max())[None, :] < lens[:, None]).astype(np.int64)
    with torch.no_grad():
        logits = generator(input_ids=torch.from_numpy(ids).to(device),
                           attention_mask=torch.from_numpy(attention).to(device))[0]
    return logits.argmax(-1).cpu().numpy()


def augment_mlm(contents, rng, tok, generator, cfg, device):
    """Upstream OurDataCollatorWithPadding.mask_tokens + models.py `generator(...).argmax(-1)` on the cut window."""
    p, p_mask, p_rand = cfg["mlm"]["probability"], cfg["mlm"]["mask_prob"], cfg["mlm"]["random_prob_of_rest"]
    out = []
    bs = cfg["generator_batch_size"]
    for start in range(0, len(contents), bs):
        batch = contents[start:start + bs]
        lens = np.array([len(c) + 2 for c in batch])
        shape = (len(batch), lens.max())
        pos = np.arange(shape[1])[None, :]
        eligible = (pos > 0) & (pos < lens[:, None] - 1)  # not [CLS], [SEP] or padding
        selected = (rng.random(shape) < p) & eligible
        to_mask = (rng.random(shape) < p_mask) & selected
        to_random = (rng.random(shape) < p_rand) & selected & ~to_mask
        random_ids = rng.integers(0, len(tok), size=shape)
        inputs = []
        for i, c in enumerate(batch):
            x = np.array([tok.cls_token_id] + c + [tok.sep_token_id], dtype=np.int64)
            x[to_mask[i, :len(x)]] = tok.mask_token_id
            x[to_random[i, :len(x)]] = random_ids[i, :len(x)][to_random[i, :len(x)]]
            inputs.append(x.tolist())
        pred = generator_argmax(generator, inputs, device, tok.pad_token_id)
        for i, c in enumerate(batch):
            new = pred[i, 1:lens[i] - 1].tolist()
            positions = (np.nonzero(selected[i])[0] - 1).tolist()
            n_changed = int(sum(a != b for a, b in zip(new, c)))
            out.append((new, positions, n_changed))
    return out


def augment_insert(contents, rng, tok, generator, cfg, device):
    plans = []
    for c in contents:
        n = len(c)
        k = stochastic_round(cfg["insert_ratio"] * n, rng)
        inserted = np.sort(rng.choice(n + k, size=k, replace=False)) if k else np.zeros(0, dtype=np.int64)
        seq = np.full(n + k, tok.mask_token_id, dtype=np.int64)
        keep = np.ones(n + k, dtype=bool)
        keep[inserted] = False
        seq[keep] = c
        plans.append((seq, inserted))
    todo = [i for i, (_, ins) in enumerate(plans) if len(ins)]
    bs = cfg["generator_batch_size"]
    for start in range(0, len(todo), bs):
        rows = todo[start:start + bs]
        inputs = [[tok.cls_token_id] + plans[r][0].tolist() + [tok.sep_token_id] for r in rows]
        pred = generator_argmax(generator, inputs, device, tok.pad_token_id)
        for i, r in enumerate(rows):
            seq, inserted = plans[r]
            seq[inserted] = pred[i, inserted + 1]  # +1 for [CLS]
    return [(seq.tolist(), inserted.tolist(), len(inserted)) for seq, inserted in plans]


def augment_delete(contents, rng, cfg):
    out = []
    for c in contents:
        n = len(c)
        k = min(stochastic_round(cfg["delete_ratio"] * n, rng), max(0, n - 1))  # never delete the whole row
        deleted = np.sort(rng.choice(n, size=k, replace=False)) if k else np.zeros(0, dtype=np.int64)
        drop = set(deleted.tolist())
        out.append(([t for j, t in enumerate(c) if j not in drop], deleted.tolist(), len(deleted)))
    return out


def chunk_paths(out_dir, aug_type, idx):
    base = os.path.join(out_dir, "work", aug_type, "chunk_%05d" % idx)
    return base + ".jsonl", base + ".done.json"


def run_augment(cfg, rows, out_dir, tok, generator, device_info):
    n_rows, chunk_rows, max_content = len(rows), cfg["chunk_rows"], cfg["max_seq_length"] - 2
    n_chunks = (n_rows + chunk_rows - 1) // chunk_rows
    dhash = data_hash(cfg)
    for aug_type in TYPES:
        os.makedirs(os.path.join(out_dir, "work", aug_type), exist_ok=True)
        device = cfg["device"][aug_type]
        for idx in range(n_chunks):
            data_path, done_path = chunk_paths(out_dir, aug_type, idx)
            lo, hi = idx * chunk_rows, min(n_rows, (idx + 1) * chunk_rows)
            if os.path.isfile(done_path):
                with open(done_path, encoding="utf-8") as f:
                    done = json.load(f)
                if done["data_hash"] != dhash or done["rows"] != hi - lo:
                    raise RuntimeError("%s was made with other settings (data_hash/rows differ); refusing to mix. "
                                       "Use a new output_dir." % done_path)
                logger.info("skip %s chunk %d/%d (done)", aug_type, idx + 1, n_chunks)
                continue
            t0 = time.time()
            full = tok(rows[lo:hi], add_special_tokens=False, truncation=False)["input_ids"]
            contents = [x[:max_content] for x in full]
            rng = np.random.default_rng([cfg["seed"], TYPE_CODE[aug_type], idx])
            if aug_type == "mlm":
                results = augment_mlm(contents, rng, tok, generator, cfg, device)
            elif aug_type == "insert":
                results = augment_insert(contents, rng, tok, generator, cfg, device)
            else:
                results = augment_delete(contents, rng, cfg)
            special = set(tok.all_special_ids)
            stats = dict(rows=hi - lo, content_tokens=0, chosen=0, changed=0, truncated_rows=0,
                         rows_without_edit=0, empty_aug_rows=0, special_tokens_in_aug=0)
            tmp = "%s.tmp-%d" % (data_path, os.getpid())
            with open(tmp, "w", encoding="utf-8") as f:
                for x, c, (new, positions, n_changed) in zip(full, contents, results):
                    text = detok(tok, new)
                    stats["content_tokens"] += len(c)
                    stats["chosen"] += len(positions)
                    stats["changed"] += n_changed
                    if aug_type == "mlm":  # generator argmax runs at every position, as in models.py
                        chosen = set(positions)
                        stats["changed_unchosen"] = stats.get("changed_unchosen", 0) + sum(
                            a != b for j, (a, b) in enumerate(zip(new, c)) if j not in chosen)
                    stats["truncated_rows"] += len(x) > max_content
                    stats["rows_without_edit"] += len(positions) == 0
                    stats["empty_aug_rows"] += text == ""
                    stats["special_tokens_in_aug"] += sum(t in special for t in new)
                    f.write(json.dumps([text, len(c), positions, n_changed, new], ensure_ascii=False) + "\n")
            os.replace(tmp, data_path)
            atomic_json(done_path, dict(type=aug_type, chunk=idx, row_lo=lo, row_hi=hi, rows=hi - lo,
                                        data_hash=dhash, seconds=round(time.time() - t0, 1), stats=stats,
                                        device=device, device_info=device_info, host=socket.gethostname(),
                                        utc_time=provenance.utc_now()))
            logger.info("%s chunk %d/%d rows %d-%d: %.1fs, chosen/content = %.4f", aug_type, idx + 1, n_chunks,
                        lo, hi, time.time() - t0, stats["chosen"] / max(1, stats["content_tokens"]))


def load_chunks(out_dir, aug_type, n_rows, chunk_rows):
    """Returns (records, per-chunk markers) for one type; raises if any chunk is missing."""
    records, markers = [], []
    for idx in range((n_rows + chunk_rows - 1) // chunk_rows):
        data_path, done_path = chunk_paths(out_dir, aug_type, idx)
        if not os.path.isfile(done_path):
            raise RuntimeError("chunk marker %s missing; run the augment stage first" % done_path)
        with open(done_path, encoding="utf-8") as f:
            markers.append(json.load(f))
        with open(data_path, encoding="utf-8") as f:
            chunk = [json.loads(line) for line in f]
        if len(chunk) != markers[-1]["rows"]:
            raise RuntimeError("%s has %d lines, marker says %d" % (data_path, len(chunk), markers[-1]["rows"]))
        records.extend(chunk)
    return records, markers


def csv_path(out_dir, role, aug_type, cfg):
    return os.path.join(out_dir, "wiki1m_%s_%s%d.csv" % (role, aug_type, round(100 * ratio_of(cfg, aug_type))))


def ratio_of(cfg, aug_type):
    return cfg["mlm"]["probability"] if aug_type == "mlm" else cfg["%s_ratio" % aug_type]


def run_assemble(cfg, rows, out_dir):
    for aug_type in TYPES:
        paths = {role: csv_path(out_dir, role, aug_type, cfg) for role in ("pos", "neg")}
        if all(os.path.isfile(p) for p in paths.values()):
            logger.info("skip assembling %s: %s exist", aug_type, sorted(paths.values()))
            continue
        records, _ = load_chunks(out_dir, aug_type, len(rows), cfg["chunk_rows"])
        for role, path in paths.items():
            if os.path.isfile(path):
                logger.info("skip %s (exists)", path)
                continue
            tmp = "%s.tmp-%d" % (path, os.getpid())
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(cfg["csv_columns"][role])
                for orig, rec in zip(rows, records):
                    writer.writerow([orig, rec[0]] if role == "pos" else [orig, orig, rec[0]])
            os.replace(tmp, path)
            logger.info("wrote %s", path)


def verify_csv(path, rows, records, role, columns):
    """Reads the CSV back with csv.reader: header, row count, original and augmented columns."""
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        n = 0
        for n, row in enumerate(reader, 1):
            expected = [rows[n - 1], records[n - 1][0]] if role == "pos" else \
                [rows[n - 1], rows[n - 1], records[n - 1][0]]
            if row != expected:
                raise RuntimeError("%s data row %d differs from the source rows" % (path, n))
    if header != columns or n != len(rows):
        raise RuntimeError("%s: header %s / %d data rows, expected %s / %d" % (path, header, n, columns, len(rows)))
    return n


def load_like_train(path, n_expected, columns, tok, cfg, cache_dir):
    """datasets 1.2.1 load_dataset('csv') with the call of train.py, then train.py's column / tokenise logic."""
    import datasets
    ds = datasets.load_dataset("csv", data_files={"train": path}, cache_dir=cache_dir,
                               delimiter="\t" if "tsv" in path else ",")["train"]
    names = ds.column_names
    if names != columns or ds.num_rows != n_expected:
        raise RuntimeError("load_dataset(%s): columns %s rows %d, expected %s rows %d"
                           % (path, names, ds.num_rows, columns, n_expected))
    nulls = {c: sum(v is None for v in ds[c]) for c in names}
    head = ds[:cfg["check"]["load_rows"]]
    sentences = sum((head[c] for c in names), [])
    feats = tok([s if s is not None else " " for s in sentences], max_length=cfg["max_seq_length"], truncation=True)
    k = cfg["check"]["load_rows"]
    per_example = [[len(feats["input_ids"][i + j * k]) for j in range(len(names))] for i in range(k)]
    return dict(num_rows=ds.num_rows, column_names=names, none_values=nulls,
                first_rows={c: head[c] for c in names}, first_rows_token_lengths=per_example)


def run_check(cfg, rows, out_dir, tok):
    chk = cfg["check"]
    sample = np.sort(np.random.default_rng(chk["seed"]).choice(len(rows), size=min(chk["n_sentences"], len(rows)),
                                                               replace=False))
    na_strings = set(STR_NA_VALUES)
    report = dict(sample_rows=dict(n=len(sample), seed=chk["seed"]), types={}, files=[],
                  input_rows_parsed_as_none_by_pandas=sum(r in na_strings for r in rows))
    examples_md = ["# C00 augmentation examples (%d per type)" % chk["n_examples"], "",
                   "Rows from the fixed 1,000-row check sample that have at least one edit. `orig` = the training "
                   "window (first %d wordpieces) merged back to text; `aug` = text written to the CSV. Edited "
                   "wordpieces: mlm `{old->new}` (chosen positions; `{x->x}` = chosen but unchanged), insert "
                   "`[+new]`, delete `[-old]`." % (cfg["max_seq_length"] - 2), ""]
    examples_json = {}
    cache_root = tempfile.mkdtemp(prefix="lc", dir=out_dir)
    try:
        for aug_type in TYPES:
            records, markers = load_chunks(out_dir, aug_type, len(rows), cfg["chunk_rows"])
            full = {k: sum(m["stats"][k] for m in markers) for k in markers[0]["stats"]}
            chosen = sum(len(records[r][2]) for r in sample)
            content = sum(records[r][1] for r in sample)
            ratio = chosen / content
            enc = tok([records[r][0] for r in sample], add_special_tokens=False)["input_ids"]
            roundtrip = sum(enc[i] == records[r][4] for i, r in enumerate(sample))
            t = dict(sample_chosen=chosen, sample_content_tokens=content, sample_ratio=round(ratio, 4),
                     pass_11_19=chk["ratio_min"] <= ratio <= chk["ratio_max"],
                     sample_roundtrip_identical=roundtrip,
                     full_data=full, full_ratio=round(full["chosen"] / full["content_tokens"], 4),
                     aug_rows_parsed_as_none_by_pandas=sum(rec[0] in na_strings for rec in records))
            if aug_type == "mlm":
                t["sample_changed_ratio"] = round(sum(records[r][3] for r in sample) / content, 4)
                t["full_changed_ratio"] = round(full["changed"] / full["content_tokens"], 4)
            report["types"][aug_type] = t
            logger.info("check %s: sample chosen/content = %d/%d = %.4f (pass=%s), round-trip identical %d/%d",
                        aug_type, chosen, content, ratio, t["pass_11_19"], roundtrip, len(sample))
            examples_md += ["## %s" % aug_type, ""]
            examples_json[aug_type] = []
            for r in [r for r in sample if records[r][2]][:chk["n_examples"]]:
                orig_ids = tok(rows[r], add_special_tokens=False)["input_ids"][:cfg["max_seq_length"] - 2]
                text, _, positions, _, new = records[r]
                marked = mark_edits(tok, aug_type, orig_ids, new, positions)
                examples_json[aug_type].append(dict(row=int(r), orig=detok(tok, orig_ids), aug=text,
                                                    positions=positions, marked=marked))
                examples_md += ["- row %d" % r, "  - orig: %s" % detok(tok, orig_ids), "  - aug:  %s" % text,
                                "  - edits: %s" % marked]
            examples_md.append("")
            for role in ("pos", "neg"):
                path = csv_path(out_dir, role, aug_type, cfg)
                columns = cfg["csv_columns"][role]
                n = verify_csv(path, rows, records, role, columns)
                loaded = load_like_train(path, n, columns, tok, cfg, cache_root)  # datasets lock names embed this path
                report["files"].append(dict(type=aug_type, role=role, path=path, bytes=os.path.getsize(path),
                                            data_rows=n, sha256=provenance.sha256(path), load_dataset=loaded))
                logger.info("verified %s: %d data rows, load_dataset None values %s", path, n, loaded["none_values"])
    finally:
        shutil.rmtree(cache_root)
    with open(os.path.join(out_dir, "examples.md.tmp"), "w", encoding="utf-8") as f:
        f.write("\n".join(examples_md) + "\n")
    os.replace(os.path.join(out_dir, "examples.md.tmp"), os.path.join(out_dir, "examples.md"))
    atomic_json(os.path.join(out_dir, "examples.json"), examples_json)
    return report


def mark_edits(tok, aug_type, orig_ids, new_ids, positions):
    o, n = tok.convert_ids_to_tokens(orig_ids), tok.convert_ids_to_tokens(new_ids)
    if aug_type == "mlm":
        chosen = set(positions)
        return " ".join("{%s->%s}" % (o[j], n[j]) if j in chosen else n[j] for j in range(len(n)))
    if aug_type == "insert":
        inserted = set(positions)
        return " ".join("[+%s]" % n[j] if j in inserted else n[j] for j in range(len(n)))
    deleted = set(positions)
    return " ".join("[-%s]" % o[j] if j in deleted else o[j] for j in range(len(o)))


def read_revision(model_dir):
    with open(os.path.join(model_dir, "REVISION"), encoding="utf-8") as f:
        return f.read().strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stages", default="augment,assemble,check")
    parser.add_argument("--max-rows", type=int, default=None, help="smoke test: first N rows only")
    parser.add_argument("--output-dir", default=None, help="override output_dir (required with --max-rows)")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    if args.max_rows is not None and args.output_dir is None:
        parser.error("--max-rows needs --output-dir so a smoke run never writes into the real output_dir")
    out_dir = args.output_dir or cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(out_dir,
                                                                                            "make_augmented.log"))])
    stages = args.stages.split(",")
    t_start = time.time()
    logger.info("config %s, output %s, stages %s, max_rows %s", args.config, out_dir, stages, args.max_rows)

    input_sha = provenance.sha256(cfg["input_file"])
    if input_sha != cfg["input_sha256"]:
        raise RuntimeError("input %s sha256 %s != config %s" % (cfg["input_file"], input_sha, cfg["input_sha256"]))
    rows = read_rows(cfg["input_file"])
    if len(rows) != cfg["input_rows"]:
        raise RuntimeError("input has %d splitlines rows, config says %d" % (len(rows), cfg["input_rows"]))
    if args.max_rows is not None:
        rows = rows[:args.max_rows]
        logger.warning("SMOKE: only the first %d rows are used", len(rows))

    from transformers import AutoModelForMaskedLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])  # train.py: AutoTokenizer, use_fast=True by default
    generator, gpu = None, None
    if "augment" in stages:
        devices = {d for t, d in cfg["device"].items() if t != "delete"}
        if len(devices) != 1:
            raise ValueError("mlm and insert must use the same device, got %s" % cfg["device"])
        device = devices.pop()
        generator = AutoModelForMaskedLM.from_pretrained(cfg["generator"]).to(device).eval()
        if device.startswith("cuda"):
            gpu = dict(cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                       cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"), name=torch.cuda.get_device_name(0))
        logger.info("generator %s on %s (%s), fp32", cfg["generator"], device, gpu)
        run_augment(cfg, rows, out_dir, tok, generator, gpu)
        if device.startswith("cuda"):
            gpu["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    if "assemble" in stages:
        run_assemble(cfg, rows, out_dir)
    if "check" in stages:
        report = run_check(cfg, rows, out_dir, tok)
        import datasets
        import transformers
        manifest = dict(run_id=cfg["run_id"], script=os.path.abspath(__file__), config=os.path.abspath(args.config),
                        config_copy=cfg, data_hash=data_hash(cfg), code=provenance.code_commit(),
                        utc_time=provenance.utc_now(), host=socket.gethostname(), gpu_this_run=gpu,
                        env=dict(python=sys.executable, python_version=platform.python_version(),
                                 torch=torch.__version__, transformers=transformers.__version__,
                                 datasets=datasets.__version__, numpy=np.__version__),
                        models={k: dict(path=cfg[k], revision=read_revision(cfg[k])) for k in ("tokenizer", "generator")},
                        input=dict(path=cfg["input_file"], sha256=input_sha, rows_splitlines=cfg["input_rows"],
                                   rows_used=len(rows)),
                        files=[{k: f[k] for k in ("type", "role", "path", "bytes", "data_rows", "sha256")}
                               for f in report["files"]],
                        seconds_this_run=round(time.time() - t_start, 1))
        atomic_json(os.path.join(out_dir, "checks.json"), report)
        atomic_json(os.path.join(out_dir, "manifest.json"), manifest)
        with open(os.path.join(out_dir, "SHA256SUMS.tmp"), "w", encoding="utf-8") as f:
            f.writelines("%s  %s\n" % (x["sha256"], os.path.basename(x["path"])) for x in manifest["files"])
        os.replace(os.path.join(out_dir, "SHA256SUMS.tmp"), os.path.join(out_dir, "SHA256SUMS"))
        failed = [t for t, v in report["types"].items() if not v["pass_11_19"]]
        if failed:
            logger.error("11-19%% check FAILED for %s", failed)
        logger.info("manifest %s", os.path.join(out_dir, "manifest.json"))
    logger.info("done in %.1fs", time.time() - t_start)


if __name__ == "__main__":
    main()
