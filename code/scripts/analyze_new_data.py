"""ANA-new-data: where/why DiffCSE vs SimCSE differ on the new datasets (D11 English, D12 ViSTS), read-only.

    python analyze_new_data.py --config ../configs/analysis_new_data.json

Uses only saved per-pair cosines (results/<model>.<dataset>.cos.npy) + gold labels loaded with the SAME loader
as the eval runs (eval_new_datasets.load_dataset), so pair order matches; before any analysis every cell is
checked: data sha256 = the one in the result JSON, n pairs equal, metric recomputed from cos.npy + gold equals
the saved value (|diff| <= verify_tolerance), and the bootstrap CI recomputed with the eval seed equals the
saved CI. Any mismatch stops the run (numbers would be wrong). Missing cells are logged and skipped.
No encoding, no GPU; tokenizers only (CPU). Metrics x100 (Spearman, AP, ROC-AUC); cosines are raw.

Analyses (one JSON each in out_dir, summary.md built from those JSONs):
  ana1_paired_bootstrap.json  DiffCSE - SimCSE per dataset, paired bootstrap (same resampled pairs for both)
  ana2_length.json            STS22 by token-length bucket of the longer text; STS-B test short/long (median)
  ana3_paws.json              PAWS: cosine by label, AP, ROC-AUC, chance AP, token-Jaccard by label
  ana4_overlap_stsb.json      STS-B test by token-Jaccard bin: Spearman per bin, paired diffs, bin x gold counts
  ana5_tokenizers.json        Vietnamese vs English with bert-base-uncased / roberta-base / mBERT tokenizers
  failure_cases.json          worst DiffCSE pairs, DiffCSE-vs-SimCSE contrast pairs, shared top-k errors, heuristic tags
Resumable: an analysis JSON whose key (sha256 of config + this script) matches is not recomputed.
"""
import argparse
import collections
import json
import logging
import os
import re
import socket
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

import eval_new_datasets as end
import provenance

logger = logging.getLogger("analyze_new_data")
WORD = re.compile(r"\w+")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def percentile_ci(values, ci):
    alpha = (1.0 - ci) / 2.0
    return float(np.percentile(values, 100 * alpha)), float(np.percentile(values, 100 * (1 - alpha)))


def bootstrap_reps(kind, cosines, gold, settings):
    """Metric of every model in `cosines` on the same resampled pairs (same RandomState sequence as
    eval_new_datasets.bootstrap, so a single model's CI reproduces the saved one)."""
    rng = np.random.RandomState(settings["seed"])
    n = len(gold)
    reps = {name: [] for name in cosines}
    for _ in range(settings["resamples"]):
        idx = rng.randint(0, n, n)
        for name, cos in cosines.items():
            reps[name].append(end.metric(kind, cos[idx], gold[idx]))
    return {name: np.array(v) for name, v in reps.items()}


def diff_stats(point_diff, reps_diff, settings, where):
    nan = int(np.isnan(reps_diff).sum())
    if nan:
        logger.warning("%s: %d/%d bootstrap replicates are NaN -> CI not reported (null)", where, nan, len(reps_diff))
        return dict(diff=point_diff, ci_low=None, ci_high=None, excludes_zero=None, frac_reps_diff_le_0=None,
                    nan_reps=nan)
    low, high = percentile_ci(reps_diff, settings["ci"])
    return dict(diff=point_diff, ci_low=low, ci_high=high, excludes_zero=bool(low > 0 or high < 0),
                frac_reps_diff_le_0=float((reps_diff <= 0).mean()), nan_reps=0)


# ----------------------------------------------------------------------------------------------------------------
# Loading + verification
# ----------------------------------------------------------------------------------------------------------------
class Cells:
    """Datasets (texts, gold) and saved cosines of every (model alias, dataset) cell, verified."""

    def __init__(self, config):
        self.config = config
        self.data = {}      # dataset -> dict(s1, s2, gold, info, kind, lang)
        self.cos = {}       # (alias, dataset) -> np.array
        self.result = {}    # (alias, dataset) -> dict(path, value, ci_low, ci_high, model)
        self.verification = []
        self.missing = []
        model_paths = {}
        for lang in ("en", "vi"):
            eval_cfg = load_json(config[lang]["eval_config"])
            data_cfg = load_json(eval_cfg["data_config"])
            for ds in config[lang]["datasets"]:
                spec = eval_cfg["datasets"][ds]
                s1, s2, gold, info = end.load_dataset(ds, spec, data_cfg)
                self.data[ds] = dict(s1=s1, s2=s2, gold=gold, info=info, kind=spec["kind"], lang=lang)
                for alias, m in config["models"].items():
                    prefix = m.get(lang)
                    if not prefix:
                        logger.info("No %s results configured for %s; %s skipped for this model", lang, alias, ds)
                        continue
                    json_path, cos_path = prefix + "." + ds + ".json", prefix + "." + ds + ".cos.npy"
                    if not (os.path.isfile(json_path) and os.path.isfile(cos_path)):
                        logger.warning("MISSING cell %s x %s (%s / %s): skipped in every analysis", alias, ds,
                                       json_path, cos_path)
                        self.missing.append(dict(model=alias, dataset=ds, json=json_path, cos=cos_path))
                        continue
                    r = load_json(json_path)
                    cos = np.load(cos_path)
                    self._verify(alias, ds, r, cos, gold, info, spec["kind"], json_path, cos_path)
                    model_paths.setdefault(alias, set()).add(r["key"]["model"])
                    self.cos[(alias, ds)] = cos
                    self.result[(alias, ds)] = dict(path=json_path, value=r["value"], ci_low=r["ci_low"],
                                                    ci_high=r["ci_high"], model=r["key"]["model"])
        for alias, paths in model_paths.items():
            if len(paths) != 1:
                raise ValueError("Alias %s points at different checkpoints across result files: %s" % (alias, paths))
        logger.info("Loaded and verified %d cells (%d missing)", len(self.cos), len(self.missing))

    def _verify(self, alias, ds, r, cos, gold, info, kind, json_path, cos_path):
        problems = []
        if r["key"]["data"]["sha256"] != info["sha256"]:
            problems.append("data sha256 %s != %s" % (r["key"]["data"]["sha256"], info["sha256"]))
        if not (len(cos) == len(gold) == r["n_pairs"]):
            problems.append("n pairs cos %d gold %d json %d" % (len(cos), len(gold), r["n_pairs"]))
        if r["kind"] != kind:
            problems.append("kind %s != %s" % (r["kind"], kind))
        if problems:
            raise ValueError("%s x %s (%s): %s" % (alias, ds, json_path, "; ".join(problems)))
        value = end.metric(kind, cos, gold)
        diff = value - r["value"]
        if abs(diff) > self.config["verify_tolerance"]:
            raise ValueError("%s x %s: metric from cos.npy + gold = %.8f, JSON says %.8f -> pair order/data mismatch"
                             % (alias, ds, value, r["value"]))
        self.verification.append(dict(model=alias, dataset=ds, json=json_path, cos=cos_path,
                                      cos_sha256=provenance.sha256(cos_path), json_sha256=provenance.sha256(json_path),
                                      model_path=r["key"]["model"], saved_value=r["value"], recomputed=value,
                                      diff=diff, saved_ci=[r["ci_low"], r["ci_high"]]))

    def has(self, alias, ds):
        return (alias, ds) in self.cos

    def check_ci(self, alias, ds, reps):
        """The single-model bootstrap with the eval seed must reproduce the saved CI."""
        low, high = percentile_ci(reps, self.config["bootstrap"]["ci"])
        saved = self.result[(alias, ds)]
        if not (np.isclose(low, saved["ci_low"]) and np.isclose(high, saved["ci_high"])):
            raise ValueError("%s x %s: recomputed CI [%.4f, %.4f] != saved [%.4f, %.4f] -> resampling mismatch"
                             % (alias, ds, low, high, saved["ci_low"], saved["ci_high"]))
        for row in self.verification:
            if row["model"] == alias and row["dataset"] == ds:
                row["ci_recomputed"] = [low, high]


def available(cells, aliases, ds, what):
    out = [a for a in aliases if cells.has(a, ds)]
    for a in aliases:
        if a not in out:
            logger.warning("%s: %s x %s missing -> left out", what, a, ds)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Analysis 1: paired bootstrap DiffCSE - SimCSE per dataset
# ----------------------------------------------------------------------------------------------------------------
def ana1(cells, config):
    settings = config["bootstrap"]
    rows = []
    vi_reps = collections.defaultdict(dict)   # pair -> dataset -> (reps_s, reps_d)
    all_ds = config["en"]["datasets"] + config["vi"]["datasets"]
    for ds in all_ds:
        d = cells.data[ds]
        for pair in config["pairs"]:
            s, df = pair["simcse"], pair["diffcse"]
            if not (cells.has(s, ds) and cells.has(df, ds)):
                logger.warning("ana1: %s x %s skipped (missing %s)", pair["name"], ds,
                               [a for a in (s, df) if not cells.has(a, ds)])
                continue
            reps = bootstrap_reps(d["kind"], {s: cells.cos[(s, ds)], df: cells.cos[(df, ds)]}, d["gold"], settings)
            cells.check_ci(s, ds, reps[s])
            cells.check_ci(df, ds, reps[df])
            vs, vd = cells.result[(s, ds)]["value"], cells.result[(df, ds)]["value"]
            row = dict(pair=pair["name"], simcse=s, diffcse=df, dataset=ds, lang=d["lang"], kind=d["kind"],
                       n_pairs=len(d["gold"]), simcse_value=vs, diffcse_value=vd,
                       sources=dict(simcse=cells.result[(s, ds)]["path"], diffcse=cells.result[(df, ds)]["path"]))
            row.update(diff_stats(vd - vs, reps[df] - reps[s], settings, "ana1 %s x %s" % (pair["name"], ds)))
            rows.append(row)
            if d["lang"] == "vi":
                vi_reps[pair["name"]][ds] = (vs, vd, reps[s], reps[df])
            logger.info("ana1 %-15s %-24s D-S = %+.2f [%s, %s]", pair["name"], ds, row["diff"],
                        row["ci_low"], row["ci_high"])
    avg = config["vi"]["avg_name"]
    for pair in config["pairs"]:
        got = vi_reps.get(pair["name"], {})
        if set(got) != set(config["vi"]["datasets"]):
            logger.warning("ana1: %s x %s skipped: sets missing %s", pair["name"], avg,
                           sorted(set(config["vi"]["datasets"]) - set(got)))
            continue
        sets = config["vi"]["datasets"]
        vs = float(np.mean([got[x][0] for x in sets]))
        vd = float(np.mean([got[x][1] for x in sets]))
        reps_diff = np.mean([got[x][3] - got[x][2] for x in sets], axis=0)
        row = dict(pair=pair["name"], simcse=pair["simcse"], diffcse=pair["diffcse"], dataset=avg, lang="vi",
                   kind="sts", n_pairs=int(sum(len(cells.data[x]["gold"]) for x in sets)), simcse_value=vs,
                   diffcse_value=vd, ci_method="each set resampled independently (eval seed), diff of the 7-set means",
                   sources=dict(simcse=[cells.result[(pair["simcse"], x)]["path"] for x in sets],
                                diffcse=[cells.result[(pair["diffcse"], x)]["path"] for x in sets]))
        row.update(diff_stats(vd - vs, reps_diff, settings, "ana1 %s x %s" % (pair["name"], avg)))
        rows.append(row)
        logger.info("ana1 %-15s %-24s D-S = %+.2f [%.2f, %.2f]", pair["name"], avg, row["diff"], row["ci_low"],
                    row["ci_high"])
    return dict(definition="diff = DiffCSE - SimCSE (x100: Spearman for STS sets, AP for PAWS); 95%% percentile "
                           "CI of the diff over %d paired bootstrap resamples (seed %d; same resampled pairs for both "
                           "models). frac_reps_diff_le_0 = share of replicates with diff <= 0 (one-sided bootstrap "
                           "proportion, not a corrected p-value; %d comparisons, no multiplicity correction)."
                           % (settings["resamples"], settings["seed"], len(rows)),
                rows=rows)


# ----------------------------------------------------------------------------------------------------------------
# Analysis 2: length
# ----------------------------------------------------------------------------------------------------------------
def token_lengths(tokenizer, texts):
    unique = sorted(set(texts))
    lengths = {s: len(tokenizer(s, truncation=False)["input_ids"]) for s in unique}
    return np.array([lengths[s] for s in texts])


def bucket_stats(cells, config, ds, mask_by_bucket, models, extra):
    settings = config["bootstrap"]
    d = cells.data[ds]
    out = []
    for name, mask in mask_by_bucket:
        n = int(mask.sum())
        row = dict(bucket=name, n_pairs=n, gold_mean=float(d["gold"][mask].mean()) if n else None, spearman={},
                   pair_diffs=[])
        row.update(extra(mask))
        if n < config["min_bucket_pairs"]:
            logger.warning("%s bucket %s: only %d pairs (< %d) -> no Spearman", ds, name, n, config["min_bucket_pairs"])
            out.append(row)
            continue
        for a in models:
            row["spearman"][a] = 100.0 * spearmanr(cells.cos[(a, ds)][mask], d["gold"][mask]).correlation
        for pair in config["pairs"]:
            s, df = pair["simcse"], pair["diffcse"]
            if s not in models or df not in models:
                continue
            reps = bootstrap_reps("sts", {s: cells.cos[(s, ds)][mask], df: cells.cos[(df, ds)][mask]},
                                  d["gold"][mask], settings)
            stats = dict(pair=pair["name"])
            stats.update(diff_stats(row["spearman"][df] - row["spearman"][s], reps[df] - reps[s], settings,
                                    "%s bucket %s %s" % (ds, name, pair["name"])))
            row["pair_diffs"].append(stats)
        out.append(row)
    return out


def ana2(cells, config):
    from transformers import AutoTokenizer
    cfg = config["length"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    result = dict(definition=cfg["_doc"], tokenizer=cfg["tokenizer"], tokenizer_class=type(tokenizer).__name__,
                  train_max_seq_length=cfg["train_max_seq_length"])
    for key, ds in (("sts22", cfg["sts22_dataset"]), ("stsb", cfg["stsb_dataset"])):
        d = cells.data[ds]
        models = available(cells, cfg["models"], ds, "ana2")
        l1, l2 = token_lengths(tokenizer, d["s1"]), token_lengths(tokenizer, d["s2"])
        longer = np.maximum(l1, l2)
        all_sents = np.concatenate([l1, l2])
        dist = dict(longer_min=int(longer.min()), longer_median=float(np.median(longer)), longer_max=int(longer.max()),
                    pairs_longer_le_train_max=int((longer <= cfg["train_max_seq_length"]).sum()),
                    pairs_any_side_over_512=int((longer > 512).sum()),
                    sentences_over_512=int((all_sents > 512).sum()), n_sentence_slots=int(len(all_sents)))
        if key == "sts22":
            edges = cfg["sts22_edges"]
            buckets, low = [], 0
            for e in edges:
                buckets.append(("%d-%d" % (low + 1, e), (longer > low) & (longer <= e)))
                low = e
            buckets.append((">%d (truncated)" % edges[-1], longer > edges[-1]))
        else:
            med = float(np.median(longer))
            buckets = [("short (<= %g)" % med, longer <= med), ("long (> %g)" % med, longer > med)]
            dist["median_split"] = med
        result[key] = dict(dataset=ds, n_pairs=len(longer), length_distribution=dist, models=models,
                           buckets=bucket_stats(cells, config, ds, buckets, models,
                                                lambda m: dict(longer_len_median=float(np.median(longer[m]))
                                                               if m.any() else None)),
                           all_pairs_spearman={a: cells.result[(a, ds)]["value"] for a in models})
        logger.info("ana2 %s: %s", ds, [(b["bucket"], b["n_pairs"]) for b in result[key]["buckets"]])
    return result


# ----------------------------------------------------------------------------------------------------------------
# Analysis 3 + 4 helpers: lexical overlap
# ----------------------------------------------------------------------------------------------------------------
def jaccard(a, b):
    x, y = set(WORD.findall(a.lower())), set(WORD.findall(b.lower()))
    if not (x or y):
        logger.warning("jaccard: both texts have no \\w+ tokens (%r / %r) -> 0", a, b)
        return 0.0
    return len(x & y) / len(x | y)


def describe(values):
    q = np.percentile(values, [10, 25, 50, 75, 90])
    return dict(n=int(len(values)), mean=float(values.mean()), p10=float(q[0]), p25=float(q[1]), median=float(q[2]),
                p75=float(q[3]), p90=float(q[4]))


def ana3(cells, config):
    cfg = config["paws"]
    ds = cfg["dataset"]
    d = cells.data[ds]
    y = d["gold"].astype(int)
    jac = np.array([jaccard(a, b) for a, b in zip(d["s1"], d["s2"])])
    bag_equal = np.array([sorted(WORD.findall(a.lower())) == sorted(WORD.findall(b.lower()))
                          for a, b in zip(d["s1"], d["s2"])])
    models = {}
    for a in available(cells, cfg["models"], ds, "ana3"):
        cos = cells.cos[(a, ds)]
        models[a] = dict(ap=100.0 * average_precision_score(y, cos), roc_auc=100.0 * roc_auc_score(y, cos),
                         cos_mean_pos=float(cos[y == 1].mean()), cos_mean_neg=float(cos[y == 0].mean()),
                         cos_median_pos=float(np.median(cos[y == 1])), cos_median_neg=float(np.median(cos[y == 0])),
                         cos_gap_mean=float(cos[y == 1].mean() - cos[y == 0].mean()),
                         saved_ap=cells.result[(a, ds)]["value"], source=cells.result[(a, ds)]["path"])
    return dict(dataset=ds, n_pairs=int(len(y)), n_pos=int(y.sum()), positive_rate_x100=100.0 * y.mean(),
                definition="label 1 = paraphrase. AP/ROC-AUC x100 of cosine; chance AP = positive rate. Jaccard over "
                           "lowercased \\w+ token sets; bag_equal = identical multiset of tokens.",
                models=models,
                jaccard=dict(pos=describe(jac[y == 1]), neg=describe(jac[y == 0]),
                             ap_of_jaccard=100.0 * average_precision_score(y, jac),
                             roc_auc_of_jaccard=100.0 * roc_auc_score(y, jac)),
                bag_equal=dict(pos_rate_x100=100.0 * bag_equal[y == 1].mean(),
                               neg_rate_x100=100.0 * bag_equal[y == 0].mean()),
                identical_text=dict(pos=int(sum(1 for a, b, l in zip(d["s1"], d["s2"], y) if l == 1 and a == b)),
                                    neg=int(sum(1 for a, b, l in zip(d["s1"], d["s2"], y) if l == 0 and a == b))))


def ana4(cells, config):
    cfg = config["overlap"]
    ds = cfg["dataset"]
    d = cells.data[ds]
    jac = np.array([jaccard(a, b) for a, b in zip(d["s1"], d["s2"])])
    edges = np.quantile(jac, np.linspace(0, 1, cfg["n_bins"] + 1))
    bins = np.clip(np.searchsorted(edges[1:-1], jac, side="right"), 0, cfg["n_bins"] - 1)
    names = ["bin%d [%.3f, %.3f]" % (i, edges[i], edges[i + 1]) for i in range(cfg["n_bins"])]
    models = available(cells, cfg["models"], ds, "ana4")
    buckets = bucket_stats(cells, config, ds, [(names[i], bins == i) for i in range(cfg["n_bins"])], models,
                           lambda m: dict(jaccard_mean=float(jac[m].mean()),
                                          spearman_jaccard_gold=100.0 * spearmanr(jac[m], d["gold"][m]).correlation))
    gold_edges = cfg["gold_edges"]
    gold_bin = np.clip(np.searchsorted(gold_edges[1:-1], d["gold"], side="right"), 0, len(gold_edges) - 2)
    crosstab = [[int(((bins == i) & (gold_bin == g)).sum()) for g in range(len(gold_edges) - 1)]
                for i in range(cfg["n_bins"])]
    return dict(dataset=ds, n_pairs=int(len(jac)), definition=config["overlap"]["_doc"],
                jaccard_edges=[float(e) for e in edges], models=models, bins=buckets,
                spearman_jaccard_gold_all=100.0 * spearmanr(jac, d["gold"]).correlation,
                all_pairs_spearman={a: cells.result[(a, ds)]["value"] for a in models},
                gold_bins=["[%g, %g%s" % (gold_edges[g], gold_edges[g + 1], "]" if g == len(gold_edges) - 2 else ")")
                           for g in range(len(gold_edges) - 1)],
                crosstab_bin_x_gold=crosstab)


# ----------------------------------------------------------------------------------------------------------------
# Analysis 5: tokenizers on Vietnamese
# ----------------------------------------------------------------------------------------------------------------
def tokenizer_stats(tok, sentences, train_max):
    pieces = [tok.tokenize(s) for s in sentences]
    n_tok = np.array([len(p) for p in pieces])
    n_words = np.array([len(s.split()) for s in sentences])
    unk = tok.unk_token
    total = int(n_tok.sum())
    return dict(n_sentences=len(sentences), tokens_per_sentence=float(n_tok.mean()),
                words_per_sentence=float(n_words.mean()), tokens_per_word=float(n_tok.sum() / n_words.sum()),
                unk_token=unk, unk_rate_x100=100.0 * sum(p.count(unk) for p in pieces) / total,
                sentences_with_unk_x100=100.0 * float(np.mean([unk in p for p in pieces])),
                sentences_over_train_max_x100=100.0 * float(np.mean(n_tok + 2 > train_max))), pieces


def normalizer_of(tok):
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is None or backend.normalizer is None:
        return None
    return backend.normalizer.normalize_str


def non_ascii_letters(text):
    return sum(1 for c in text if c.isalpha() and ord(c) > 127)


def ana5(cells, config):
    from transformers import AutoTokenizer, BertTokenizer
    cfg = config["tokenizers"]
    train_max = config["length"]["train_max_seq_length"]
    samples = {}
    for lang_key in ("vi_dataset", "en_dataset"):
        d = cells.data[cfg[lang_key]]
        samples[cfg[lang_key]] = list(dict.fromkeys(d["s1"] + d["s2"]))   # unique, file order
    vi = samples[cfg["vi_dataset"]]
    examples = vi[:cfg["n_examples"]]
    out = dict(definition=cfg["_doc"], samples={k: len(v) for k, v in samples.items()}, tokenizers={},
               examples=[dict(original=s) for s in examples])
    vi_words = sorted(set(w for s in vi for w in WORD.findall(s.lower())))
    for name, path in cfg["base"].items():
        tok = AutoTokenizer.from_pretrained(path)
        entry = dict(path=path, class_name=type(tok).__name__, init_kwargs={k: v for k, v in tok.init_kwargs.items()
                                                                          if isinstance(v, (bool, int, str, type(None)))},
                     stats={})
        base_pieces = {}
        for ds, sents in samples.items():
            entry["stats"][ds], base_pieces[ds] = tokenizer_stats(tok, sents, train_max)
        norm = normalizer_of(tok)
        if norm is None:
            logger.info("ana5 %s: no backend normalizer (byte-level BPE keeps the raw text)", name)
            entry["normalizer"] = None
        else:
            entry["normalizer"] = str(tok.backend_tokenizer.normalizer.__class__.__name__)
            before = sum(non_ascii_letters(s) for s in vi)
            after = sum(non_ascii_letters(norm(s)) for s in vi)
            groups = collections.defaultdict(set)
            for w in vi_words:
                groups[norm(w)].add(w)
            collided = sorted((g for g in groups.values() if len(g) > 1), key=lambda g: (-len(g), sorted(g)))
            entry["diacritics"] = dict(
                non_ascii_letters_before=before, non_ascii_letters_after=after,
                distinct_vi_words_before=len(vi_words), distinct_vi_words_after=len(groups),
                words_in_collision_groups=int(sum(len(g) for g in collided)),
                top_collision_groups=[sorted(g) for g in collided[:5]])
        slow = None
        if entry["class_name"].startswith("Bert"):
            slow = BertTokenizer.from_pretrained(path)
            entry["slow_basic_tokenizer"] = dict(do_lower_case=slow.basic_tokenizer.do_lower_case,
                                                 strip_accents=slow.basic_tokenizer.strip_accents)
        for ex in out["examples"]:
            s = ex["original"]
            ex[name] = dict(normalized=norm(s) if norm else None, tokens=tok.tokenize(s))
            if slow is not None:
                ex[name]["slow_basic_tokenize"] = slow.basic_tokenizer.tokenize(s)
        checks = []
        for ckpt in cfg["eval_checkpoints"].get(name, []):
            if not os.path.isdir(ckpt):
                logger.warning("ana5: eval checkpoint %s not found -> tokenizer identity not checked", ckpt)
                checks.append(dict(path=ckpt, checked=False))
                continue
            other = AutoTokenizer.from_pretrained(ckpt)
            mismatch = sum(other.tokenize(s) != p for ds, sents in samples.items()
                           for s, p in zip(sents, base_pieces[ds]))
            checks.append(dict(path=ckpt, checked=True, class_name=type(other).__name__, mismatching_sentences=mismatch))
            if mismatch:
                logger.warning("ana5: %s tokenizes %d sample sentences differently from %s", ckpt, mismatch, path)
        entry["eval_checkpoint_identity"] = checks
        out["tokenizers"][name] = entry
        logger.info("ana5 %s: %s", name, {ds: round(v["tokens_per_sentence"], 2) for ds, v in entry["stats"].items()})
    return out


# ----------------------------------------------------------------------------------------------------------------
# Analysis 6: failure cases
# ----------------------------------------------------------------------------------------------------------------
def pct(x):
    return (rankdata(x) - 1.0) / (len(x) - 1.0)


def errors(kind, cos, gold):
    p = pct(cos)
    if kind == "sts":
        return np.abs(p - pct(gold)), p - pct(gold)
    y = gold.astype(int)
    return np.where(y == 1, 1.0 - p, p), np.where(y == 1, p - 1.0, p)   # signed: >0 = cos too high


def failure_tags(cfg, lang, kind, s1, s2, gold_pct, label, signed, tokenizer, normalize):
    words1, words2 = WORD.findall(s1.lower()), WORD.findall(s2.lower())
    set1, set2 = set(words1), set(words2)
    jac = jaccard(s1, s2)
    tags = ["cos_too_high" if signed > 0 else "cos_too_low"]
    if s1 == s2:
        tags.append("identical_text")
    negation = set(cfg["negation_words"][lang])

    def negs(text):
        low = text.lower()
        return {w for w in negation if (w in low if w.startswith("n'") else w in set(WORD.findall(low)))}
    if negs(s1) != negs(s2):
        tags.append("negation_mismatch")
    if set(re.findall(r"\d+(?:[.,]\d+)?", s1)) != set(re.findall(r"\d+(?:[.,]\d+)?", s2)):
        tags.append("number_mismatch")
    low_gold = (label == 0) if kind == "pair_classification" else gold_pct <= 1 / 3
    high_gold = (label == 1) if kind == "pair_classification" else gold_pct >= 2 / 3
    if jac >= cfg["near_duplicate_jaccard"] and low_gold:
        tags.append("near_duplicate_low_gold")
    if sorted(words1) == sorted(words2) and s1 != s2:
        tags.append("same_bag_of_words")
    if jac <= cfg["low_overlap_jaccard"] and high_gold:
        tags.append("low_overlap_high_gold")
    longer = max(len(tokenizer(s1, truncation=False)["input_ids"]), len(tokenizer(s2, truncation=False)["input_ids"]))
    if longer > 512:
        tags.append("truncated_512")
    if longer > 32:
        tags.append("longer_than_train_32")
    if lang == "en":
        ws = words1 + words2
        split = sum(1 for w in ws if len(tokenizer.tokenize(w)) >= 2) / max(len(ws), 1)
        if split >= cfg["multi_piece_word_share"]:
            tags.append("many_split_words")
    else:
        if jaccard(normalize(s1), normalize(s2)) - jac >= cfg["uncased_collision_gain"]:
            tags.append("uncased_collision")
    return tags, dict(jaccard=jac, longer_bert_tokens=longer)


def ana6(cells, config):
    from transformers import AutoTokenizer
    cfg = config["failures"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    normalize = normalizer_of(tokenizer)
    pairs = {p["name"]: p for p in config["pairs"]}
    shown = [a for f in cfg["families"] for a in (pairs[f]["simcse"], pairs[f]["diffcse"])]
    out = dict(definition=cfg["_doc"], tag_rules=cfg["tag_rules"], settings={k: v for k, v in cfg.items()
                                                                             if not k.startswith("_")},
               datasets={})
    for ds in cfg["datasets"]:
        d = cells.data[ds]
        models = available(cells, shown, ds, "ana6")
        err, signed = {}, {}
        for a in models:
            err[a], signed[a] = errors(d["kind"], cells.cos[(a, ds)], d["gold"])
        gold_pct = pct(d["gold"])
        cos_pct = {a: pct(cells.cos[(a, ds)]) for a in models}

        def record(i, reason, diffcse):
            s1, s2 = d["s1"][i], d["s2"][i]
            label = int(d["gold"][i]) if d["kind"] == "pair_classification" else None
            tags, info = failure_tags(cfg, d["lang"], d["kind"], s1, s2, gold_pct[i], label, signed[diffcse][i],
                                      tokenizer, normalize)
            cut = cfg["display_max_chars"]
            return dict(index=int(i), reason=reason,
                        text1=s1[:cut] + (" [...]" if len(s1) > cut else ""),
                        text2=s2[:cut] + (" [...]" if len(s2) > cut else ""),
                        display_truncated=bool(len(s1) > cut or len(s2) > cut),
                        gold=float(d["gold"][i]), gold_pct=float(gold_pct[i]),
                        models={a: dict(cos=float(cells.cos[(a, ds)][i]), cos_pct=float(cos_pct[a][i]),
                                        err=float(err[a][i])) for a in models},
                        heuristic_tags=tags, **info)

        fam_out = {}
        for fam in cfg["families"]:
            s, df = pairs[fam]["simcse"], pairs[fam]["diffcse"]
            if s not in models or df not in models:
                logger.warning("ana6: %s x %s skipped (missing cells)", fam, ds)
                continue
            if d["kind"] == "pair_classification":
                y = d["gold"].astype(int)
                worst = []
                for lab in (0, 1):
                    idx = np.where(y == lab)[0]
                    worst += list(idx[np.argsort(-err[df][idx], kind="mergesort")[:cfg["n_worst_paws_each_label"]]])
            else:
                worst = list(np.argsort(-err[df], kind="mergesort")[:cfg["n_worst"]])
            # Contrast pairs = largest error gap; each record says whether it meets the right/wrong thresholds
            gap = err[s] - err[df]
            d_ok = (err[df] <= cfg["right_max"]) & (err[s] >= cfg["wrong_min"])
            s_ok = (err[s] <= cfg["right_max"]) & (err[df] >= cfg["wrong_min"])
            d_wins = np.argsort(-gap, kind="mergesort")
            s_wins = np.argsort(gap, kind="mergesort")
            for what, ok in (("diffcse_right_simcse_wrong", d_ok), ("simcse_right_diffcse_wrong", s_ok)):
                if ok.sum() < cfg["n_contrast"]:
                    logger.warning("ana6 %s x %s: only %d pairs meet %s (right <= %.2f, wrong >= %.2f); showing the "
                                   "top-%d by error gap anyway, flagged meets_thresholds", fam, ds, int(ok.sum()), what,
                                   cfg["right_max"], cfg["wrong_min"], cfg["n_contrast"])
            k = cfg["top_k_shared"]
            top_d = np.argsort(-err[df], kind="mergesort")[:k]
            top_s = set(np.argsort(-err[s], kind="mergesort")[:k].tolist())
            fam_out[fam] = dict(
                simcse=s, diffcse=df,
                worst_diffcse=[record(i, "diffcse_worst", df) for i in worst],
                diffcse_right_simcse_wrong=[dict(record(i, "diffcse_right_simcse_wrong", df),
                                                 meets_thresholds=bool(d_ok[i])) for i in d_wins[:cfg["n_contrast"]]],
                simcse_right_diffcse_wrong=[dict(record(i, "simcse_right_diffcse_wrong", df),
                                                 meets_thresholds=bool(s_ok[i])) for i in s_wins[:cfg["n_contrast"]]],
                n_qualifying=dict(diffcse_right_simcse_wrong=int(d_ok.sum()),
                                  simcse_right_diffcse_wrong=int(s_ok.sum())),
                shared=dict(k=int(min(k, len(top_d))),
                            simcse_also_wrong=int((err[s][top_d] >= cfg["wrong_min"]).sum()),
                            diffcse_only=int((err[s][top_d] < cfg["wrong_min"]).sum()),
                            in_simcse_top_k=int(sum(1 for i in top_d.tolist() if i in top_s)),
                            mean_err_diffcse=float(err[df][top_d].mean()), mean_err_simcse=float(err[s][top_d].mean())),
                tag_counts_top_k=dict(collections.Counter(
                    t for i in top_d for t in failure_tags(cfg, d["lang"], d["kind"], d["s1"][i], d["s2"][i],
                                                           gold_pct[i], int(d["gold"][i]), signed[df][i], tokenizer,
                                                           normalize)[0])),
                mean_err_all=dict(simcse=float(err[s].mean()), diffcse=float(err[df].mean())))
            logger.info("ana6 %s x %s: top-%d DiffCSE errors, SimCSE also wrong in %d", fam, ds, k,
                        fam_out[fam]["shared"]["simcse_also_wrong"])
        out["datasets"][ds] = dict(kind=d["kind"], lang=d["lang"], n_pairs=len(d["gold"]), models=models,
                                   families=fam_out)
    return out


# ----------------------------------------------------------------------------------------------------------------
# summary.md
# ----------------------------------------------------------------------------------------------------------------
def f2(x):
    return "n/a" if x is None else "%.2f" % x


def ci_cell(r):
    if r.get("ci_low") is None:
        return "%+.2f [n/a]" % r["diff"]
    cell = "%+.2f [%+.2f, %+.2f]" % (r["diff"], r["ci_low"], r["ci_high"])
    return "**%s**" % cell if r["excludes_zero"] else cell


def summary_md(config, results, paths):
    labels = {a: m["label"] for a, m in config["models"].items()}
    pairs = [p["name"] for p in config["pairs"]]
    L = ["# ANA-new-data: where/why DiffCSE vs SimCSE differ on the new datasets", "",
         "Read-only analysis of saved per-pair cosines. Generated by `analyze_new_data.py`; every number below is in "
         "the JSON named under each table (directory `%s`). Metrics x100; cosines raw. One checkpoint per model "
         "(seed 42 for ours) -> differences are checkpoint-level, not method-level." % config["out_dir"], ""]
    a1 = results["ana1"]
    L += ["## 1. Paired bootstrap DiffCSE - SimCSE", "", "Source: `%s`. %s" % (paths["ana1"], a1["definition"]),
          "Bold = 95% CI excludes 0. Pairs: " + "; ".join("%s = %s - %s" % (p["name"], labels[p["diffcse"]],
                                                                             labels[p["simcse"]]) for p in config["pairs"]),
          "", "| dataset | n | " + " | ".join(pairs) + " |", "|---|---:|" + "---|" * len(pairs)]
    by = {(r["dataset"], r["pair"]): r for r in a1["rows"]}
    for ds in config["en"]["datasets"] + config["vi"]["datasets"] + [config["vi"]["avg_name"]]:
        rs = [by.get((ds, p)) for p in pairs]
        n = next((r["n_pairs"] for r in rs if r), "")
        L.append("| %s | %s | " % (ds, n) + " | ".join(ci_cell(r) if r else "missing" for r in rs) + " |")
    L += ["", "Values (S / D):", "", "| dataset | " + " | ".join(pairs) + " |", "|---|" + "---|" * len(pairs)]
    for ds in config["en"]["datasets"] + config["vi"]["datasets"] + [config["vi"]["avg_name"]]:
        L.append("| %s | " % ds + " | ".join("%.2f / %.2f" % (by[(ds, p)]["simcse_value"], by[(ds, p)]["diffcse_value"])
                                             if (ds, p) in by else "missing" for p in pairs) + " |")
    a2 = results["ana2"]
    L += ["", "## 2. Length", "", "Source: `%s`. %s" % (paths["ana2"], a2["definition"]), ""]
    for key in ("sts22", "stsb"):
        sec = a2[key]
        L += ["### %s (n=%d)" % (sec["dataset"], sec["n_pairs"]), "",
              "Length distribution (longer text, BERT-uncased tokens): %s" % json.dumps(sec["length_distribution"]), "",
              "| bucket | n | gold mean | " + " | ".join(labels[a] for a in sec["models"]) + " |",
              "|---|---:|---:|" + "---:|" * len(sec["models"])]
        for b in sec["buckets"]:
            L.append("| %s | %d | %s | " % (b["bucket"], b["n_pairs"], f2(b["gold_mean"]))
                     + " | ".join(f2(b["spearman"].get(a)) for a in sec["models"]) + " |")
        L.append("| all pairs (saved) | %d | | " % sec["n_pairs"]
                 + " | ".join(f2(sec["all_pairs_spearman"][a]) for a in sec["models"]) + " |")
        L += ["", "Paired DiffCSE - SimCSE per bucket:", "", "| bucket | " + " | ".join(pairs) + " |",
              "|---|" + "---|" * len(pairs)]
        for b in sec["buckets"]:
            d = {x["pair"]: x for x in b["pair_diffs"]}
            L.append("| %s | " % b["bucket"] + " | ".join(ci_cell(d[p]) if p in d else "n/a" for p in pairs) + " |")
        L.append("")
    a3 = results["ana3"]
    L += ["## 3. PAWS (labeled_final test)", "", "Source: `%s`. %s" % (paths["ana3"], a3["definition"]),
          "n = %d, positives = %d, positive rate = chance AP = %.2f." % (a3["n_pairs"], a3["n_pos"],
                                                                          a3["positive_rate_x100"]), "",
          "| model | AP | ROC-AUC | cos mean pos | cos mean neg | gap | cos median pos | cos median neg |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a, m in a3["models"].items():
        L.append("| %s | %.2f | %.2f | %.3f | %.3f | %+.3f | %.3f | %.3f |" % (
            labels[a], m["ap"], m["roc_auc"], m["cos_mean_pos"], m["cos_mean_neg"], m["cos_gap_mean"],
            m["cos_median_pos"], m["cos_median_neg"]))
    j = a3["jaccard"]
    L += ["", "Token Jaccard by label (lexical baseline AP = %.2f, ROC-AUC = %.2f); identical token multiset: "
              "pos %.2f%%, neg %.2f%%; identical text on both sides (after whitespace normalization): pos %d, neg %d "
              "pairs." % (j["ap_of_jaccard"], j["roc_auc_of_jaccard"], a3["bag_equal"]["pos_rate_x100"],
                          a3["bag_equal"]["neg_rate_x100"], a3["identical_text"]["pos"], a3["identical_text"]["neg"]), "",
          "| label | n | mean | p10 | p25 | median | p75 | p90 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for lab in ("pos", "neg"):
        x = j[lab]
        L.append("| %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |" % (lab, x["n"], x["mean"], x["p10"], x["p25"],
                                                                         x["median"], x["p75"], x["p90"]))
    a4 = results["ana4"]
    L += ["", "## 4. STS-B test by lexical overlap", "",
          "Source: `%s`. %s Spearman(Jaccard, gold) over all pairs = %.2f." % (paths["ana4"], a4["definition"],
                                                                              a4["spearman_jaccard_gold_all"]), "",
          "| bin | n | Jaccard mean | gold mean | rho(Jaccard, gold) | " + " | ".join(labels[a] for a in a4["models"]) + " |",
          "|---|---:|---:|---:|---:|" + "---:|" * len(a4["models"])]
    for b in a4["bins"]:
        L.append("| %s | %d | %.3f | %s | %s | " % (b["bucket"], b["n_pairs"], b["jaccard_mean"], f2(b["gold_mean"]),
                                                   f2(b["spearman_jaccard_gold"]))
                 + " | ".join(f2(b["spearman"].get(a)) for a in a4["models"]) + " |")
    L += ["", "Paired DiffCSE - SimCSE per bin:", "", "| bin | " + " | ".join(pairs) + " |", "|---|" + "---|" * len(pairs)]
    for b in a4["bins"]:
        d = {x["pair"]: x for x in b["pair_diffs"]}
        L.append("| %s | " % b["bucket"] + " | ".join(ci_cell(d[p]) if p in d else "n/a" for p in pairs) + " |")
    L += ["", "Counts bin x gold:", "", "| bin | " + " | ".join(a4["gold_bins"]) + " |", "|---|" + "---:|" * len(a4["gold_bins"])]
    for b, row in zip(a4["bins"], a4["crosstab_bin_x_gold"]):
        L.append("| %s | " % b["bucket"] + " | ".join(str(c) for c in row) + " |")
    a5 = results["ana5"]
    L += ["", "## 5. Tokenizers on Vietnamese (ViSTS) vs English", "",
          "Source: `%s`. %s Samples: %s." % (paths["ana5"], a5["definition"], json.dumps(a5["samples"])), "",
          "| tokenizer | sample | tokens/sent | words/sent | tokens/word | UNK rate %% | sents with UNK %% | sents > %d tok %% |"
          % config["length"]["train_max_seq_length"], "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, e in a5["tokenizers"].items():
        for ds, s in e["stats"].items():
            L.append("| %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |" % (
                name, ds, s["tokens_per_sentence"], s["words_per_sentence"], s["tokens_per_word"], s["unk_rate_x100"],
                s["sentences_with_unk_x100"], s["sentences_over_train_max_x100"]))
    L += [""]
    for name, e in a5["tokenizers"].items():
        L.append("- %s (%s, init %s, slow basic tokenizer %s): diacritics %s; eval-checkpoint tokenizers identical on the "
                 "samples: %s" % (name, e["class_name"], json.dumps(e["init_kwargs"]), json.dumps(e.get("slow_basic_tokenizer")),
                                  json.dumps(e.get("diacritics")),
                                  json.dumps([(os.path.basename(os.path.dirname(c["path"])) + "/" + os.path.basename(c["path"]),
                                               c.get("mismatching_sentences")) for c in e["eval_checkpoint_identity"]])))
    L += ["", "Examples:", ""]
    for ex in a5["examples"]:
        L.append("- original: `%s`" % ex["original"])
        for name in a5["tokenizers"]:
            t = ex[name]
            L.append("  - %s: normalized `%s`; tokens `%s`" % (name, t["normalized"], " ".join(t["tokens"])))
    a6 = results["ana6"]
    L += ["", "## 6. Failure cases (DiffCSE vs SimCSE, BERT)", "",
          "Source: `%s`. %s Texts longer than %d characters are cut for display (marked `[...]`). Tag rules: %s" % (paths["ana6"], a6["definition"], a6["settings"]["display_max_chars"],
                                                  json.dumps(a6["tag_rules"])), "",
          "### Shared errors: top-%d DiffCSE errors per dataset" % a6["settings"]["top_k_shared"], "",
          "| dataset | family | SimCSE also wrong (err >= %.2f) | DiffCSE-only | also in SimCSE top-k | mean err D / S on these | "
          "mean err all pairs D / S | tag counts (top-k) |" % a6["settings"]["wrong_min"], "|---|---|---:|---:|---:|---|---|---|"]
    for ds, entry in a6["datasets"].items():
        for fam, f in entry["families"].items():
            sh = f["shared"]
            L.append("| %s | %s | %d/%d | %d | %d | %.3f / %.3f | %.3f / %.3f | %s |" % (
                ds, fam, sh["simcse_also_wrong"], sh["k"], sh["diffcse_only"], sh["in_simcse_top_k"],
                sh["mean_err_diffcse"], sh["mean_err_simcse"], f["mean_err_all"]["diffcse"], f["mean_err_all"]["simcse"],
                ", ".join("%s %d" % kv for kv in sorted(f["tag_counts_top_k"].items(), key=lambda kv: -kv[1]))))
    for ds, entry in a6["datasets"].items():
        L += ["", "### %s (%s, n=%d)" % (ds, entry["kind"], entry["n_pairs"])]
        for fam, f in entry["families"].items():
            order = entry["models"]
            L += ["", "**%s** (selection on S = %s, D = %s); qualifying contrast pairs: %s. Cells: cos (pct, err)." % (
                fam, labels[f["simcse"]], labels[f["diffcse"]], json.dumps(f["n_qualifying"])), "",
                "| case | idx | text 1 | text 2 | gold (pct) | " + " | ".join(labels[a] for a in order)
                + " | tags (hypotheses) |", "|---|---:|---|---|---|" + "---|" * len(order) + "---|"]
            for group in ("worst_diffcse", "diffcse_right_simcse_wrong", "simcse_right_diffcse_wrong"):
                for r in f[group]:
                    cells_ = ["%.3f (%.2f, %.2f)" % (r["models"][a]["cos"], r["models"][a]["cos_pct"], r["models"][a]["err"])
                              for a in order]
                    case = group if "meets_thresholds" not in r else "%s%s" % (
                        group, "" if r["meets_thresholds"] else " (below thresholds)")
                    L.append("| %s | %d | %s | %s | %g (%.2f) | %s | %s |" % (
                        case, r["index"], r["text1"].replace("|", "\\|"), r["text2"].replace("|", "\\|"), r["gold"],
                        r["gold_pct"], " | ".join(cells_), ", ".join(r["heuristic_tags"])))
    L.append("")
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    options = parser.parse_args()
    config_path = os.path.abspath(options.config)
    config = load_json(config_path)
    out_dir = config["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(out_dir, "run.log"))])
    commit = provenance.code_commit()
    with open(os.path.join(out_dir, "cmd.txt"), "a", encoding="utf-8") as f:
        f.write("### %s host=%s CUDA_VISIBLE_DEVICES=%r commit=%s dirty=%s\ncmd: cd %s && %s %s\n" % (
            provenance.utc_now(), socket.gethostname(), os.environ.get("CUDA_VISIBLE_DEVICES"), commit["commit"],
            commit["dirty"], os.getcwd(), sys.executable, " ".join(sys.argv)))
    if commit["dirty"]:
        logger.warning("Code repo is dirty (tracked files modified): commit %s does not fully describe this run",
                       commit["commit"])
    key = dict(config_sha256=provenance.sha256(config_path), script_sha256=provenance.sha256(os.path.abspath(__file__)))
    cells = Cells(config)
    end.write_json(os.path.join(out_dir, "verification.json"),
                   dict(key=key, rows=cells.verification, missing=cells.missing, utc_time=provenance.utc_now()))
    functions = dict(ana1=(ana1, "ana1_paired_bootstrap.json"), ana2=(ana2, "ana2_length.json"),
                     ana3=(ana3, "ana3_paws.json"), ana4=(ana4, "ana4_overlap_stsb.json"),
                     ana5=(ana5, "ana5_tokenizers.json"), ana6=(ana6, "failure_cases.json"))
    results, paths = {}, {}
    for name, (function, filename) in functions.items():
        path = paths[name] = os.path.join(out_dir, filename)
        if os.path.isfile(path) and load_json(path).get("key") == key:
            logger.info("Skip %s: %s exists with the same key", name, path)
            results[name] = load_json(path)
            continue
        result = function(cells, config)
        result.update(key=key, config=config_path, code=commit, utc_time=provenance.utc_now())
        end.write_json(path, result)
        results[name] = result
        logger.info("Wrote %s", path)
    md = os.path.join(out_dir, "summary.md")
    temporary = "%s.tmp-%d" % (md, os.getpid())
    with open(temporary, "w", encoding="utf-8") as f:
        f.write(summary_md(config, results, paths))
    os.replace(temporary, md)
    logger.info("Wrote %s", md)
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    # like eval_new_datasets.py: torch 1.7 (imported via eval_new_datasets) may abort at interpreter shutdown
    os._exit(0)


if __name__ == "__main__":
    main()
