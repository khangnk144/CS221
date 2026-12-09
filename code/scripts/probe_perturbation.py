"""PRB: controlled perturbation probe - what DiffCSE vs SimCSE sentence embeddings are sensitive to (no training).

    python probe_perturbation.py --config ../configs/probe_perturbation.json --exp-dir <dir> \
        [--parts 1,2] [--models a,b] [--n-sources N] [--n-random-pairs N] [--resamples N]

--models/--n-sources/--n-random-pairs/--resamples override the config (smoke tests); they are recorded in the
config copy and results, and are refused when --exp-dir is the config's out_dir.

Part 1 (encoding on GPU/CPU, eval-only fp32):
  1. sources: unique STS-B test sentences (D11 loader) with min..max whitespace words, n_sources sampled (seed).
  2. perturbations.jsonl (+ .meta.json = done marker): one row per (source, type), deterministic
     (RandomState([seed, source_id, type_no])). Written once (atomic) and reused while its key matches; a different
     key stops the run (generated data is never overwritten silently).
  3. validation.json: re-encode STS-B test with config.validation.model, compare with the saved D11 cos.npy.
  4. cos/<model>.npy: cosine(source, perturbed), shape (n_types, n_sources), NaN = type skipped for that source
     (type order = perturbation.types); cos/<model>.random.npy: cosines of the random source pairs (mu_rand);
     cos/<model>.json: key + provenance. Cached per model by key.
  5. results.json: per model x type cos mean/median, mu_rand, ns, sensitivity = 1 - ns, AUC that
     cos(s, control) > cos(s, perturbed) (Mann-Whitney over sentences), paired win rate; paired bootstrap
     comparisons (DiffCSE - SimCSE, H2 log-ratio contrast + absolute difference-in-differences, k trend,
     trans - sts, exploratory plausibility ratio mlm_replace_1 / random_replace_1) and the verdicts of H1-H4
     computed with config _hypotheses.decision_rules. Recomputed each run.
Part 2 (CPU, read-only): STS-B test pairs that differ by one word substitution / one insertion-deletion, on the
  saved D11 cosines (verified first) -> part2_one_edit.json.
summary.md is rebuilt from results.json and part2_one_edit.json (whichever exist).
"""
import argparse
import json
import logging
import os
import re
import shutil
import socket
import sys

import numpy as np
import torch
import transformers
from scipy.stats import rankdata, spearmanr
from transformers import AutoModelForMaskedLM, AutoTokenizer

import analyze_new_data as ana
import eval_new_datasets as end
import provenance
from encode import Encoder, model_revision

logger = logging.getLogger("probe_perturbation")
CONTROL = "control_punct"
EDIT = re.compile(r"^(mlm_replace|random_replace|delete)_(\d+)$")


def code_sha256():
    return {os.path.basename(p): provenance.sha256(p) for p in
            (os.path.abspath(__file__), sys.modules[Encoder.__module__].__file__, end.__file__)}


def run_info():
    return dict(utc_time=provenance.utc_now(), code=provenance.code_commit(), host=socket.gethostname(),
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                transformers=transformers.__version__, python=sys.executable, argv=sys.argv)


def cached(meta_path, key, what):
    """True = output with this key exists; False = not yet; other key -> stop (never overwrite generated data)."""
    if not os.path.isfile(meta_path):
        return False
    old = ana.load_json(meta_path).get("key")
    if old == key:
        logger.info("%s: %s exists with the same key -> reused", what, meta_path)
        return True
    raise RuntimeError("%s: %s exists with a DIFFERENT key; not overwriting generated data. Move it away (or ask "
                       "the user) and re-run.\nold key: %s\nnew key: %s" % (what, meta_path, old, key))


def save_npy(path, array):
    temporary = "%s.tmp-%d.npy" % (path[:-len(".npy")], os.getpid())
    np.save(temporary, array)
    os.replace(temporary, path)


def stsb(config):
    spec = dict(format=config["source"]["format"], path=config["source"]["path"])
    return end.load_dataset("stsb_test", spec, None)


# ----------------------------------------------------------------------------------------------------------------
# Part 1, step 1-2: sources and perturbations
# ----------------------------------------------------------------------------------------------------------------
def load_sources(config):
    cfg = config["source"]
    s1, s2, _, info = stsb(config)
    unique = sorted(set(s1) | set(s2))
    eligible = [s for s in unique if cfg["min_words"] <= len(s.split()) <= cfg["max_words"]]
    if cfg["n_sources"] > len(eligible):
        raise ValueError("n_sources %d > %d eligible sentences" % (cfg["n_sources"], len(eligible)))
    pick = np.random.RandomState(cfg["seed"]).choice(len(eligible), cfg["n_sources"], replace=False)
    upper = sum(1 for s in unique if s != s.lower())
    if upper:
        logger.warning("%d/%d STS-B test sentences are not lowercase; edits are lowercase (no case matching)",
                       upper, len(unique))
    return [eligible[i] for i in pick], dict(info, n_unique=len(unique), n_eligible=len(eligible))


class Generator:
    """DistilBERT fill-mask: the k chosen words -> one [MASK] each, masked jointly."""

    def __init__(self, path, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForMaskedLM.from_pretrained(path).to(device).eval()
        self.vocab = self.tokenizer.convert_ids_to_tokens(list(range(len(self.tokenizer))))
        special = set(self.tokenizer.all_special_ids)
        self.allowed = np.array([i not in special and not t.startswith("##") and t.isalpha()
                                 for i, t in enumerate(self.vocab)])

    def logits(self, words, positions):
        masked = [self.tokenizer.mask_token if i in positions else w for i, w in enumerate(words)]
        batch = self.tokenizer(" ".join(masked), return_tensors="pt")
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with torch.no_grad():
            logits = self.model(**batch, return_dict=True).logits[0]
        where = (batch["input_ids"][0] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
        if len(where) != len(positions):
            raise RuntimeError("%d [MASK] tokens found for %d positions in %r" % (len(where), len(positions), masked))
        return logits[where].double().cpu().numpy()  # rows in increasing word position

    def sample(self, row, original, top_k, rng):
        candidates = []
        for i in np.argsort(-row, kind="stable"):
            if self.allowed[i] and self.vocab[i] != original:
                candidates.append(int(i))
                if len(candidates) == top_k:
                    break
        z = row[candidates]
        p = np.exp(z - z.max())
        p /= p.sum()
        pick = candidates[rng.choice(len(candidates), p=p)]
        return self.vocab[pick], dict(candidates=[self.vocab[i] for i in candidates], probs=[round(float(x), 4) for x in p])


def perturb(kind, words, order, rng, cfg, generator, pool):
    """Returns (new words, edit details) or (None, skip reason). `order` = seeded permutation of alphabetic positions."""
    if kind == CONTROL:
        if not any(c.isalnum() for c in words[-1]):
            return words[:-1], dict(op="drop_final_token", token=words[-1])
        return words + [cfg["control_append"]], dict(op="append", token=cfg["control_append"])
    if kind == "swap_2":
        stop = set(cfg["stopwords"])
        cands = [i for i in sorted(order) if len(words[i]) >= cfg["swap_min_len"] and words[i] not in stop]
        pairs = [(i, j) for a, i in enumerate(cands) for j in cands[a + 1:] if j - i >= 2 and words[i] != words[j]]
        if not pairs:
            return None, "no_swappable_pair"
        i, j = pairs[rng.randint(len(pairs))]
        new = list(words)
        new[i], new[j] = words[j], words[i]
        return new, dict(op="swap", positions=[i, j], words=[words[i], words[j]], n_candidate_pairs=len(pairs))
    if kind == "negation":
        if any(w in set(cfg["already_negated"]) for w in words):
            return None, "already_negated"
        first = next((i for i, w in enumerate(words) if w in set(cfg["auxiliaries"])), None)
        if first is None:
            return None, "no_auxiliary"
        return words[:first + 1] + [cfg["negation_token"]] + words[first + 1:], \
            dict(op="insert", position=first + 1, after=words[first], token=cfg["negation_token"])
    match = EDIT.match(kind)
    if not match:
        raise ValueError("unknown perturbation type %s" % kind)
    op, k = match.group(1), int(match.group(2))
    if len(order) < k:
        return None, "fewer_than_%d_alphabetic_words" % k
    positions = sorted(order[:k])
    if op == "delete":
        return [w for i, w in enumerate(words) if i not in positions], \
            dict(op="delete", positions=positions, words=[words[i] for i in positions])
    new, detail = list(words), []
    if op == "mlm_replace":
        for p, row in zip(positions, generator.logits(words, positions)):
            new[p], info = generator.sample(row, words[p], cfg["mlm_top_k"], rng)
            detail.append(dict(position=p, old=words[p], new=new[p], **info))
    else:  # random_replace: uniform over the pooled source vocabulary
        for p in positions:
            choices = [w for w in pool if w != words[p]]
            new[p] = choices[rng.randint(len(choices))]
            detail.append(dict(position=p, old=words[p], new=new[p]))
    return new, dict(op=op, positions=positions, replacements=detail)


def build_perturbations(config, exp_dir):
    cfg, types = config["perturbation"], config["perturbation"]["types"]
    if types[0] != CONTROL:
        raise ValueError("perturbation.types must start with %s (AUC reference)" % CONTROL)
    sources, source_info = load_sources(config)
    key = dict(source=config["source"], source_sha256=source_info["sha256"], perturbation=cfg,
               random_pairs=config["random_pairs"], generator_revision=model_revision(cfg["generator"]),
               code_sha256=code_sha256())
    jsonl, meta_path = os.path.join(exp_dir, "perturbations.jsonl"), os.path.join(exp_dir, "perturbations.meta.json")
    if cached(meta_path, key, "perturbations"):
        return load_perturbations(exp_dir)
    generator = Generator(cfg["generator"], cfg["generator_device"]) if any(
        t.startswith("mlm_replace") for t in types) else None
    pool = sorted({w for s in sources for w in s.split() if w.isalpha()})
    rows, skips = [], {t: {} for t in types}
    for sid, source in enumerate(sources):
        words = source.split()
        alpha = [i for i, w in enumerate(words) if w.isalpha()]
        order = [int(i) for i in np.random.RandomState([cfg["seed"], sid, 0]).permutation(alpha)]
        for number, kind in enumerate(types, start=1):
            new, edit = perturb(kind, words, order, np.random.RandomState([cfg["seed"], sid, number]), cfg,
                                generator, pool)
            if new is not None and " ".join(new) == source:
                new, edit = None, "unchanged"
            if new is None:
                skips[kind][edit] = skips[kind].get(edit, 0) + 1
                continue
            rows.append(dict(source_id=sid, type=kind, source=source, perturbed=" ".join(new), edit=edit))
        if (sid + 1) % 100 == 0:
            logger.info("perturbations: %d/%d sources", sid + 1, len(sources))
    rp = config["random_pairs"]
    rng = np.random.RandomState(rp["seed"])
    first = rng.randint(0, len(sources), rp["n"])
    second = rng.randint(0, len(sources) - 1, rp["n"])
    second = second + (second >= first)  # distinct sources
    temporary = "%s.tmp-%d" % (jsonl, os.getpid())
    with open(temporary, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(temporary, jsonl)
    counts = {t: sum(1 for r in rows if r["type"] == t) for t in types}
    end.write_json(meta_path, dict(key=key, sources=sources, source_info=source_info, types=types, counts=counts,
                                   skips=skips, pool_vocab_size=len(pool),
                                   random_pairs=[[int(a), int(b)] for a, b in zip(first, second)],
                                   jsonl=jsonl, jsonl_sha256=provenance.sha256(jsonl), **run_info()))
    for t in types:
        logger.info("perturbations %-18s n=%d skipped=%s", t, counts[t], skips[t])
    return load_perturbations(exp_dir)


def load_perturbations(exp_dir):
    meta = ana.load_json(os.path.join(exp_dir, "perturbations.meta.json"))
    if provenance.sha256(meta["jsonl"]) != meta["jsonl_sha256"]:
        raise RuntimeError("%s changed after it was written (sha256 mismatch)" % meta["jsonl"])
    with open(meta["jsonl"], encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return meta, rows


# ----------------------------------------------------------------------------------------------------------------
# Part 1, step 3-4: validation and encoding
# ----------------------------------------------------------------------------------------------------------------
def encode_texts(model_cfg, config, texts):
    spec = end.encoder_spec(model_cfg)
    encoder = end.build_encoder(model_cfg, spec, config)
    vectors = encoder.encode(texts, batch_size=config["batch_size"])
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return vectors


def validate(config, exp_dir):
    v = config["validation"]
    model_cfg = config["models"][v["model"]]
    s1, s2, _, info = stsb(config)
    key = dict(model=model_cfg["path"], encoder=end.encoder_spec(model_cfg), data_sha256=info["sha256"],
               saved_cos=v["saved_cos"], saved_cos_sha256=provenance.sha256(v["saved_cos"]),
               tolerance=v["tolerance"], code_sha256=code_sha256())
    path = os.path.join(exp_dir, "validation.json")
    if os.path.isfile(path) and ana.load_json(path).get("key") == key:
        logger.info("validation: %s exists with the same key -> reused (passed=%s)", path, ana.load_json(path)["passed"])
        return ana.load_json(path)["passed"]
    unique = sorted(set(s1) | set(s2))
    vectors = encode_texts(model_cfg, config, unique)
    row = {s: i for i, s in enumerate(unique)}
    cosine = end.cosine_pairs(vectors[[row[s] for s in s1]], vectors[[row[s] for s in s2]])
    saved = np.load(v["saved_cos"])
    max_abs = float(np.abs(cosine - saved).max()) if cosine.shape == saved.shape else float("inf")
    passed = max_abs <= v["tolerance"]
    end.write_json(path, dict(key=key, n_pairs=len(s1), max_abs_diff=max_abs, passed=passed, **run_info()))
    logger.info("validation %s: max |cos - saved D11 cos| = %.3g (tolerance %g) -> %s", v["model"], max_abs,
                v["tolerance"], "PASS" if passed else "FAIL")
    return passed


def encode_model(name, config, exp_dir, meta, rows):
    model_cfg = config["models"][name]
    cos_dir = os.path.join(exp_dir, "cos")
    os.makedirs(cos_dir, exist_ok=True)
    key = dict(model=model_cfg["path"], revision=model_revision(model_cfg["path"]),
               encoder=end.encoder_spec(model_cfg), perturbations_sha256=meta["jsonl_sha256"],
               random_pairs=config["random_pairs"], code_sha256=code_sha256())
    meta_path = os.path.join(cos_dir, name + ".json")
    if cached(meta_path, key, "cos %s" % name):
        return
    sources, types = meta["sources"], meta["types"]
    texts = sorted(set(sources) | {r["perturbed"] for r in rows})
    vectors = encode_texts(model_cfg, config, texts)
    index = {s: i for i, s in enumerate(texts)}
    cos = np.full((len(types), len(sources)), np.nan)
    cos[[types.index(r["type"]) for r in rows], [r["source_id"] for r in rows]] = end.cosine_pairs(
        vectors[[index[r["source"]] for r in rows]], vectors[[index[r["perturbed"]] for r in rows]])
    pairs = np.array(meta["random_pairs"])
    random = end.cosine_pairs(vectors[[index[sources[i]] for i in pairs[:, 0]]],
                              vectors[[index[sources[j]] for j in pairs[:, 1]]])
    save_npy(os.path.join(cos_dir, name + ".npy"), cos)
    save_npy(os.path.join(cos_dir, name + ".random.npy"), random)
    end.write_json(meta_path, dict(key=key, layout="rows = types, cols = source_id; NaN = type skipped", types=types,
                                   shape=list(cos.shape), n_texts=len(texts), mu_rand=float(random.mean()),
                                   **run_info()))
    logger.info("encoded %s: %d texts, mu_rand %.4f", name, len(texts), random.mean())


# ----------------------------------------------------------------------------------------------------------------
# Part 1, step 5: metrics
# ----------------------------------------------------------------------------------------------------------------
def auc(pos, neg):
    """Mann-Whitney P(pos > neg), ties 1/2."""
    ranks = rankdata(np.concatenate([pos, neg]))
    n1, n2 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n2))


def stat(metric, cos, mu, t, idx):
    if metric == "sensitivity":
        return float(np.mean((1.0 - cos[t, idx]) / (1.0 - mu)))
    if metric == "dist":  # mean(1 - cos), no mu_rand
        return float(np.mean(1.0 - cos[t, idx]))
    if metric == "auc":
        return auc(cos[0, idx], cos[t, idx])  # row 0 = control
    raise ValueError(metric)


def linear(*coefs):
    return lambda v: float(np.dot(coefs, v))


def first(v):
    return float(v[0])


def ratio(v):
    return float(v[0] / v[1])


def log_ratio_diff(v):
    """log(v0 / v1) - log(v2 / v3)."""
    return float(np.log(v[0] / v[1]) - np.log(v[2] / v[3]))


def combo(stats, f, data, settings, where, single=False):
    """stats: [(model, type index, metric)]; f(array of the stats' values) -> scalar. Value + paired percentile
    bootstrap over the sources eligible for every stat (same resampled sources for all stats)."""
    ok = np.ones(data[stats[0][0]][0].shape[1], bool)
    for m, t, metric in stats:
        ok &= ~np.isnan(data[m][0][t])
        if metric == "auc":
            ok &= ~np.isnan(data[m][0][0])
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        logger.warning("%s: no source has every needed type -> not computed (null)", where)
        out = dict(value=None, ci_low=None, ci_high=None, excludes_zero=None, frac_reps_diff_le_0=None, nan_reps=None,
                   n_sources=0)
    else:
        def value(sel):
            return f(np.array([stat(metric, data[m][0], data[m][1], t, sel) for m, t, metric in stats]))

        rng = np.random.RandomState(settings["seed"])
        reps = np.array([value(idx[rng.randint(0, len(idx), len(idx))]) for _ in range(settings["resamples"])])
        out = ana.diff_stats(value(idx), reps, settings, where)
        out["value"] = out.pop("diff")
        out["n_sources"] = int(len(idx))
    if single:
        out = {k: out[k] for k in ("value", "ci_low", "ci_high", "n_sources", "nan_reps")}
    return out


# Verdicts (config _hypotheses.decision_rules). Every predicted direction is > 0.
def cell_verdict(primary, check):
    """primary: sensitivity-based comparison; check: its AUC counterpart (scale-free)."""
    if primary is None or primary["value"] is None:
        return "not computed"
    s = np.sign(primary["value"])
    a = 0.0 if check is None or check["value"] is None else np.sign(check["value"])
    if s != 0 and a != 0 and s != a:
        return "inconclusive"
    return "supported" if primary["ci_low"] is not None and primary["ci_low"] > 0 else "not supported"


def unit_verdict(cells):
    values = list(cells.values())
    if values and all(v == "supported" for v in values):
        return "supported"
    if values and "not supported" not in values and "not computed" not in values:
        return "inconclusive"
    return "not supported" if "not supported" in values else "not computed"


def find(rows, **match):
    return next((r for r in rows if all(r.get(k) == v for k, v in match.items())), None)


def verdicts(config, comp):
    h1_types = config["h1_types"]
    out = dict(rule=config["_hypotheses"]["decision_rules"], H1={}, H2={}, H3={}, H4={})
    for name, key, hyp in (("pairs", "diffcse_minus_simcse", "H1"), ("lambda_pairs", "trans_minus_sts", "H4")):
        for p in config[name]:
            cells = {t: cell_verdict(find(comp[key], pair=p["name"], type=t, metric="sensitivity"),
                                     find(comp[key], pair=p["name"], type=t, metric="auc"))
                     for t in h1_types if find(comp[key], pair=p["name"], type=t, metric="sensitivity")}
            if cells:
                out[hyp][p["name"]] = dict(cells=cells, verdict=unit_verdict(cells))
    for p in config["pairs"]:
        for h in config["h2_contrasts"]:
            unit = "%s/%s" % (p["name"], h["other"])
            primary = find(comp["h2_logratio"], pair=p["name"], other=h["other"])
            if primary is None:
                continue
            h1_cell = out["H1"].get(p["name"], {}).get("cells", {}).get(h["reference"])
            if h1_cell != "supported":
                out["H2"][unit] = dict(verdict="not applicable", reason="H1 at %s is '%s'" % (h["reference"], h1_cell))
                continue
            v = cell_verdict(primary, find(comp["h2_did"], pair=p["name"], other=h["other"], metric="auc"))
            if v == "supported":
                v = "supported (smaller)"
            elif v == "not supported":
                other = find(comp["diffcse_minus_simcse"], pair=p["name"], type=h["other"], metric="sensitivity")
                if other["ci_low"] is not None and other["ci_low"] <= 0:
                    v = "supported (absent)"
            out["H2"][unit] = dict(verdict=v)
    for m in {r["model"] for r in comp["k_trend"]}:
        cells = {}
        for r in comp["k_trend"]:
            if r["model"] == m and r["metric"] == "sensitivity":
                step = "%s-%s" % (r["higher"], r["lower"])
                cells[step] = cell_verdict(r, find(comp["k_trend"], model=m, higher=r["higher"], lower=r["lower"],
                                                   metric="auc"))
        out["H3"][m] = dict(cells=cells, verdict=unit_verdict(cells))
    for hyp in ("H1", "H2", "H3", "H4"):
        units = out[hyp].values()
        evaluated = [u for u in units if u["verdict"] != "not applicable"]
        out[hyp + "_overall"] = "%d of %d units supported (%d not applicable)" % (
            sum(1 for u in evaluated if u["verdict"].startswith("supported")), len(evaluated),
            len(units) - len(evaluated))
    out["note"] = "No multiple-comparison correction. H3 is a sanity check, not a finding."
    return out


def part1_metrics(config, exp_dir, meta, models):
    types, settings = meta["types"], config["bootstrap"]
    t_index = {t: i for i, t in enumerate(types)}
    data = {}
    for m in models:
        cos = np.load(os.path.join(exp_dir, "cos", m + ".npy"))
        random = np.load(os.path.join(exp_dir, "cos", m + ".random.npy"))
        data[m] = (cos, float(random.mean()))
    per_model = {}
    pc = config["plausibility_contrast"]
    for m in models:
        cos, mu = data[m]
        per_model[m] = dict(label=config["models"][m]["label"], mu_rand=mu,
                            mu_rand_std=float(np.load(os.path.join(exp_dir, "cos", m + ".random.npy")).std()),
                            types={})
        for t in types:
            x = cos[t_index[t]]
            ok = ~np.isnan(x)
            both = ok & ~np.isnan(cos[0])
            if not ok.any():
                logger.warning("%s/%s: 0 pairs -> no metrics", m, t)
                per_model[m]["types"][t] = dict(n=0)
                continue
            entry = dict(n=int(ok.sum()), cos_mean=float(x[ok].mean()), cos_median=float(np.median(x[ok])),
                         ns_mean=float(((x[ok] - mu) / (1.0 - mu)).mean()),
                         sensitivity=combo([(m, t_index[t], "sensitivity")], first, data, settings, m + "/" + t, True))
            if t != CONTROL:
                d = cos[0, both] - x[both]
                entry["auc"] = combo([(m, t_index[t], "auc")], first, data, settings, m + "/" + t, True)
                entry["paired_win_rate"] = float(((d > 0) + 0.5 * (d == 0)).mean())
            per_model[m]["types"][t] = entry
        per_model[m]["plausibility_ratio"] = combo(
            [(m, t_index[pc["plausible"]], "dist"), (m, t_index[pc["implausible"]], "dist")], ratio, data, settings,
            m + "/plausibility", True)
        logger.info("metrics %s done (mu_rand %.4f)", m, mu)
    have = set(models)
    metrics = config["metrics"]

    def pair_stats(a, b, t, metric):  # used with linear(1, -1) -> b - a
        return [(b, t_index[t], metric), (a, t_index[t], metric)]

    def plausibility_stats(a, b):  # used with log_ratio_diff -> log ratio of b - log ratio of a
        return [(b, t_index[pc["plausible"]], "dist"), (b, t_index[pc["implausible"]], "dist"),
                (a, t_index[pc["plausible"]], "dist"), (a, t_index[pc["implausible"]], "dist")]

    comparisons = dict(diffcse_minus_simcse=[], h2_logratio=[], h2_did=[], k_trend=[], trans_minus_sts=[],
                       plausibility_log_ratio_diffcse_minus_simcse=[], plausibility_log_ratio_trans_minus_sts=[])
    for p in config["pairs"]:
        s, d = p["simcse"], p["diffcse"]
        if not {s, d} <= have:
            logger.warning("pair %s skipped: models not available", p["name"])
            continue
        for metric in metrics:
            for t in types:
                if metric == "auc" and t == CONTROL:
                    continue
                r = combo(pair_stats(s, d, t, metric), linear(1, -1), data, settings, "%s/%s/%s" % (
                    p["name"], t, metric))
                comparisons["diffcse_minus_simcse"].append(dict(pair=p["name"], type=t, metric=metric, **r))
            for h in config["h2_contrasts"]:  # secondary: absolute (D-S)[reference] - (D-S)[other]
                r = combo(pair_stats(s, d, h["reference"], metric) + pair_stats(s, d, h["other"], metric),
                          linear(1, -1, -1, 1), data, settings, "%s/did/%s/%s" % (p["name"], h["other"], metric))
                comparisons["h2_did"].append(dict(pair=p["name"], reference=h["reference"], other=h["other"],
                                                  metric=metric, **r))
        for h in config["h2_contrasts"]:  # primary: log(sD/sS)[reference] - log(sD/sS)[other]
            r = combo(pair_stats(s, d, h["reference"], "sensitivity") + pair_stats(s, d, h["other"], "sensitivity"),
                      log_ratio_diff, data, settings,
                      "%s/logratio/%s" % (p["name"], h["other"]))
            comparisons["h2_logratio"].append(dict(pair=p["name"], reference=h["reference"], other=h["other"],
                                                   metric="sensitivity", **r))
        r = combo(plausibility_stats(s, d), log_ratio_diff, data, settings, "%s/plausibility" % p["name"])
        comparisons["plausibility_log_ratio_diffcse_minus_simcse"].append(dict(pair=p["name"], **r))
    ks = config["k_trend_types"]
    for m in models:
        for metric in metrics:
            for lo, hi in zip(ks[:-1], ks[1:]):
                r = combo([(m, t_index[hi], metric), (m, t_index[lo], metric)], linear(1, -1), data, settings,
                          "%s/%s-%s" % (m, hi, lo))
                comparisons["k_trend"].append(dict(model=m, higher=hi, lower=lo, metric=metric, **r))
    for p in config["lambda_pairs"]:
        if not {p["sts"], p["trans"]} <= have:
            logger.warning("lambda pair %s skipped: models not available", p["name"])
            continue
        for metric in metrics:
            for t in types:
                if metric == "auc" and t == CONTROL:
                    continue
                r = combo(pair_stats(p["sts"], p["trans"], t, metric), linear(1, -1), data, settings,
                          "lambda %s/%s/%s" % (p["name"], t, metric))
                comparisons["trans_minus_sts"].append(dict(pair=p["name"], type=t, metric=metric, **r))
        r = combo(plausibility_stats(p["sts"], p["trans"]), log_ratio_diff, data, settings,
                  "lambda %s/plausibility" % p["name"])
        comparisons["plausibility_log_ratio_trans_minus_sts"].append(dict(pair=p["name"], **r))
    return dict(definition=dict(ns="(cos - mu_rand) / (1 - mu_rand)", sensitivity="mean over sources of 1 - ns",
                                auc="Mann-Whitney P(cos(s, control) > cos(s, perturbed)) over sources, ties 1/2",
                                paired_win_rate="fraction of sources with cos(control) > cos(perturbed), ties 1/2",
                                h2_logratio="log(sens_D/sens_S)[reference] - log(sens_D/sens_S)[other]",
                                h2_did="(D-S)[reference] - (D-S)[other] (secondary)",
                                plausibility_ratio="mean(1-cos)[%s] / mean(1-cos)[%s] (no mu_rand)" % (
                                    pc["plausible"], pc["implausible"]),
                                ci="percentile bootstrap over sources, paired across terms; mu_rand fixed"),
                types=types, counts=meta["counts"], skips=meta["skips"], per_model=per_model,
                comparisons=comparisons, verdicts=verdicts(config, comparisons))


# ----------------------------------------------------------------------------------------------------------------
# Part 2: STS-B test pairs differing by one word (saved D11 cosines)
# ----------------------------------------------------------------------------------------------------------------
def edit_kind(a, b):
    if a == b:
        return "identical_tokens"
    if len(a) == len(b):
        return "substitution_1" if sum(x != y for x, y in zip(a, b)) == 1 else None
    if abs(len(a) - len(b)) == 1:
        longer, shorter = (a, b) if len(a) > len(b) else (b, a)
        if any(longer[:i] + longer[i + 1:] == shorter for i in range(len(longer))):
            return "indel_1"
    return None


def pairwise_accuracy(cos, gold):
    dg = np.sign(gold[:, None] - gold[None, :])
    dc = np.sign(cos[:, None] - cos[None, :])
    mask = np.triu(dg != 0, 1)
    if not mask.any():
        return float("nan")
    return 100.0 * float(((dg == dc)[mask].sum() + 0.5 * (dc == 0)[mask].sum()) / mask.sum())


def spearman100(cos, gold):
    return 100.0 * spearmanr(cos, gold).correlation


def reps_of(fn, cos, gold, settings):
    rng = np.random.RandomState(settings["seed"])  # same seed -> same resamples for every model (paired)
    n = len(gold)
    return np.array([fn(cos[i], gold[i]) for i in (rng.randint(0, n, n) for _ in range(settings["resamples"]))])


def part2(config, exp_dir):
    cfg, settings = config["part2"], config["bootstrap"]
    s1, s2, gold, info = stsb(config)
    word = re.compile(cfg["word_regex"])
    kinds = np.array([edit_kind(word.findall(a.lower()), word.findall(b.lower())) or "" for a, b in zip(s1, s2)])
    aliases = [a for p in config["pairs"] for a in (p["simcse"], p["diffcse"])]
    cos, verification = {}, {}
    for a in aliases:
        prefix = config["models"][a]["stsb_cos_prefix"]
        saved = ana.load_json(prefix + ".json")
        c = np.load(prefix + ".cos.npy")
        recomputed = spearman100(c, gold)
        checks = dict(sha256=bool(saved["key"]["data"]["sha256"] == info["sha256"]), n=bool(len(c) == len(gold)),
                      value=bool(abs(recomputed - saved["value"]) <= cfg["verify_tolerance"]))
        verification[a] = dict(source=prefix + ".cos.npy", saved_value=saved["value"], recomputed=recomputed,
                               model=saved["key"]["model"], **checks)
        if saved["key"]["model"] != config["models"][a]["path"]:
            raise RuntimeError("%s: saved cosines are of %s, config path is %s" % (a, saved["key"]["model"],
                                                                                   config["models"][a]["path"]))
        if not all(checks.values()):
            raise RuntimeError("part2 verification failed for %s: %s" % (a, verification[a]))
        cos[a] = c
    subsets = {}
    for name in ("substitution_1", "indel_1"):
        idx = np.flatnonzero(kinds == name)
        g = gold[idx]
        entry = dict(n=int(len(idx)), gold=ana.describe(g) if len(idx) else None,
                     gold_hist=dict(edges=cfg["gold_bins"], counts=np.histogram(g, bins=cfg["gold_bins"])[0].tolist()),
                     models={}, pairs=[], examples=[], not_estimable=None,
                     low_powered=bool(len(idx) < cfg["low_power_n"]))
        rng = np.random.RandomState(settings["seed"])
        for i in sorted(rng.choice(idx, min(cfg["max_examples"], len(idx)), replace=False)):
            entry["examples"].append(dict(row=int(i), s1=s1[i], s2=s2[i], gold=float(gold[i]),
                                          cos={a: float(cos[a][i]) for a in aliases}))
        subsets[name] = entry
        if len(idx) < cfg["min_n"]:
            entry["not_estimable"] = "n = %d < min_n = %d: descriptives and examples only" % (len(idx), cfg["min_n"])
            logger.warning("part2 %s: %s", name, entry["not_estimable"])
            continue
        reps = {}
        for a in aliases:
            c = cos[a][idx]
            reps[a] = {f.__name__: reps_of(f, c, g, settings) for f in (spearman100, pairwise_accuracy)}
            entry["models"][a] = {}
            for f in (spearman100, pairwise_accuracy):
                r = ana.diff_stats(f(c, g), reps[a][f.__name__], settings, "%s/%s/%s" % (name, a, f.__name__))
                entry["models"][a][f.__name__] = dict(value=r["diff"], ci_low=r["ci_low"], ci_high=r["ci_high"])
        for p in config["pairs"]:
            d, s = p["diffcse"], p["simcse"]
            for f in (spearman100, pairwise_accuracy):
                point = f(cos[d][idx], g) - f(cos[s][idx], g)
                r = ana.diff_stats(point, reps[d][f.__name__] - reps[s][f.__name__], settings,
                                   "%s/%s/%s" % (name, p["name"], f.__name__))
                entry["pairs"].append(dict(pair=p["name"], metric=f.__name__, **r))
    return dict(definition=cfg["_doc"], dataset=info, n_pairs=len(gold),
                n_identical_tokens=int((kinds == "identical_tokens").sum()), verification=verification,
                subsets=subsets, **run_info())


# ----------------------------------------------------------------------------------------------------------------
# summary.md
# ----------------------------------------------------------------------------------------------------------------
def ci(r, digits=3, no_ci_point=True):
    """no_ci_point=False: a value whose CI is n/a is printed as 'not estimable' (no point estimate)."""
    if r is None or r.get("value") is None:
        return "n/a"
    if r.get("ci_low") is None:
        return "%.*f [CI n/a]" % (digits, r["value"]) if no_ci_point else "not estimable"
    star = "*" if r.get("excludes_zero") else ""
    return "%.*f [%.*f, %.*f]%s" % (digits, r["value"], digits, r["ci_low"], digits, r["ci_high"], star)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def summary_md(config, exp_dir, results, p2):
    out = ["# PRB - perturbation probe (DiffCSE vs SimCSE)", ""]
    out.append("Config copy: `%s`. Script: `%s`. Every number below is read from `results.json` / "
               "`part2_one_edit.json` in `%s`." % (os.path.join(exp_dir, "config_probe_perturbation.json"),
                                                   os.path.abspath(__file__), exp_dir))
    if config.get("_overrides"):
        out += ["", "**OVERRIDES (smoke / partial run, not the registered setting): `%s`**" % config["_overrides"]]
    out += ["", "## Pre-registered hypotheses (config `_hypotheses`, written before the full run)", ""]
    out += ["- **%s**: %s" % (k, v) for k, v in config["_hypotheses"].items()]
    out += ["", "Revision of the decision rules: " + config["_hypotheses_revision"]]
    out += ["", "Caveats: " + config["_caveats"]]
    if results:
        types = results["types"]
        out += ["", "## Part 1 - perturbation probe", "",
                "Code %s, %s, %s (CUDA_VISIBLE_DEVICES=%s), %s." % (
                    results["code"], results["host"], results["device"], results["cuda_visible_devices"],
                    results["utc_time"]),
                "Sources: %d STS-B test sentences (%d unique, %d with %d-%d words). Validation: %s." % (
                    len(results["sources"]), results["source_info"]["n_unique"], results["source_info"]["n_eligible"],
                    config["source"]["min_words"], config["source"]["max_words"], results["validation"]), ""]
        out += table(["type", "n pairs", "skipped"], [[t, results["counts"][t], results["skips"][t] or "-"]
                                                     for t in types])
        out += ["", "### Examples (%d per type, seeded)" % config["n_examples_per_type"], ""]
        for t in types:
            for e in results["examples"][t]:
                out.append("- `%s` | %s -> %s" % (t, e["source"], e["perturbed"]))
        models = list(results["per_model"])
        label = {m: results["per_model"][m]["label"] for m in models}
        v = results["verdicts"]
        out += ["", "### Computed verdicts (rules: config `_hypotheses.decision_rules`; %s)" % v["note"], ""]
        rows = []
        for hyp in ("H1", "H2", "H3", "H4"):
            for unit, u in v[hyp].items():
                detail = u.get("reason") or ", ".join("%s: %s" % kv for kv in u.get("cells", {}).items())
                rows.append([hyp + (" (sanity check)" if hyp == "H3" else ""), label.get(unit, unit), u["verdict"],
                             detail])
            rows.append([hyp, "**overall**", v[hyp + "_overall"], ""])
        out += table(["hypothesis", "unit", "verdict", "cells"], rows)
        out += ["", "### Background similarity mu_rand (mean cos of %d random source pairs)" %
                config["random_pairs"]["n"], ""]
        out += table(["model", "mu_rand", "std"], [[label[m], "%.4f" % results["per_model"][m]["mu_rand"],
                                                    "%.4f" % results["per_model"][m]["mu_rand_std"]] for m in models])
        for what, title in (("cos_mean", "Raw cosine cos(s, s') - mean"),
                            ("sensitivity", "Sensitivity 1 - ns (mean, 95% CI)"),
                            ("auc", "AUC cos(s, control) > cos(s, perturbed) (95% CI)")):
            out += ["", "### " + title, ""]
            cols = [t for t in types if not (what == "auc" and t == CONTROL)]
            rows = []
            for m in models:
                cells = []
                for t in cols:
                    x = results["per_model"][m]["types"][t].get(what)
                    cells.append("n/a" if x is None else "%.4f" % x if what == "cos_mean" else ci(x))
                rows.append([label[m]] + cells)
            out += table(["model"] + cols, rows)
        comp = results["comparisons"]
        for metric in config["metrics"]:
            for key, title, who in (("diffcse_minus_simcse", "DiffCSE - SimCSE", "pair"),
                                    ("trans_minus_sts", "transfer cfg - STS cfg DiffCSE (H4)", "pair")):
                rows = {}
                for r in comp[key]:
                    if r["metric"] == metric:
                        rows.setdefault(r[who], {})[r["type"]] = ci(r)
                cols = [t for t in types if not (metric == "auc" and t == CONTROL)]
                out += ["", "### %s, %s (paired bootstrap; * = CI excludes 0, either direction)" % (title, metric), ""]
                out += table([who] + cols, [[k] + [x.get(t, "-") for t in cols] for k, x in rows.items()])
            if metric == "sensitivity":
                out += ["", "### H2 primary: log(sens_D/sens_S)[reference] - log(sens_D/sens_S)[other]", ""]
                out += table(["pair", "reference", "other", "log-ratio contrast"],
                             [[r["pair"], r["reference"], r["other"], ci(r)] for r in comp["h2_logratio"]])
            out += ["", "### H2 secondary: absolute (D-S)[reference] - (D-S)[other], %s" % metric, ""]
            out += table(["pair", "reference", "other", "DiD"], [[r["pair"], r["reference"], r["other"], ci(r)]
                                                                for r in comp["h2_did"] if r["metric"] == metric])
            out += ["", "### H3 k trend, %s (higher k - lower k)" % metric, ""]
            out += table(["model", "difference", "value"],
                         [[label[r["model"]], "%s - %s" % (r["higher"], r["lower"]), ci(r)]
                          for r in comp["k_trend"] if r["metric"] == metric])
        pc = config["plausibility_contrast"]
        out += ["", "### Exploratory (no verdict): plausibility ratio mean(1-cos)[%s] / mean(1-cos)[%s]" % (
            pc["plausible"], pc["implausible"]), "",
                "Same edit position, no mu_rand. < 1: a plausible (generator) replacement moves the embedding less "
                "than an implausible (random) one.", ""]
        out += table(["model", "ratio"], [[label[m], ci(results["per_model"][m]["plausibility_ratio"])]
                                          for m in models])
        out += [""] + table(["contrast", "pair", "log-ratio difference"],
                            [["DiffCSE - SimCSE", r["pair"], ci(r)]
                             for r in comp["plausibility_log_ratio_diffcse_minus_simcse"]] +
                            [["trans - sts", r["pair"], ci(r)] for r in comp["plausibility_log_ratio_trans_minus_sts"]])
    if p2:
        out += ["", "## Part 2 - STS-B test pairs that differ by one word (saved D11 cosines)", "",
                "%d pairs; %d with identical word tokens. Verification of saved cosines: %s." % (
                    p2["n_pairs"], p2["n_identical_tokens"],
                    "all passed" if all(all(v[k] for k in ("sha256", "n", "value")) for v in p2["verification"].values())
                    else "FAILED")]
        for name, s in p2["subsets"].items():
            out += ["", "### %s: n = %d%s" % (name, s["n"], " (LOW-POWERED: wide CIs)" if s["low_powered"] else ""),
                    "", "Gold: %s; histogram edges %s counts %s" % (
                        None if s["gold"] is None else {k: round(x, 3) for k, x in s["gold"].items()},
                        s["gold_hist"]["edges"], s["gold_hist"]["counts"]), ""]
            if s["not_estimable"]:
                out += ["Spearman / pairwise accuracy: **not estimable** (%s)." % s["not_estimable"], ""]
            else:
                out += table(["model", "Spearman x100", "pairwise acc x100"],
                             [[config["models"][a]["label"], ci(r["spearman100"], 2, False),
                               ci(r["pairwise_accuracy"], 2, False)] for a, r in s["models"].items()])
                out += [""] + table(["pair", "metric", "DiffCSE - SimCSE"],
                                    [[r["pair"], r["metric"], ci(dict(r, value=r["diff"]), 2, False)]
                                     for r in s["pairs"]])
            out += ["", "Examples (gold, then SimCSE / DiffCSE cosine per pair):", ""]
            out += table(["s1", "s2", "gold"] + [p["name"] for p in config["pairs"]],
                         [[e["s1"], e["s2"], "%.2f" % e["gold"]] +
                          ["%.3f / %.3f" % (e["cos"][p["simcse"]], e["cos"][p["diffcse"]]) for p in config["pairs"]]
                          for e in s["examples"]])
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------------------------------------------
def write_config_copy(config, exp_dir):
    path = os.path.join(exp_dir, "config_probe_perturbation.json")
    if os.path.isfile(path) and ana.load_json(path) != config:
        stamp = provenance.utc_now().replace(":", "").replace("-", "")
        logger.warning("%s differs from the current config -> old copy kept as %s.%s", path, path, stamp)
        shutil.move(path, "%s.%s" % (path, stamp))
    end.write_json(path, config)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument("--parts", default="1,2")
    parser.add_argument("--models", help="comma-separated subset of config models (override)")
    parser.add_argument("--n-sources", type=int, help="override source.n_sources")
    parser.add_argument("--n-random-pairs", type=int, help="override random_pairs.n")
    parser.add_argument("--resamples", type=int, help="override bootstrap.resamples")
    options = parser.parse_args()
    config = ana.load_json(options.config)
    exp_dir = os.path.abspath(options.exp_dir)
    overrides = {k: v for k, v in (("models", options.models), ("n_sources", options.n_sources),
                                   ("n_random_pairs", options.n_random_pairs), ("resamples", options.resamples))
                 if v is not None}
    if overrides:
        if exp_dir == os.path.abspath(config["out_dir"]):
            raise SystemExit("overrides %s are not allowed in the registered out_dir %s" % (overrides, exp_dir))
        config["_overrides"] = overrides
        if options.n_sources is not None:
            config["source"]["n_sources"] = options.n_sources
        if options.n_random_pairs is not None:
            config["random_pairs"]["n"] = options.n_random_pairs
        if options.resamples is not None:
            config["bootstrap"]["resamples"] = options.resamples
    models = options.models.split(",") if options.models else list(config["models"])
    unknown = [m for m in models if m not in config["models"]]
    if unknown:
        raise ValueError("not in config: %s" % unknown)
    parts = options.parts.split(",")
    os.makedirs(exp_dir, exist_ok=True)
    write_config_copy(config, exp_dir)
    logger.info("PRB start: exp_dir %s, parts %s, models %s, overrides %s", exp_dir, parts, models, overrides)

    results, p2 = None, None
    results_path, p2_path = os.path.join(exp_dir, "results.json"), os.path.join(exp_dir, "part2_one_edit.json")
    if "1" in parts:
        meta, rows = build_perturbations(config, exp_dir)
        if not validate(config, exp_dir):
            logger.error("validation failed (see %s): STOP, no probe encoding", os.path.join(exp_dir, "validation.json"))
            sys.exit(2)
        for m in models:
            encode_model(m, config, exp_dir, meta, rows)
        results = part1_metrics(config, exp_dir, meta, models)
        rng = np.random.RandomState(config["perturbation"]["seed"])
        results["examples"] = {}
        for t in meta["types"]:
            of_type = [r for r in rows if r["type"] == t]
            pick = sorted(rng.choice(len(of_type), min(config["n_examples_per_type"], len(of_type)), replace=False))
            results["examples"][t] = [dict(source=of_type[i]["source"], perturbed=of_type[i]["perturbed"],
                                           edit=of_type[i]["edit"]) for i in pick]
        results.update(sources=meta["sources"], source_info=meta["source_info"], models=models,
                       perturbations=dict(jsonl=meta["jsonl"], sha256=meta["jsonl_sha256"]),
                       validation="%s: max |cos - saved D11 cos| = %.3g" % (
                           config["validation"]["model"],
                           ana.load_json(os.path.join(exp_dir, "validation.json"))["max_abs_diff"]),
                       overrides=overrides, **run_info())
        end.write_json(results_path, results)
        logger.info("wrote %s", results_path)
    elif os.path.isfile(results_path):
        results = ana.load_json(results_path)
    if "2" in parts:
        p2 = part2(config, exp_dir)
        p2["overrides"] = overrides
        end.write_json(p2_path, p2)
        logger.info("wrote %s", p2_path)
    elif os.path.isfile(p2_path):
        p2 = ana.load_json(p2_path)
    path = os.path.join(exp_dir, "summary.md")
    temporary = "%s.tmp-%d" % (path, os.getpid())
    with open(temporary, "w", encoding="utf-8") as f:
        f.write(summary_md(config, exp_dir, results, p2))
    os.replace(temporary, path)
    logger.info("wrote %s", path)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # torch 1.7 may abort at interpreter shutdown (as in encode.py / eval_new_datasets.py)


if __name__ == "__main__":
    main()
