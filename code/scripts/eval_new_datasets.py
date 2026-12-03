"""D11: eval checkpoint trên các bộ tiếng Anh mới (BIOSSES, STS17 en-en, STS22 en, PAWS) + STS-B test để kiểm tra script.

    python eval_new_datasets.py --config ../configs/D11.json --exp-dir <thư mục experiment> \
        [--models a,b] [--datasets x,y]

Metric: bộ "sts" -> Spearman x100 giữa cosine và điểm gold (Spearman không phụ thuộc thang điểm nên không cần
chuẩn hóa gold; mọi bộ đã kiểm tra là điểm cao = giống nhau hơn); bộ "pair_classification" (PAWS) -> average
precision x100 của cosine so với nhãn paraphrase (1 = paraphrase). Khoảng tin cậy 95%: bootstrap percentile,
config["bootstrap"]["resamples"] lần lấy lại các cặp, seed cố định (cùng chỉ số lấy lại cho mọi model -> so sánh
được theo cặp).
Câu được chuẩn hóa ' '.join(câu.split()) giống SentEval (tách theo khoảng trắng rồi nối lại trong batcher).
Encoder: "pooler" -> lớp Encoder của encode.py (cls_before_pooler / avg_first_last, cắt ở 512 token);
"prompt" -> PromptEncoder (promptbert/prompt_encoder.py), template lấy từ config D06 (prompt_config).
Kiểm tra trước: khi được yêu cầu chạy bộ khác STS-B, script tự chạy/đọc kết quả
config["validation"] (STS-B test của một checkpoint) và DỪNG nếu lệch SentEval > tolerance.
Ghi: results/<model>.<dataset>.json (+ .cos.npy: cosine từng cặp), summary.csv. Chạy lại: kết quả đã có với
cùng khóa thì bỏ qua.
"""
import argparse
import csv
import io
import json
import logging
import os
import socket
import sys

import numpy as np
import torch
import transformers
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

import provenance
from download_new_en import local_path, read_table
from encode import Encoder, model_revision

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "promptbert"))
from prompt_encoder import PromptEncoder  # noqa: E402

logger = logging.getLogger("eval_new_datasets")


def normalize(sentence):
    return " ".join(sentence.split())


def load_dataset(name, spec, data_config):
    """Trả về (câu 1, câu 2, gold, thông tin file)."""
    if spec["format"] == "senteval_stsb":
        # Đọc y như STSBenchmarkEval.loadFile của SentEval: cột 5, 6 là câu, cột 4 là điểm
        path = spec["path"]
        s1, s2, gold = [], [], []
        with io.open(path, "r", encoding="utf-8") as f:
            for line in f:
                text = line.strip().split("\t")
                s1.append(normalize(text[5]))
                s2.append(normalize(text[6]))
                gold.append(float(text[4]))
    elif spec["format"] == "hf":
        path = local_path(data_config["dest_root"], name, data_config["datasets"][name])
        table = read_table(path)
        s1 = [normalize(s) for s in table[spec["columns"][0]]]
        s2 = [normalize(s) for s in table[spec["columns"][1]]]
        gold = table[spec["label"]].astype(float).tolist()
    else:
        raise ValueError("format lạ cho %s: %s" % (name, spec["format"]))
    empty = sum(1 for a, b in zip(s1, s2) if not a or not b)
    if empty:
        raise ValueError("%s có %d cặp chứa câu rỗng" % (name, empty))
    return s1, s2, np.array(gold, dtype=np.float64), dict(path=path, sha256=provenance.sha256(path), rows=len(gold))


def metric(kind, cosine, gold):
    if kind == "sts":
        return 100.0 * spearmanr(cosine, gold).correlation
    if kind == "pair_classification":
        return 100.0 * average_precision_score(gold.astype(int), cosine)
    raise ValueError("kind lạ: %s" % kind)


def bootstrap(kind, cosine, gold, settings):
    rng = np.random.RandomState(settings["seed"])
    n = len(gold)
    values = np.array([metric(kind, cosine[idx], gold[idx])
                       for idx in (rng.randint(0, n, n) for _ in range(settings["resamples"]))])
    if np.isnan(values).any():
        raise ValueError("Bootstrap: %d/%d lần lấy lại cho metric NaN; CI không hợp lệ" %
                         (int(np.isnan(values).sum()), len(values)))
    alpha = (1.0 - settings["ci"]) / 2.0
    return float(np.percentile(values, 100 * alpha)), float(np.percentile(values, 100 * (1 - alpha))), \
        float(values.std(ddof=1))


def cosine_pairs(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def encoder_spec(model_cfg):
    """Phần cấu hình encoder đi vào khóa kết quả (template đọc từ config D06 nếu là PromptBERT)."""
    if model_cfg["encoder"] == "pooler":
        return dict(encoder="pooler", pooler=model_cfg["pooler"], truncation_max_length=512)
    if model_cfg["encoder"] == "prompt":
        with open(model_cfg["prompt_config"], encoding="utf-8") as f:
            template = json.load(f)["template"]
        return dict(encoder="prompt", template=template, prompt_config=model_cfg["prompt_config"])
    raise ValueError("encoder lạ: %s" % model_cfg["encoder"])


def build_encoder(model_cfg, spec, config):
    if spec["encoder"] == "pooler":
        return Encoder(model_cfg["path"], spec["pooler"])
    return PromptEncoder(model_cfg["path"], spec["template"], max_length=config["max_length"])


def result_key(model_cfg, spec, dataset_info, kind, config):
    # sha256 mã encoder + script: sửa code encode/metric thì kết quả cũ không bị dùng lại
    code = {os.path.basename(p): provenance.sha256(p) for p in
            (os.path.abspath(__file__), sys.modules[Encoder.__module__].__file__,
             sys.modules[PromptEncoder.__module__].__file__)}
    return dict(model=model_cfg["path"], revision=model_revision(model_cfg["path"]), encoder=spec,
                data=dataset_info, kind=kind, bootstrap=config["bootstrap"], max_length=config["max_length"],
                code_sha256=code)


def existing(path, key):
    if not os.path.isfile(path):
        return None
    if not os.path.isfile(path[:-len(".json")] + ".cos.npy"):
        logger.warning("%s có nhưng thiếu file .cos.npy; tính lại", path)
        return None
    with open(path, encoding="utf-8") as f:
        old = json.load(f)
    if old.get("key") == key:
        return old
    logger.warning("%s đã có nhưng khóa khác; tính lại và ghi đè (cũ %s, mới %s)", path, old.get("key"), key)
    return None


def write_json(path, payload):
    temporary = "%s.tmp-%d" % (path, os.getpid())
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(temporary, path)


def evaluate_model(model_name, dataset_names, config, data_config, out_dir):
    model_cfg = config["models"][model_name]
    spec = encoder_spec(model_cfg)
    loaded = {name: load_dataset(name, config["datasets"][name], data_config) for name in dataset_names}
    todo = []
    for name in dataset_names:
        kind = config["datasets"][name]["kind"]
        key = result_key(model_cfg, spec, loaded[name][3], kind, config)
        path = os.path.join(out_dir, "%s.%s.json" % (model_name, name))
        if existing(path, key) is not None:
            logger.info("Bỏ qua %s x %s: %s đã có cùng khóa", model_name, name, path)
        else:
            todo.append((name, kind, key, path))
    if not todo:
        return
    encoder = build_encoder(model_cfg, spec, config)
    for name, kind, key, path in todo:
        s1, s2, gold, info = loaded[name]
        unique = sorted(set(s1) | set(s2))
        over = sum(1 for s in unique if len(encoder.tokenizer(s)["input_ids"]) > config["max_length"])
        if over:
            logger.warning("%s x %s: %d/%d câu dài hơn %d token -> bị cắt (pooler: encode.py cắt cuối; prompt: "
                           "PromptEncoder cắt câu, giữ template)", model_name, name, over, len(unique),
                           config["max_length"])
        vectors = encoder.encode(unique, batch_size=config["batch_size"])
        row = {s: i for i, s in enumerate(unique)}
        cosine = cosine_pairs(vectors[[row[s] for s in s1]], vectors[[row[s] for s in s2]])
        value = metric(kind, cosine, gold)
        low, high, std = bootstrap(kind, cosine, gold, config["bootstrap"])
        np.save(path[:-len(".json")] + ".cos.npy", cosine)
        result = dict(key=key, model_name=model_name, dataset=name, kind=kind,
                      metric="spearman_x100" if kind == "sts" else "average_precision_x100",
                      n_pairs=len(gold), n_unique_sentences=len(unique), n_sentences_over_max_length=over,
                      n_truncated_by_prompt_encoder=getattr(encoder, "truncated", None),
                      value=value, ci_low=low, ci_high=high, bootstrap_std=std,
                      utc_time=provenance.utc_now(), code=provenance.code_commit(), host=socket.gethostname(),
                      device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                      cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                      transformers=transformers.__version__, python=sys.executable)
        write_json(path, result)
        logger.info("%s x %s: %s = %.2f [%.2f, %.2f] (n=%d)", model_name, name, result["metric"], value, low,
                    high, len(gold))
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_validation(config, data_config, out_dir):
    check = config["validation"]
    evaluate_model(check["model"], [check["dataset"]], config, data_config, out_dir)
    with open(os.path.join(out_dir, "%s.%s.json" % (check["model"], check["dataset"])), encoding="utf-8") as f:
        ours = json.load(f)["value"]
    diff = ours - check["senteval_value"]
    passed = abs(diff) <= check["tolerance"]
    write_json(os.path.join(out_dir, "validation.json"),
               dict(check, ours=ours, diff=diff, passed=passed, utc_time=provenance.utc_now()))
    logger.info("Kiểm tra script: %s x %s = %.4f vs SentEval %.2f (diff %+.4f, ngưỡng %.2f) -> %s", check["model"],
                check["dataset"], ours, check["senteval_value"], diff, check["tolerance"],
                "ĐẠT" if passed else "KHÔNG ĐẠT")
    return passed


def write_summary(config, out_dir, summary_path):
    rows = []
    for model_name in config["models"]:
        for name in config["datasets"]:
            path = os.path.join(out_dir, "%s.%s.json" % (model_name, name))
            if not os.path.isfile(path):
                logger.warning("summary: chưa có kết quả %s x %s (%s), bỏ khỏi summary.csv", model_name, name, path)
                continue
            with open(path, encoding="utf-8") as f:
                r = json.load(f)
            reference = config["datasets"][name].get("senteval_reference", {}).get(model_name)
            rows.append(dict(run_id=config["run_id"], model=model_name, dataset=name, metric=r["metric"],
                             n_pairs=r["n_pairs"], value="%.2f" % r["value"], ci95_low="%.2f" % r["ci_low"],
                             ci95_high="%.2f" % r["ci_high"],
                             senteval_value="" if reference is None else "%.2f" % reference["value"],
                             diff_vs_senteval="" if reference is None else "%+.2f" % (r["value"] - reference["value"]),
                             source=path))
    temporary = "%s.tmp-%d" % (summary_path, os.getpid())
    with open(temporary, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["run_id"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, summary_path)
    for row in rows:
        logger.info("%-14s %-24s %s %s [%s, %s] n=%s %s", row["model"], row["dataset"], row["metric"], row["value"],
                    row["ci95_low"], row["ci95_high"], row["n_pairs"],
                    ("SentEval %s (%s)" % (row["senteval_value"], row["diff_vs_senteval"]))
                    if row["senteval_value"] else "")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument("--models", help="danh sách tên model, cách bởi dấu phẩy (mặc định: tất cả trong config)")
    parser.add_argument("--datasets", help="danh sách tên bộ, cách bởi dấu phẩy (mặc định: tất cả trong config)")
    options = parser.parse_args()
    with open(options.config, encoding="utf-8") as f:
        config = json.load(f)
    with open(config["data_config"], encoding="utf-8") as f:
        data_config = json.load(f)
    models = options.models.split(",") if options.models else list(config["models"])
    datasets = options.datasets.split(",") if options.datasets else list(config["datasets"])
    unknown = [m for m in models if m not in config["models"]] + [d for d in datasets if d not in config["datasets"]]
    if unknown:
        raise ValueError("Không có trong config: %s" % unknown)
    out_dir = os.path.join(os.path.abspath(options.exp_dir), "results")
    os.makedirs(out_dir, exist_ok=True)

    if any(d != config["validation"]["dataset"] for d in datasets):
        if not check_validation(config, data_config, out_dir):
            logger.error("Script chưa đạt kiểm tra STS-B: DỪNG, không chạy bộ mới. Xem %s",
                         os.path.join(out_dir, "validation.json"))
            sys.exit(2)
    for model_name in models:
        evaluate_model(model_name, datasets, config, data_config, out_dir)
    write_summary(config, out_dir, os.path.join(os.path.abspath(options.exp_dir), "summary.csv"))
    # Kết quả đã ghi xong. Thoát luôn như encode.py: torch 1.7 có thể abort lúc tắt interpreter
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
