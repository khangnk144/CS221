"""D12: eval checkpoint trên ViSTS (anti-ai/ViSTS, 7 bộ test tiếng Việt) + trung bình 7 bộ.

    python eval_vists.py --config ../configs/D12_vists_existing.json --exp-dir <thư mục experiment> \
        [--models a,b] [--datasets x,y]

Dùng lại nguyên cách của eval_new_datasets.py (D11, đã kiểm tra với SentEval): đọc bộ, encode (pooler hoặc
PromptBERT theo config từng model), Spearman x100 giữa cosine và gold, bootstrap 95% (config["bootstrap"]),
kiểm tra STS-B test tiếng Anh với SentEval trước khi chạy bộ mới (config["validation"]), kết quả
từng cặp (model, bộ) ở results/<model>.<bộ>.json + .cos.npy, chạy lại thì bỏ qua kết quả đã có cùng khóa.
Thêm ở đây: results/<model>.vists_avg.json = trung bình Spearman của các bộ trong config["average_over"];
khoảng tin cậy của trung bình = percentile của trung bình các bản bootstrap từng bộ (mỗi bộ lấy lại độc lập, đúng
các lần lấy lại đã dùng cho CI của bộ đó; script kiểm tra lại CI từng bộ khớp file kết quả). Ghi summary.csv
(dạng dài) và table.md (model x bộ). Không chuẩn hóa Unicode: 7 file ViSTS @ 2368879 đều đã là NFC (đã kiểm tra
2026-12-03); câu chỉ được ' '.join(câu.split()) như SentEval.
"""
import argparse
import csv
import json
import logging
import os
import sys

import numpy as np

import eval_new_datasets as end
import provenance

logger = logging.getLogger("eval_vists")
AVG = "vists_avg"


def bootstrap_values(kind, cosine, gold, settings):
    """Đúng các lần lấy lại của eval_new_datasets.bootstrap (cùng seed, cùng thứ tự gọi RandomState)."""
    rng = np.random.RandomState(settings["seed"])
    n = len(gold)
    return np.array([end.metric(kind, cosine[idx], gold[idx])
                     for idx in (rng.randint(0, n, n) for _ in range(settings["resamples"]))])


def average(config, data_config, out_dir, model_name):
    """Trung bình các bộ average_over cho một model; thiếu bộ nào thì ghi log và không ghi file trung bình."""
    settings = config["bootstrap"]
    alpha = (1.0 - settings["ci"]) / 2.0
    parts, values, replicates = {}, [], []
    for name in config["average_over"]:
        path = os.path.join(out_dir, "%s.%s.json" % (model_name, name))
        if not os.path.isfile(path):
            logger.warning("Trung bình ViSTS của %s: thiếu %s -> không tính %s", model_name, path, AVG)
            return None
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        parts[name] = dict(path=path, sha256=provenance.sha256(path))
        values.append(r["value"])
    out = os.path.join(out_dir, "%s.%s.json" % (model_name, AVG))
    key = dict(parts=parts, bootstrap=settings, code_sha256=provenance.sha256(os.path.abspath(__file__)))
    if os.path.isfile(out):
        with open(out, encoding="utf-8") as f:
            if json.load(f).get("key") == key:
                logger.info("Bỏ qua %s x %s: %s đã có cùng khóa", model_name, AVG, out)
                return out
    for name in config["average_over"]:
        path = parts[name]["path"]
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        cosine = np.load(path[:-len(".json")] + ".cos.npy")
        _, _, gold, info = end.load_dataset(name, config["datasets"][name], data_config)
        if r["key"]["data"]["sha256"] != info["sha256"] or len(gold) != len(cosine):
            raise ValueError("%s: file bộ dữ liệu hoặc số cặp khác lúc tính kết quả (%s)" % (path, info))
        b = bootstrap_values(r["kind"], cosine, gold, settings)
        if np.isnan(b).any():
            raise ValueError("%s: bootstrap có NaN; CI trung bình không hợp lệ" % path)
        low, high = np.percentile(b, 100 * alpha), np.percentile(b, 100 * (1 - alpha))
        if not (np.isclose(low, r["ci_low"]) and np.isclose(high, r["ci_high"])):
            raise ValueError("%s: tính lại bootstrap ra [%.4f, %.4f], file ghi [%.4f, %.4f] -> lấy lại không khớp"
                             % (path, low, high, r["ci_low"], r["ci_high"]))
        replicates.append(b)
    mean_boot = np.mean(replicates, axis=0)
    result = dict(key=key, model_name=model_name, dataset=AVG, kind="sts", metric="mean_spearman_x100",
                  n_sets=len(values), sets=config["average_over"], set_values=dict(zip(config["average_over"], values)),
                  value=float(np.mean(values)), ci_low=float(np.percentile(mean_boot, 100 * alpha)),
                  ci_high=float(np.percentile(mean_boot, 100 * (1 - alpha))), bootstrap_std=float(mean_boot.std(ddof=1)),
                  ci_method="percentile of the mean of per-set bootstrap replicates (sets resampled independently)",
                  utc_time=provenance.utc_now(), code=provenance.code_commit())
    end.write_json(out, result)
    logger.info("%s x %s: %.2f [%.2f, %.2f]", model_name, AVG, result["value"], result["ci_low"], result["ci_high"])
    return out


def write_summary(config, out_dir, exp_dir):
    names = list(config["datasets"]) + [AVG]
    rows, table = [], {}
    for model_name in config["models"]:
        for name in names:
            path = os.path.join(out_dir, "%s.%s.json" % (model_name, name))
            if not os.path.isfile(path):
                logger.warning("summary: chưa có kết quả %s x %s (%s), bỏ khỏi summary", model_name, name, path)
                continue
            with open(path, encoding="utf-8") as f:
                r = json.load(f)
            m = config["models"][model_name]
            rows.append(dict(run_id=config["run_id"], model=model_name, model_path=m["path"],
                             encoder=m.get("pooler", m["encoder"]), dataset=name, metric=r["metric"],
                             n_pairs=r.get("n_pairs", ""), value="%.2f" % r["value"], ci95_low="%.2f" % r["ci_low"],
                             ci95_high="%.2f" % r["ci_high"], source=path))
            table.setdefault(model_name, {})[name] = "%.2f [%.2f, %.2f]" % (r["value"], r["ci_low"], r["ci_high"])
    summary = os.path.join(exp_dir, "summary.csv")
    temporary = "%s.tmp-%d" % (summary, os.getpid())
    with open(temporary, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["run_id"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, summary)
    columns = config["average_over"] + [AVG]
    lines = ["# %s: Spearman x100 [95%% bootstrap CI], cosine of sentence vectors" % config["run_id"], "",
             "Source files: %s/<model>.<dataset>.json" % out_dir, "",
             "| model | encoder | " + " | ".join(columns) + " |", "|" + "---|" * (len(columns) + 2)]
    for model_name, cells in table.items():
        m = config["models"][model_name]
        lines.append("| %s | %s | " % (model_name, m.get("pooler", m["encoder"]))
                     + " | ".join(cells.get(c, "missing") for c in columns) + " |")
    temporary = os.path.join(exp_dir, "table.md.tmp-%d" % os.getpid())
    with open(temporary, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(temporary, os.path.join(exp_dir, "table.md"))
    logger.info("Đã ghi %s và %s", summary, os.path.join(exp_dir, "table.md"))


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
    exp_dir = os.path.abspath(options.exp_dir)
    out_dir = os.path.join(exp_dir, "results")
    os.makedirs(out_dir, exist_ok=True)

    if any(d != config["validation"]["dataset"] for d in datasets):
        if not end.check_validation(config, data_config, out_dir):
            logger.error("Script chưa đạt kiểm tra STS-B: DỪNG, không chạy ViSTS. Xem %s",
                         os.path.join(out_dir, "validation.json"))
            sys.exit(2)
    for model_name in models:
        end.evaluate_model(model_name, datasets, config, data_config, out_dir)
        average(config, data_config, out_dir, model_name)
    write_summary(config, out_dir, exp_dir)
    # Như eval_new_datasets.py: thoát luôn, torch 1.7 có thể abort lúc tắt interpreter
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
