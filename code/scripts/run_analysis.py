"""A15: Table 9, 10, 11 và Figure 2 cho các model trong config, eval only.

    python run_analysis.py --config ../configs/A15_public.json --out-dir <thư mục experiment>

Chạy bằng python của env cs221-diffcse (encode.py cần torch/transformers). Các bước:
  1. chép config vào thư mục experiment (đã có mà khác thì dừng); ghi file câu (2.758 câu + truy vấn Table 9);
  2. mỗi model: encode.py -> vectors/<name>_<pooler>_<hash>.npy, hash theo (đường dẫn model, revision, pooler);
     file đã có với cùng khóa thì encode.py bỏ qua (chạy lại được sau khi ngắt);
  3. analysis_retrieval.py, analysis_align_uniform.py, plot_cosine_dist.py compute -> outputs/*.json;
  4. bảng markdown paper / ours / diff -> outputs/tables.md;
  5. plot_cosine_dist.py plot bằng config["plot_python"] (env có matplotlib) -> outputs/figure2_cosine.png.
Lỗi ở bước nào thì dừng và báo bước đó (subprocess check=True).
"""
import argparse
import hashlib
import json
import logging
import os
import shutil
import socket
import subprocess
import sys

import provenance
from analysis_retrieval import load_config, load_stsb

logger = logging.getLogger("run_analysis")
HERE = os.path.dirname(os.path.abspath(__file__))


def run(command, log_path):
    logger.info("RUN %s  (log %s)", " ".join(command), log_path)
    with open(log_path, "a") as log:
        log.write("\n### %s %s\n" % (provenance.utc_now(), " ".join(command)))
        log.flush()
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=HERE)


def revision(model_path):
    path = os.path.join(model_path, "REVISION")
    if os.path.isfile(path):
        with open(path) as f:
            return f.read().strip()
    logger.warning("Không có %s: khóa cache vector dùng revision = null", path)
    return None


def vectors_path(directory, model):
    key = json.dumps([os.path.abspath(model["path"]), revision(model["path"]), model["pooler"]])
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    return os.path.join(directory, "%s_%s_%s.npy" % (model["name"], model["pooler"], digest))


def copy_config(config_path, out_dir):
    target = os.path.join(out_dir, "config_" + os.path.basename(config_path))
    if os.path.isfile(target):
        if provenance.sha256(target) != provenance.sha256(config_path):
            raise ValueError("%s đã có và khác %s; dùng thư mục experiment khác" % (target, config_path))
    else:
        shutil.copy(config_path, target)
    return target


def gpu_info():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        lines = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
            text=True).strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        logger.exception("nvidia-smi lỗi; meta ghi gpu = null")
        return dict(cuda_visible_devices=visible, gpu=None)
    chosen = [line for line in lines if visible is not None and line.split(",")[0].strip() == visible]
    return dict(cuda_visible_devices=visible, cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"),
                gpu=chosen[0] if chosen else lines)


def write_meta(out_dir, config_path):
    import torch
    import transformers
    meta = dict(utc_time=provenance.utc_now(), host=socket.gethostname(), command=sys.argv,
                code=provenance.code_commit(), python=sys.executable, torch=torch.__version__,
                transformers=transformers.__version__, config=provenance.file_entry(config_path),
                **gpu_info())
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def number(value, digits):
    return "n/a" if value is None else "%.*f" % (digits, value)


def diff(ours, paper, digits):
    return "n/a" if paper is None else "%+.*f" % (digits, ours - paper)


def squash(text):
    return text.lower().replace(" ", "").replace("’", "'")


def tables(config, results):
    paper = config["paper"]
    ks = config["retrieval"]["ks"]
    lines = ["# A15 — paper Tables 9, 10, 11 (public checkpoints, eval only)", "",
             "Generated %s by `%s`. Diff = ours − paper. Every number is read from the JSON named in the "
             "Source column (provenance block inside)." % (provenance.utc_now(), os.path.abspath(__file__)), ""]

    lines += ["## Table 10 — retrieval recall@%s (%%)" % "/".join(map(str, ks)), "",
              "**Main definition (chosen from the paper text, NOT blind — this variant's number had already been "
              "seen among the Kaggle script's alternatives):** corpus = all 2758 "
              "STS-B test rows, 194 queries (both directions of the 97 score-5 pairs), every row with the "
              "query's text excluded, hit = any row with the other sentence's text in the top-k. "
              "**Row-level (disclosed alternative):** only the query's own row excluded, hit = the exact row "
              "of the other sentence (dominated by duplicate rows and ~1e-13 ties; hardware dependent).", "",
              "| Model | Pooler | | " + " | ".join("@%d" % k for k in ks) + " | Source |",
              "|---|---|---|" + "---:|" * len(ks) + "---|"]
    for model in config["models"]:
        result = results[model["name"]]["retrieval"]
        reference = paper["table10"].get(model["paper_row"])
        source = "`%s`" % results[model["name"]]["retrieval_path"]
        main, row = result["recall"]["percent"], result["recall_row_level"]["percent"]
        cells = lambda values, digits=2: " | ".join(number(v, digits) for v in values)
        lines.append("| %s (%s) | %s | paper | %s | diffCSE.pdf Table 10 |" % (
            model["paper_row"], model["name"], model["pooler"],
            cells(reference) if reference else " | ".join(["n/a"] * len(ks))))
        lines.append("| | | ours (main) | %s | %s |" % (cells(main), source))
        lines.append("| | | diff (main) | %s | |" % " | ".join(
            diff(o, p, 2) for o, p in zip(main, reference or [None] * len(ks))))
        lines.append("| | | ours (row-level) | %s | %s |" % (cells(row), source))
        lines.append("| | | diff (row-level) | %s | |" % " | ".join(
            diff(o, p, 2) for o, p in zip(row, reference or [None] * len(ks))))
    lines.append("")

    lines += ["## Table 11 — alignment and uniformity (STS-B test)", "",
              "**Main:** alignment on pairs with gold score > %g (Gao et al. footnote 3, followed by DiffCSE Sec. 6.3); "
              "uniformity t = %g over all 2758 sentences (self-pairs excluded). "
              "**Alternative (disclosed):** alignment on pairs with score = %g." % (
                  config["align_uniform"]["align_min_score_exclusive"], config["align_uniform"]["uniformity_t"],
                  config["align_uniform"]["align_alt_score"]), "",
              "| Model | Pooler | | Alignment (>4, main) | Alignment (=5, alt.) | Uniformity | Source |",
              "|---|---|---|---:|---:|---:|---|"]
    for model in config["models"]:
        result = results[model["name"]]["align_uniform"]
        reference = paper["table11"].get(model["paper_row"], {})
        pa, pu = reference.get("alignment"), reference.get("uniformity")
        lines.append("| %s (%s) | %s | paper | %s | %s | %s | diffCSE.pdf Table 11 |" % (
            model["paper_row"], model["name"], model["pooler"], number(pa, 3), number(pa, 3), number(pu, 3)))
        lines.append("| | | ours | %.4f | %.4f | %.4f | `%s` |" % (
            result["alignment"], result["alignment_score5"], result["uniformity"],
            results[model["name"]]["align_uniform_path"]))
        lines.append("| | | diff | %s | %s | %s | |" % (
            diff(result["alignment"], pa, 4), diff(result["alignment_score5"], pa, 4),
            diff(result["uniformity"], pu, 4)))
        lines.append("| | | pairs | %d | %d | %d sentences | |" % (
            result["positive_pairs"], result["positive_pairs_score5"], result["uniformity_sentences"]))
    lines.append("")

    lines += ["## Table 9 — retrieved top-3 (distinct texts, query text excluded)", "",
              "✓ = same text as the paper's entry at that rank (case/space/apostrophe-insensitive); "
              "∈ = in the paper's top-3 at another rank.", ""]
    for model in config["models"]:
        reference = paper["table9"].get(model["paper_row"])
        examples = results[model["name"]]["retrieval"]["examples"]
        lines += ["### %s (%s, %s) — source `%s`" % (model["paper_row"], model["name"], model["pooler"],
                                                      results[model["name"]]["retrieval_path"]), "",
                  "| Query | Rank | Paper | Ours | Cosine | Match |", "|---|---:|---|---|---:|---|"]
        for index, example in enumerate(examples):
            expected = reference[index] if reference else [None] * 3
            for rank, (want, got) in enumerate(zip(expected, example["top"]), 1):
                if want is None:
                    mark = "n/a"
                elif squash(want) == squash(got["text"]):
                    mark = "✓"
                elif squash(got["text"]) in {squash(text) for text in expected}:
                    mark = "∈"
                else:
                    mark = "✗"
                lines.append("| %s | %d | %s | %s | %.4f | %s |" % (
                    example["query"] + (" (in corpus)" if example["in_corpus"] else "") if rank == 1 else "",
                    rank, want or "n/a", got["text"], got["cosine"], mark))
        lines.append("")
    return "\n".join(lines)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--skip-plot", action="store_true", help="không vẽ Figure 2")
    options = parser.parse_args()
    config_path = os.path.abspath(options.config)
    out_dir = os.path.abspath(options.out_dir)
    for name in ("vectors", "outputs", "logs"):
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)
    config_copy = copy_config(config_path, out_dir)
    config = load_config(config_copy)
    write_meta(out_dir, config_copy)
    outputs, logs = os.path.join(out_dir, "outputs"), os.path.join(out_dir, "logs")

    sentences = os.path.join(outputs, "sentences.txt")
    run([sys.executable, "analysis_retrieval.py", "--config", config_copy, "--write-sentences", sentences],
        os.path.join(logs, "sentences.log"))
    head, _, _ = load_stsb(config["sts_test"])
    with open(sentences, encoding="utf-8") as f:
        count = len(f.read().splitlines())
    if count != 2 * len(head) + len(config["table9_queries"]):
        raise ValueError("%s có %d dòng, cần %d" % (sentences, count, 2 * len(head) + len(config["table9_queries"])))

    results = {}
    for model in config["models"]:
        name = model["name"]
        vectors = vectors_path(os.path.join(out_dir, "vectors"), model)
        log = os.path.join(logs, "%s.log" % name)
        run([sys.executable, "encode.py", "--model", model["path"], "--pooler", model["pooler"],
             "--input", sentences, "--output", vectors], log)
        entry = {}
        for kind, command in (
                ("retrieval", ["analysis_retrieval.py", "--vectors", vectors]),
                ("align_uniform", ["analysis_align_uniform.py", "--vectors", vectors]),
                ("cosine", ["plot_cosine_dist.py", "compute", "--vectors", vectors])):
            path = os.path.join(outputs, "%s_%s.json" % (kind, name))
            run([sys.executable] + command + ["--config", config_copy, "--out", path], log)
            with open(path, encoding="utf-8") as f:
                entry[kind] = json.load(f)
            entry[kind + "_path"] = path
        results[name] = entry

    table_path = os.path.join(outputs, "tables.md")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(tables(config, results) + "\n")
    logger.info("Bảng -> %s", table_path)

    if options.skip_plot:
        logger.warning("--skip-plot: KHÔNG vẽ Figure 2")
        return
    panels = ["%s=%s" % (model["paper_row"], results[model["name"]]["cosine_path"])
              for row in config["figure2_rows"] for model in config["models"] if model["paper_row"] == row]
    if len(panels) != len(config["figure2_rows"]):
        raise ValueError("figure2_rows %s không khớp paper_row của models" % config["figure2_rows"])
    run([config["plot_python"], "plot_cosine_dist.py", "plot", "--panels"] + panels
        + ["--out", os.path.join(outputs, "figure2_cosine.png")], os.path.join(logs, "plot.log"))


if __name__ == "__main__":
    main()
