"""Figure 2: phân bố cosine trên STS-B test theo 5 nhóm điểm người chấm.

    python plot_cosine_dist.py compute --config A15.json --vectors vec.npy --out cosine.json
    python plot_cosine_dist.py plot --panels "SimCSE=cosine_simcse.json" "DiffCSE=cosine_diffcse.json" --out fig.png

compute chỉ cần numpy (chạy trong env cs221-diffcse). plot cần matplotlib, env cs221-diffcse không có: chạy
bằng một python khác có matplotlib (paperkit-env), chỉ đọc JSON mà compute đã ghi; ghi kèm <out>.json
(provenance: các JSON đầu vào + sha256).
"""
import argparse
import json
import os

import numpy as np

import provenance
from analysis_retrieval import corpus_vectors, load_config, load_stsb, normalize

DEFINITION = ("cosine between the two sentences of each STS-B test pair (1379 pairs), L2-normalised vectors, "
              "grouped by floor(gold score) into 0-1, 1-2, 2-3, 3-4, 4-5 (score 5 goes to 4-5); density = "
              "Gaussian KDE with Scott bandwidth")

GROUPS = ("0-1", "1-2", "2-3", "3-4", "4-5")
# Một màu, nhạt tới đậm theo điểm người chấm
COLORS = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"


def compute(path, vectors, extra):
    head, rest, gold = load_stsb(path)
    unit = normalize(corpus_vectors(vectors, 2 * len(head), extra))
    cosine = (unit[:len(head)] * unit[len(head):]).sum(1)
    groups = np.minimum(np.floor(gold), 4).astype(int)  # điểm 5 nằm ở nhóm 4-5
    return dict(groups={name: [round(float(x), 5) for x in cosine[groups == index]]
                        for index, name in enumerate(GROUPS)})


def density(values, grid):
    """Kernel Gauss, bề rộng theo quy tắc Scott."""
    values = np.asarray(values)
    if len(values) < 2:
        return np.zeros_like(grid)
    width = max(values.std(ddof=1) * len(values) ** -0.2, 0.005)
    scaled = (grid[:, None] - values[None, :]) / width
    return np.exp(-0.5 * scaled ** 2).sum(1) / (len(values) * width * np.sqrt(2 * np.pi))


def plot(panels, output):
    """panels: [(tiêu đề, dict của compute)]; hai cột, SimCSE bên trái và DiffCSE bên phải."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Trục từ 0 như paper; có cosine âm thì mở rộng sang trái, không cắt mất phần đó
    lowest = min([0.0] + [min(v) for _, data in panels for v in data["groups"].values() if v])
    grid = np.linspace(lowest, 1, 401)
    curves = [[density(data["groups"][name], grid) for name in GROUPS] for _, data in panels]
    height = max(curve.max() for group in curves for curve in group) or 1.0
    rows = (len(panels) + 1) // 2
    figure, axes = plt.subplots(rows, 2, figsize=(10, 3.4 * rows), squeeze=False, sharex=True)
    figure.patch.set_facecolor(SURFACE)
    for axis in axes.flat:
        axis.set_visible(False)
    for (title, data), group, axis in zip(panels, curves, axes.flat):
        axis.set_visible(True)
        axis.set_facecolor(SURFACE)
        for index, (curve, color) in enumerate(zip(group, COLORS)):
            base = len(GROUPS) - 1 - index  # nhóm 0-1 ở trên cùng như trong paper
            top = base + 1.2 * curve / height
            axis.fill_between(grid, base, top, color=color, linewidth=0, zorder=index)
            axis.plot(grid, top, color=SURFACE, linewidth=1.2, zorder=index)
            axis.text(lowest - 0.02, base + 0.05, GROUPS[index], ha="right", va="bottom",
                      color=INK, fontsize=10)
        axis.set_title(title, color=INK, fontsize=11, loc="left")
        axis.set_xlim(lowest, 1)
        axis.set_ylim(0, len(GROUPS) + 0.4)
        axis.set_yticks([])
        axis.tick_params(colors=MUTED, labelbottom=True)
        axis.set_xlabel("cosine giữa hai câu", color=MUTED)
        for side in ("left", "right", "top"):
            axis.spines[side].set_visible(False)
    figure.suptitle("STS-B test: phân bố cosine theo điểm người chấm (0-5)", color=INK)
    figure.tight_layout(rect=(0, 0, 1, 0.94 if rows == 1 else 0.96))
    figure.savefig(output, dpi=150, facecolor=SURFACE)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("compute", "plot"))
    parser.add_argument("--config", help="compute: config A15 (đường dẫn STS-B test, truy vấn Table 9)")
    parser.add_argument("--vectors", help="compute: file vector của encode.py")
    parser.add_argument("--panels", nargs="+", metavar="TIÊU_ĐỀ=JSON", help="plot: JSON do compute ghi")
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    if options.action == "compute":
        if not (options.config and options.vectors):
            parser.error("compute cần --config và --vectors")
        config = load_config(options.config)
        result = compute(config["sts_test"], np.load(options.vectors), len(config["table9_queries"]))
        result["pairs_per_group"] = {name: len(values) for name, values in result["groups"].items()}
        result["provenance"] = provenance.build(
            __file__, options.vectors, dict(sts_test=config["sts_test"], config=options.config), DEFINITION)
        with open(options.out, "w") as f:
            json.dump(result, f)
    else:
        if not options.panels:
            parser.error("plot cần --panels")
        panels, sources = [], {}
        for item in options.panels:
            title, path = item.split("=", 1)
            with open(path) as f:
                panels.append((title, json.load(f)))
            sources[title] = provenance.file_entry(path)
        plot(panels, options.out)
        with open(options.out + ".json", "w") as f:
            json.dump(dict(figure=provenance.file_entry(options.out), panels=sources, definition=DEFINITION,
                           script=os.path.abspath(__file__), utc_time=provenance.utc_now(),
                           code=provenance.code_commit()), f, indent=2)
        print("Figure 2 -> " + options.out)
