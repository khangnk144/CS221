"""Table 11: alignment và uniformity theo Appendix C của paper, trên STS-B test.

    python analysis_align_uniform.py --config A15.json --vectors vec.npy --out align.json

Định nghĩa chính: paper Sec. 6.3 theo Wang & Isola và Gao et al.;
Gao et al. (SimCSE, chú thích 3) lấy "STS-B pairs with a score higher than 4 as p_pos and all STS-B sentences as
p_data". alignment = trung bình ||f(x) - f(x+)||^2 trên các cặp điểm > align_min_score_exclusive (4);
uniformity = log của trung bình exp(-t ||f(x) - f(y)||^2), t = uniformity_t (2), trên các cặp câu khác dòng của
toàn bộ 2.758 câu. f đã chuẩn hóa L2. Ngưỡng và t đọc từ config.

alignment_score5 (công bố kèm): alignment trên các cặp điểm đúng bằng align_alt_score (5), định nghĩa thay thế cũ.

other_definitions được thử SAU KHI đã thấy số của checkpoint công khai, không dùng để xét đạt. Lúc dò còn
thử, và không tính lại ở đây: uniformity trên tập con theo điểm (5, > 4, >= 4, <= 4), giữa câu đầu và câu
sau, chỉ trên cặp dương, và trung bình của số mũ thay cho log của trung bình.
"""
import argparse
import json
import logging

import numpy as np

import provenance
from analysis_retrieval import corpus_vectors, load_config, load_stsb, normalize

DEFINITION = dict(
    alignment=("mean over STS-B test pairs with gold score > align_min_score_exclusive (4) of "
               "||f(x)-f(x+)||^2, f L2-normalised (Gao et al. 2021 footnote 3, followed by DiffCSE Sec. 6.3)"),
    alignment_score5=("disclosed alternative: same, on pairs with gold score == align_alt_score (5) "
                      "(alternative definition)"),
    uniformity=("log mean exp(-t ||f(x)-f(y)||^2), t = uniformity_t (2), over all pairs of distinct rows of the "
                "2758 STS-B test sentences (self-pairs excluded), f L2-normalised"),
    other_definitions="explored after the public-checkpoint numbers were seen; reference only, not used for pass",
)


def alignment(first, second, power=2):
    return float((np.linalg.norm(first - second, axis=1) ** power).mean())


def uniformity(unit, t, include_self=False):
    squared = np.maximum(2.0 - 2.0 * unit.dot(unit.T), 0.0)
    values = np.exp(-t * squared)
    if not include_self:
        values = values[np.triu_indices(len(unit), 1)]
    return float(np.log(values.mean()))


def analyze(path, vectors, config):
    head, rest, gold = load_stsb(path)
    sentences = head + rest
    settings = config["align_uniform"]
    t = settings["uniformity_t"]
    unit = normalize(corpus_vectors(vectors, len(sentences), len(config["table9_queries"])))
    first, second = unit[:len(head)], unit[len(head):]
    over_four = gold > settings["align_min_score_exclusive"]
    five = gold == settings["align_alt_score"]
    from_four = gold >= settings["align_min_score_exclusive"]
    keep = sorted({text: i for i, text in enumerate(sentences)}.values())
    return dict(
        alignment=alignment(first[over_four], second[over_four]),
        alignment_score5=alignment(first[five], second[five]),
        uniformity=uniformity(unit, t),
        positive_pairs=int(over_four.sum()),
        positive_pairs_score5=int(five.sum()),
        uniformity_sentences=len(sentences),
        other_definitions={
            "alignment, cặp điểm > 4, không bình phương": alignment(first[over_four], second[over_four], 1),
            "alignment, cặp điểm 5, không bình phương": alignment(first[five], second[five], 1),
            "alignment, cặp điểm >= 4, bình phương": alignment(first[from_four], second[from_four]),
            "uniformity, gồm cả cặp (x, x)": uniformity(unit, t, True),
            "uniformity, kho bỏ câu lặp": uniformity(unit[keep], t),
            "uniformity, chỉ câu đầu": uniformity(first, t),
            "uniformity, chỉ câu sau": uniformity(second, t),
            "uniformity, trung bình của câu đầu và câu sau": (uniformity(first, t) + uniformity(second, t)) / 2.0,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    config = load_config(options.config)
    result = analyze(config["sts_test"], np.load(options.vectors), config)
    result["provenance"] = provenance.build(
        __file__, options.vectors, dict(sts_test=config["sts_test"], config=options.config), DEFINITION)
    with open(options.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print("alignment(>4) %.4f, alignment(=5) %.4f, uniformity %.4f"
          % (result["alignment"], result["alignment_score5"], result["uniformity"]))
