"""Table 9 và 10: ví dụ retrieval và recall@1/5/10 (mục 6.1, 6.2 của paper).

    python analysis_retrieval.py --config A15.json --write-sentences cau.txt
    python encode.py --model <checkpoint> --input cau.txt --output vec.npy
    python analysis_retrieval.py --config A15.json --vectors vec.npy --out retrieval.json

Truy vấn Table 9, điểm cặp dương, các k đọc từ config (code/configs/); file STS-B test cũng lấy từ config.

Định nghĩa chính: kho là đủ 2.758 dòng của STS-B test
("all the 2758 sentences"); mỗi cặp trong 97 cặp điểm 5 hỏi cả hai chiều, 194 truy vấn; mỗi truy vấn loại MỌI
dòng có cùng chữ với nó (Table 9 không có bản sao của truy vấn); trúng khi có một dòng cùng chữ với câu kia trong
top-k ("whether the other sentence is in the top-k"). Định nghĩa này CHỌN TỪ CHỮ CỦA PAPER, KHÔNG MÙ: số của nó
đã được thấy trong các cách khác mà script Kaggle in ra. File kết quả ghi rõ điều này.

recall_row_level (công bố kèm): như trên nhưng chỉ loại đúng dòng của truy vấn và trúng khi đúng dòng của câu kia
có trong top-k. Bị chi phối bởi câu lặp và hòa điểm ~1e-13, nên phụ thuộc phần cứng.

other_definitions: các cách khác đã thử SAU KHI thấy số của checkpoint công khai; chỉ để tham khảo.
"""
import argparse
import itertools
import json
import logging

import numpy as np

import provenance

logger = logging.getLogger("analysis_retrieval")

EXCLUDED = {"none": "không loại truy vấn", "row": "loại dòng truy vấn", "text": "loại câu truy vấn"}
HIT = {"row": "trúng theo dòng", "text": "trúng theo chữ"}
CORPUS = {"all": "kho giữ câu lặp", "unique": "kho bỏ câu lặp"}
MAIN = dict(excluded="text", hit="text", corpus="all")
ROW_LEVEL = dict(excluded="row", hit="row", corpus="all")
DEFINITION = dict(
    main=("corpus = all 2758 STS-B test rows (duplicates kept); queries = both sentences of every pair with "
          "gold score == positive_score (194 for 97 pairs); for each query every row whose text equals the "
          "query text is excluded; hit@k = any row whose text equals the other sentence's text is in the top-k "
          "by cosine. Chosen from the paper text (Sec. 6.2), NOT blind: this variant's number had already been "
          "seen among the Kaggle script's alternative definitions."),
    row_level=("disclosed alternative: same corpus and queries; only the query's own row is excluded; hit@k = "
               "the exact row of the other sentence is in the top-k. Dominated by duplicate sentences and "
               "~1e-13 cosine ties, hence hardware dependent."),
    other_definitions="explored after the public-checkpoint numbers were seen; reference only, not used for pass",
    examples=("Table 9: top-3 distinct texts (case- and space-insensitive) by cosine over the 2758 rows, the "
              "query's own text excluded"),
)


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_stsb(path):
    """Trả về (câu đầu, câu sau, điểm), tách từ giống SentEval."""
    first, second, gold = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            cells = line.strip().split("\t")
            first.append(" ".join(cells[5].split()))
            second.append(" ".join(cells[6].split()))
            gold.append(float(cells[4]))
    return first, second, np.array(gold)


def corpus_vectors(vectors, size, extra):
    """File vector gồm `size` câu của kho, tiếp theo là `extra` truy vấn của Table 9."""
    if len(vectors) != size + extra:
        raise ValueError("Số vector %d, cần %d câu của kho + %d truy vấn" % (len(vectors), size, extra))
    return vectors[:size]


def normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def positive_queries(gold, score):
    count = len(gold)
    pairs = np.where(gold == score)[0]
    return [(i, i + count) for i in pairs], [(i + count, i) for i in pairs]


def recall(similarity, sentences, queries, ks, excluded, hit, corpus):
    text = np.array(sentences)
    first_row = {}
    for index, sentence in enumerate(sentences):
        first_row.setdefault(sentence, index)
    distinct = np.zeros(len(text), bool)
    distinct[list(first_row.values())] = True
    hits = [0] * len(ks)
    for query, answer in queries:
        allowed = distinct.copy() if corpus == "unique" else np.ones(len(text), bool)
        own, wanted = query, answer
        if corpus == "unique":
            own, wanted = first_row[sentences[query]], first_row[sentences[answer]]
        if excluded == "row":
            allowed[own] = False
        elif excluded == "text":
            allowed[text == text[query]] = False
        scores = np.where(allowed, similarity[query], -np.inf)
        ranking = np.argsort(-scores, kind="mergesort")[:max(ks)]
        for position, k in enumerate(ks):
            top = ranking[:k]
            hits[position] += int(wanted in top if hit == "row" else text[answer] in text[top])
    total = len(queries)
    return dict(ks=list(ks), hits=hits, total=total, percent=[round(100.0 * h / total, 2) for h in hits],
                excluded=excluded, hit=hit, corpus=corpus)


def other_definitions(similarity, sentences, forward, backward, ks):
    """Thử sau khi đã thấy số, không dùng để xét đạt."""
    found = {}
    for excluded, hit, corpus in itertools.product(EXCLUDED, HIT, CORPUS):
        if dict(excluded=excluded, hit=hit, corpus=corpus) not in (MAIN, ROW_LEVEL):
            name = "194 truy vấn, %s, %s, %s" % (EXCLUDED[excluded], HIT[hit], CORPUS[corpus])
            found[name] = recall(similarity, sentences, forward + backward, ks, excluded, hit, corpus)
    found["97 truy vấn, câu đầu tìm câu sau, định nghĩa chính"] = recall(similarity, sentences, forward, ks, **MAIN)
    found["97 truy vấn, câu sau tìm câu đầu, định nghĩa chính"] = recall(similarity, sentences, backward, ks, **MAIN)
    return found


def examples(unit_corpus, unit_queries, sentences, table9_queries):
    """Table 9. Chỉ truy vấn 1 có sẵn trong kho, hai câu kia là câu tự viết nên phải encode riêng."""
    squashed = [text.lower().replace(" ", "") for text in sentences]
    found = []
    for query, vector in zip(table9_queries, unit_queries):
        scores = unit_corpus.dot(vector)
        key = query.lower().replace(" ", "")
        top, seen = [], {key}
        for index in np.argsort(-scores, kind="mergesort"):
            if squashed[index] not in seen:
                seen.add(squashed[index])
                top.append(dict(text=sentences[index], cosine=float(scores[index])))
            if len(top) == 3:
                break
        found.append(dict(query=query, in_corpus=key in squashed, top=top))
    return found


def analyze(path, vectors, config):
    first, second, gold = load_stsb(path)
    sentences = first + second
    table9_queries = config["table9_queries"]
    ks = config["retrieval"]["ks"]
    corpus_vectors(vectors, len(sentences), len(table9_queries))
    everything = normalize(vectors)
    unit, queries = everything[:len(sentences)], everything[len(sentences):]
    similarity = unit.dot(unit.T)
    forward, backward = positive_queries(gold, config["retrieval"]["positive_score"])
    identical = sum(sentences[q] == sentences[a] for q, a in forward)
    if identical:
        logger.warning("%d cặp dương có hai câu giống hệt nhau: định nghĩa chính loại cả câu trả lời, các "
                       "truy vấn đó không bao giờ trúng", identical)
    return dict(
        corpus=len(sentences), positive_pairs=len(forward), queries=len(forward) + len(backward),
        identical_positive_pairs=identical,
        recall=recall(similarity, sentences, forward + backward, ks, **MAIN),
        recall_row_level=recall(similarity, sentences, forward + backward, ks, **ROW_LEVEL),
        other_definitions=other_definitions(similarity, sentences, forward, backward, ks),
        examples=examples(unit, queries, sentences, table9_queries),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--write-sentences")
    parser.add_argument("--vectors")
    parser.add_argument("--out")
    options = parser.parse_args()
    config = load_config(options.config)
    if options.write_sentences:
        head, rest, _ = load_stsb(config["sts_test"])
        with open(options.write_sentences, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(head + rest + config["table9_queries"]) + "\n")
    else:
        result = analyze(config["sts_test"], np.load(options.vectors), config)
        result["provenance"] = provenance.build(
            __file__, options.vectors, dict(sts_test=config["sts_test"], config=options.config), DEFINITION)
        with open(options.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(json.dumps(dict(main=result["recall"]["percent"], row_level=result["recall_row_level"]["percent"])))
