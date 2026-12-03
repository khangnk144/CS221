# A15 — paper Tables 9, 10, 11 (public checkpoints, eval only)

Generated 2026-11-30T19:13:53+00:00 by `/AIClub_NAS/WorkingSpace/Personal/core_baotg/khang/CS221/code/scripts/run_analysis.py`. Diff = ours − paper. Every number is read from the JSON named in the Source column (provenance block inside).

## Table 10 — retrieval recall@1/5/10 (%)

**Main definition (chosen from the paper text, NOT blind — this variant's number had already been seen among the Kaggle script's alternatives):** corpus = all 2758 STS-B test rows, 194 queries (both directions of the 97 score-5 pairs), every row with the query's text excluded, hit = any row with the other sentence's text in the top-k. **Row-level (disclosed alternative):** only the query's own row excluded, hit = the exact row of the other sentence (dominated by duplicate rows and ~1e-13 ties; hardware dependent).

| Model | Pooler | | @1 | @5 | @10 | Source |
|---|---|---|---:|---:|---:|---|
| Avg. BERT (bert_first_last) | avg_first_last | paper | n/a | n/a | n/a | diffCSE.pdf Table 10 |
| | | ours (main) | 74.23 | 91.75 | 94.85 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/retrieval_bert_first_last.json` |
| | | diff (main) | n/a | n/a | n/a | |
| | | ours (row-level) | 61.34 | 89.18 | 93.30 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/retrieval_bert_first_last.json` |
| | | diff (row-level) | n/a | n/a | n/a | |
| SimCSE (simcse_bert) | cls_before_pooler | paper | 77.84 | 92.78 | 95.88 | diffCSE.pdf Table 10 |
| | | ours (main) | 76.29 | 92.27 | 98.45 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/retrieval_simcse_bert.json` |
| | | diff (main) | -1.55 | -0.51 | +2.57 | |
| | | ours (row-level) | 62.89 | 89.69 | 95.36 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/retrieval_simcse_bert.json` |
| | | diff (row-level) | -14.95 | -3.09 | -0.52 | |
| DiffCSE (diffcse_bert) | cls_before_pooler | paper | 78.87 | 95.36 | 97.42 | diffCSE.pdf Table 10 |
| | | ours (main) | 79.90 | 95.36 | 97.42 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/retrieval_diffcse_bert.json` |
| | | diff (main) | +1.03 | +0.00 | +0.00 | |
| | | ours (row-level) | 63.40 | 92.27 | 96.39 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/retrieval_diffcse_bert.json` |
| | | diff (row-level) | -15.47 | -3.09 | -1.03 | |

## Table 11 — alignment and uniformity (STS-B test)

**Main:** alignment on pairs with gold score > 4 (Gao et al. footnote 3, followed by DiffCSE Sec. 6.3); uniformity t = 2 over all 2758 sentences (self-pairs excluded). **Alternative (disclosed):** alignment on pairs with score = 5.

| Model | Pooler | | Alignment (>4, main) | Alignment (=5, alt.) | Uniformity | Source |
|---|---|---|---:|---:|---:|---|
| Avg. BERT (bert_first_last) | avg_first_last | paper | 0.172 | 0.172 | -1.468 | diffCSE.pdf Table 11 |
| | | ours | 0.1716 | 0.1609 | -1.4681 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/align_uniform_bert_first_last.json` |
| | | diff | -0.0004 | -0.0111 | -0.0001 | |
| | | pairs | 231 | 97 | 2758 sentences | |
| SimCSE (simcse_bert) | cls_before_pooler | paper | 0.177 | 0.177 | -2.313 | diffCSE.pdf Table 11 |
| | | ours | 0.2131 | 0.1911 | -2.6178 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/align_uniform_simcse_bert.json` |
| | | diff | +0.0361 | +0.0141 | -0.3048 | |
| | | pairs | 231 | 97 | 2758 sentences | |
| DiffCSE (diffcse_bert) | cls_before_pooler | paper | 0.097 | 0.097 | -1.438 | diffCSE.pdf Table 11 |
| | | ours | 0.0967 | 0.0831 | -1.4593 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/align_uniform_diffcse_bert.json` |
| | | diff | -0.0003 | -0.0139 | -0.0213 | |
| | | pairs | 231 | 97 | 2758 sentences | |

## Table 9 — retrieved top-3 (distinct texts, query text excluded)

✓ = same text as the paper's entry at that rank (case/space/apostrophe-insensitive); ∈ = in the paper's top-3 at another rank.

### Avg. BERT (bert_first_last, avg_first_last) — source `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/retrieval_bert_first_last.json`

| Query | Rank | Paper | Ours | Cosine | Match |
|---|---:|---|---|---:|---|
| you can do it, too. (in corpus) | 1 | n/a | you can use it , too . | 0.9300 | n/a |
|  | 2 | n/a | yes , you can do it . | 0.8878 | n/a |
|  | 3 | n/a | can you do it ? | 0.8439 | n/a |
| this is not a problem. | 1 | n/a | this is a big problem . | 0.8905 | n/a |
|  | 2 | n/a | this is a difficult one . | 0.8377 | n/a |
|  | 3 | n/a | this is a problem that the professor has to deal with . | 0.8162 | n/a |
| i think that is not a bad idea. | 1 | n/a | i do not think it 's a good idea . | 0.9050 | n/a |
|  | 2 | n/a | it is not a good idea . | 0.8923 | n/a |
|  | 3 | n/a | i think it 's a bad idea . | 0.8833 | n/a |

### SimCSE (simcse_bert, cls_before_pooler) — source `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/retrieval_simcse_bert.json`

| Query | Rank | Paper | Ours | Cosine | Match |
|---|---:|---|---|---:|---|
| you can do it, too. (in corpus) | 1 | you can use it, too. | can you do it ? | 0.7984 | ∈ |
|  | 2 | can you do it? | can you do this ? | 0.7867 | ✗ |
|  | 3 | yes, you can do it. | you can use it , too . | 0.7841 | ∈ |
| this is not a problem. | 1 | this is a big problem. | this is a big problem . | 0.8058 | ✓ |
|  | 2 | you have a problem. | i don 't see why that should be a problem . | 0.7828 | ∈ |
|  | 3 | i don 't see why that should be a problem. | i don 't see why this could be a problem . | 0.7725 | ✗ |
| i think that is not a bad idea. | 1 | i do not think it's a good idea. | it is not a good idea . | 0.8881 | ∈ |
|  | 2 | it's not a good idea . | this is not a good idea . | 0.8872 | ✗ |
|  | 3 | it is not a good idea . | i think it 's a bad idea . | 0.8828 | ✗ |

### DiffCSE (diffcse_bert, cls_before_pooler) — source `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A15-public-analysis/outputs/retrieval_diffcse_bert.json`

| Query | Rank | Paper | Ours | Cosine | Match |
|---|---:|---|---|---:|---|
| you can do it, too. (in corpus) | 1 | yes, you can do it. | yes , you can do it . | 0.9233 | ✓ |
|  | 2 | you can use it, too. | can you do it ? | 0.9099 | ∈ |
|  | 3 | can you do it? | you can use it , too . | 0.9098 | ∈ |
| this is not a problem. | 1 | i don 't see why this could be a problem. | i don 't see why this could be a problem . | 0.9184 | ✓ |
|  | 2 | i don 't see why that should be a problem. | i don 't see why that should be a problem . | 0.9073 | ✓ |
|  | 3 | this is a big problem. | you have a problem . | 0.9053 | ✗ |
| i think that is not a bad idea. | 1 | i do not think it's a good idea . | i do not think it 's a good idea . | 0.9626 | ✓ |
|  | 2 | it is not a good idea. | it is not a good idea . | 0.9513 | ✓ |
|  | 3 | but it is not a good idea. | but it is not a good idea . | 0.9492 | ✓ |

