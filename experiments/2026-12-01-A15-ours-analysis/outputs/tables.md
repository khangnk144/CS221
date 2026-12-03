# A15 — paper Tables 9, 10, 11 (public checkpoints, eval only)

Generated 2026-12-01T15:38:43+00:00 by `/AIClub_NAS/WorkingSpace/Personal/core_baotg/khang/CS221/code/scripts/run_analysis.py`. Diff = ours − paper. Every number is read from the JSON named in the Source column (provenance block inside).

## Table 10 — retrieval recall@1/5/10 (%)

**Main definition (chosen from the paper text, NOT blind — this variant's number had already been seen among the Kaggle script's alternatives):** corpus = all 2758 STS-B test rows, 194 queries (both directions of the 97 score-5 pairs), every row with the query's text excluded, hit = any row with the other sentence's text in the top-k. **Row-level (disclosed alternative):** only the query's own row excluded, hit = the exact row of the other sentence (dominated by duplicate rows and ~1e-13 ties; hardware dependent).

| Model | Pooler | | @1 | @5 | @10 | Source |
|---|---|---|---:|---:|---:|---|
| SimCSE (simcse_bert_A02) | cls_before_pooler | paper | 77.84 | 92.78 | 95.88 | diffCSE.pdf Table 10 |
| | | ours (main) | 77.84 | 94.33 | 96.39 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-01-A15-ours-analysis/outputs/retrieval_simcse_bert_A02.json` |
| | | diff (main) | +0.00 | +1.55 | +0.51 | |
| | | ours (row-level) | 63.40 | 91.24 | 95.88 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-01-A15-ours-analysis/outputs/retrieval_simcse_bert_A02.json` |
| | | diff (row-level) | -14.44 | -1.54 | +0.00 | |
| DiffCSE (diffcse_bert_A05) | cls_before_pooler | paper | 78.87 | 95.36 | 97.42 | diffCSE.pdf Table 10 |
| | | ours (main) | 78.87 | 94.85 | 96.91 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-01-A15-ours-analysis/outputs/retrieval_diffcse_bert_A05.json` |
| | | diff (main) | +0.00 | -0.51 | -0.51 | |
| | | ours (row-level) | 63.40 | 91.75 | 95.88 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-01-A15-ours-analysis/outputs/retrieval_diffcse_bert_A05.json` |
| | | diff (row-level) | -15.47 | -3.61 | -1.54 | |

## Table 11 — alignment and uniformity (STS-B test)

**Main:** alignment on pairs with gold score > 4 (Gao et al. footnote 3, followed by DiffCSE Sec. 6.3); uniformity t = 2 over all 2758 sentences (self-pairs excluded). **Alternative (disclosed):** alignment on pairs with score = 5.

| Model | Pooler | | Alignment (>4, main) | Alignment (=5, alt.) | Uniformity | Source |
|---|---|---|---:|---:|---:|---|
| SimCSE (simcse_bert_A02) | cls_before_pooler | paper | 0.177 | 0.177 | -2.313 | diffCSE.pdf Table 11 |
| | | ours | 0.1056 | 0.0971 | -1.5012 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-01-A15-ours-analysis/outputs/align_uniform_simcse_bert_A02.json` |
| | | diff | -0.0714 | -0.0799 | +0.8118 | |
| | | pairs | 231 | 97 | 2758 sentences | |
| DiffCSE (diffcse_bert_A05) | cls_before_pooler | paper | 0.097 | 0.097 | -1.438 | diffCSE.pdf Table 11 |
| | | ours | 0.0925 | 0.0790 | -1.3886 | `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-01-A15-ours-analysis/outputs/align_uniform_diffcse_bert_A05.json` |
| | | diff | -0.0045 | -0.0180 | +0.0494 | |
| | | pairs | 231 | 97 | 2758 sentences | |

## Table 9 — retrieved top-3 (distinct texts, query text excluded)

✓ = same text as the paper's entry at that rank (case/space/apostrophe-insensitive); ∈ = in the paper's top-3 at another rank.

### SimCSE (simcse_bert_A02, cls_before_pooler) — source `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-01-A15-ours-analysis/outputs/retrieval_simcse_bert_A02.json`

| Query | Rank | Paper | Ours | Cosine | Match |
|---|---:|---|---|---:|---|
| you can do it, too. (in corpus) | 1 | you can use it, too. | you can use it , too . | 0.9120 | ✓ |
|  | 2 | can you do it? | can you do it ? | 0.9068 | ✓ |
|  | 3 | yes, you can do it. | yes , you can do it . | 0.9052 | ✓ |
| this is not a problem. | 1 | this is a big problem. | i don 't see why this could be a problem . | 0.9260 | ✗ |
|  | 2 | you have a problem. | i don 't see why that should be a problem . | 0.9085 | ∈ |
|  | 3 | i don 't see why that should be a problem. | i don 't see why there should be any problem with this whatsoever . | 0.8838 | ✗ |
| i think that is not a bad idea. | 1 | i do not think it's a good idea. | i do not think it 's a good idea . | 0.9531 | ✓ |
|  | 2 | it's not a good idea . | it is not a good idea . | 0.9475 | ∈ |
|  | 3 | it is not a good idea . | it 's not a good idea . | 0.9449 | ∈ |

### DiffCSE (diffcse_bert_A05, cls_before_pooler) — source `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-01-A15-ours-analysis/outputs/retrieval_diffcse_bert_A05.json`

| Query | Rank | Paper | Ours | Cosine | Match |
|---|---:|---|---|---:|---|
| you can do it, too. (in corpus) | 1 | yes, you can do it. | you can use it , too . | 0.9282 | ∈ |
|  | 2 | you can use it, too. | yes , you can do it . | 0.9244 | ∈ |
|  | 3 | can you do it? | can you do it ? | 0.9145 | ✓ |
| this is not a problem. | 1 | i don 't see why this could be a problem. | i don 't see why this could be a problem . | 0.9257 | ✓ |
|  | 2 | i don 't see why that should be a problem. | i don 't see why that should be a problem . | 0.9193 | ✓ |
|  | 3 | this is a big problem. | you have a problem . | 0.9050 | ✗ |
| i think that is not a bad idea. | 1 | i do not think it's a good idea . | i do not think it 's a good idea . | 0.9654 | ✓ |
|  | 2 | it is not a good idea. | it is not a good idea . | 0.9554 | ✓ |
|  | 3 | but it is not a good idea. | but it is not a good idea . | 0.9531 | ✓ |

