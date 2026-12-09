# PRB - perturbation probe (DiffCSE vs SimCSE)

Config copy: `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-09-PRB-perturbation-probe/config_probe_perturbation.json`. Script: `/AIClub_NAS/WorkingSpace/Personal/core_baotg/khang/CS221/code/scripts/probe_perturbation.py`. Every number below is read from `results.json` / `part2_one_edit.json` in `/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-12-09-PRB-perturbation-probe`.

## Pre-registered hypotheses (config `_hypotheses`, written before the full run)

- **_registered**: 2026-12-09, written before any full run; not to be changed after seeing results. 'sensitivity' = mean over sentences of 1 - ns, ns = (cos(s,s') - mu_rand)/(1 - mu_rand); 'AUC' = Mann-Whitney P(cos(s,control) > cos(s,perturbed)) over sentences (ties 1/2). CI = 95% percentile bootstrap over source sentences (1000 resamples, seed 42), paired (same resampled sentences for every term); 'supported' requires the CI to exclude 0 in the stated direction. Each hypothesis is assessed per model pair; both metrics are reported, sensitivity is the primary metric, AUC the scale-free check.
- **H1**: DiffCSE is more sensitive than SimCSE to mlm_replace_k (its training corruption): for each SimCSE/DiffCSE pair (public BERT, ours BERT A02/A05, public RoBERTa, ours RoBERTa D01/D02), sensitivity(DiffCSE) - sensitivity(SimCSE) > 0 for k = 1, 2, 3.
- **H2**: This advantage is smaller or absent for swap_2 and negation. Assessed per pair and contrast ONLY where H1 is 'supported' for that pair at the reference type (mlm_replace_2 for swap_2: both change two word positions; mlm_replace_1 for negation: both one-word edits); otherwise 'not applicable'. Primary statistic (scale-free, so a uniform c-fold sensitivity difference gives 0): log(sens_D/sens_S)[reference] - log(sens_D/sens_S)[other]. 'supported (smaller)' if its CI lies above 0; else 'supported (absent)' if the (D-S) sensitivity CI for the other type includes 0 or lies below 0; else 'not supported'. The absolute difference-in-differences (D-S)[reference] - (D-S)[other] (sensitivity and AUC) is reported as secondary only; the AUC one is the counterpart used by the disagreement rule.
- **H3**: SANITY CHECK, not a finding (expected by construction: more edits -> lower cosine). Sensitivity increases with k for all models: sensitivity(mlm_replace_2) - sensitivity(mlm_replace_1) > 0 and sensitivity(mlm_replace_3) - sensitivity(mlm_replace_2) > 0, per model.
- **H4**: Transfer-config DiffCSE (lambda=0.05) is more sensitive to mlm_replace_k than STS-config DiffCSE (lambda=0.005): sensitivity(trans) - sensitivity(sts) > 0 for k = 1, 2, 3, for each lambda pair (public BERT, public RoBERTa, ours BERT D03 vs A05, ours RoBERTa D04 vs D02). Caveat fixed in advance: the pairs also differ in learning rate and mask ratio (D04 also batch 128), so a difference is a config effect, not a pure lambda effect.
- **decision_rules**: Computed by the script (results.json 'verdicts', summary.md verdict table). Every predicted direction is > 0. Sensitivity is the primary metric; the AUC version of the same contrast is the scale-free check. Per cell (unit x k, or unit x step for H3): 'inconclusive' if the sensitivity and AUC point estimates have opposite non-zero signs (sensitivity and AUC disagree in direction); else 'supported' if the sensitivity CI lies above 0; else 'not supported'. Per unit (pair or model): 'supported' if all its cells (k = 1, 2, 3 for H1/H4; both steps for H3) are supported; 'inconclusive' if none is 'not supported' but at least one is inconclusive; else 'not supported'. Overall: number of supported units out of the units evaluated (4 pairs for H1 and H4; 4 pairs x 2 contrasts for H2, after the H1 condition; 12 models for H3). No multiple-comparison correction is applied (about 12 tests per hypothesis per metric); verdicts are per unit and descriptive.
- **exploratory**: No verdict: plausibility ratio mean(1-cos)[mlm_replace_1] / mean(1-cos)[random_replace_1] per model (same edit position, mu_rand cancels: plausible vs implausible replacement, the closest analogue of the RTD training signal), with DiffCSE - SimCSE and trans - sts on its log.

Revision of the decision rules: 2026-12-09: the decision rules above were revised BEFORE the full run, after an independent methodology review (/AIClub_NAS/core_baotg/khang/CS221/notes/review_2026-12-09_probe_perturbation.md) that had seen only smoke outputs (30 and 200 sources; plumbing only), not the full run. Why: (B1) as first written, H2's 'absent' branch held automatically whenever H1 failed, so H2 could not fail -> H2 is now assessed only where H1 is supported for the reference type; (B2) the absolute difference-in-differences is confounded with edit size (swap/negation sensitivities are ~3x smaller than mlm_replace), so a uniform c-fold DiffCSE/SimCSE difference would look type-specific -> the primary H2 statistic is now a log-ratio contrast. Also added: explicit metric priority and 'inconclusive' rule, computed verdict table and aggregation rule, H3 labelled a sanity check, the no-multiple-comparison-correction note, the exploratory plausibility ratio, and the whole-sentence negator check for negation. The H1, H3 and H4 claims are unchanged. Original H2 text: 'This advantage is smaller or absent for swap_2 and negation: for each pair, difference-in-differences (D-S)[mlm_replace_2] - (D-S)[swap_2] > 0 and (D-S)[mlm_replace_1] - (D-S)[negation] > 0 (smaller), or the (D-S) CI for swap_2 / negation includes 0 or lies below 0 (absent).'

Caveats: mlm_replace uses the DistilBERT-base-uncased generator for every model (DiffCSE-RoBERTa was trained with a distilroberta-base generator). control_punct is a near-identity edit (drop/append final punctuation), not an exact copy, and its sensitivity differs by model (not subtracted in H1/H4). Sensitivity CIs treat mu_rand as fixed (5,000 random pairs); mu_rand differs a lot between models, so sensitivity depends on this affine normalisation (hence the AUC check and the mu_rand-free plausibility ratio). negation inserts 'not' after the first auxiliary token even when it is a main verb (has/have/had/do/does/did), which can give ungrammatical text ('has not a stick'). About 39% of mlm_replace edit sites are stopwords, while random_replace draws uniformly over word types (mostly rarer content words), so mlm vs random replacement also differs in word frequency / part of speech, not only plausibility. swap_2 often swaps words of different parts of speech (word salad), so it tests order / semantic-role sensitivity on ungrammatical text; delete_1 can also be ungrammatical. AUC is unpaired (control vs perturbed cosines across sentences) and can saturate at 1.0 for large edits (mlm_replace_3), so AUC differences there are uninformative.

## Part 1 - perturbation probe

Code {'commit': '9aa83ea988da6cf154b6079ad9344c58c23794d8', 'dirty': False}, <host>, Tesla P40 (CUDA_VISIBLE_DEVICES=0), 2026-12-09T08:13:49+00:00.
Sources: 1000 STS-B test sentences (2551 unique, 1754 with 8-30 words). Validation: diffcse_bert_pub: max |cos - saved D11 cos| = 0.

| type | n pairs | skipped |
|---|---|---|
| control_punct | 1000 | - |
| mlm_replace_1 | 1000 | - |
| mlm_replace_2 | 1000 | - |
| mlm_replace_3 | 1000 | - |
| random_replace_1 | 1000 | - |
| swap_2 | 985 | {'no_swappable_pair': 15} |
| delete_1 | 1000 | - |
| negation | 482 | {'already_negated': 78, 'no_auxiliary': 440} |

### Examples (3 per type, seeded)

- `control_punct` | a black dog standing in the grass near a volleyball . -> a black dog standing in the grass near a volleyball
- `control_punct` | the man is kissing and hugging the woman . -> the man is kissing and hugging the woman
- `control_punct` | a table is set with wine and dishes for two people . -> a table is set with wine and dishes for two people
- `mlm_replace_1` | sayliyah was the command base for the iraq war , but central command sent hundreds who ran the war back home to tampa , florida . -> sayliyah was the command base for the iraq war , but central command sent hundreds who ran the war back home to tampa , fl .
- `mlm_replace_1` | schools chancellor joel klein said he was pleased by the results . -> schools chancellor joel johnson said he was pleased by the results .
- `mlm_replace_1` | problem is , the system doesn 't account for people who could care less about money , or title . -> problem is , the system doesn 't account for people who could care more about money , or title .
- `mlm_replace_2` | two boys playing a game of flag football . -> two boys playing a game of bull golf .
- `mlm_replace_2` | lawmakers from both sides express outrage at secret service -> lawmakers let both sides express displeasure at secret service
- `mlm_replace_2` | a runner is resting in the shade with a bottle of soda . -> road runner is staying in the shade with a bottle of soda .
- `mlm_replace_3` | a red train driving through a snow covered city . -> a southbound train driving across a snow covered platform .
- `mlm_replace_3` | england captain andrew strauss retires from professional cricket -> england captain andrew strauss retires aged aged career
- `mlm_replace_3` | a bicycle is parked outside a bookstore . -> a cafe is usually into a bookstore .
- `random_replace_1` | iran says nuclear talks to resume next month -> iran says nuclear liner to resume next month
- `random_replace_1` | the key thing to realize here is that it 's not your job to make people do their work . -> the key answer to realize here is that it 's not your job to make people do their work .
- `random_replace_1` | trading in loral was halted yesterday ; the shares closed on monday at $ 3.01 . -> trading in loral was halted yesterday ; the shares closed protection monday at $ 3.01 .
- `swap_2` | iran warns of spillover of possible war on syria -> iran warns of war of possible spillover on syria
- `swap_2` | four kids are jumping on a trampoline . -> jumping kids are four on a trampoline .
- `swap_2` | calico cat sitting on step in front of a door . -> sitting cat calico on step in front of a door .
- `delete_1` | a polar bear is chasing a group of walruses . -> polar bear is chasing a group of walruses .
- `delete_1` | the report cites the marriage of the alleged operational commander of the bali bombings , mukhlas , to farida , a " highly cosmopolitan and well-educated young woman " . -> the report cites the marriage of the alleged operational commander of the bali bombings , mukhlas , farida , a " highly cosmopolitan and well-educated young woman " .
- `delete_1` | a woman is digging in the sand . -> a woman is digging in sand .
- `negation` | hope this is what you are looking for . -> hope this is not what you are looking for .
- `negation` | a person is on a baseball team . -> a person is not on a baseball team .
- `negation` | a boy is about to take a picture . -> a boy is not about to take a picture .

### Computed verdicts (rules: config `_hypotheses.decision_rules`; No multiple-comparison correction. H3 is a sanity check, not a finding.)

| hypothesis | unit | verdict | cells |
|---|---|---|---|
| H1 | public_bert | not supported | mlm_replace_1: not supported, mlm_replace_2: not supported, mlm_replace_3: not supported |
| H1 | ours_bert | not supported | mlm_replace_1: not supported, mlm_replace_2: not supported, mlm_replace_3: not supported |
| H1 | public_roberta | inconclusive | mlm_replace_1: inconclusive, mlm_replace_2: inconclusive, mlm_replace_3: inconclusive |
| H1 | ours_roberta | inconclusive | mlm_replace_1: inconclusive, mlm_replace_2: inconclusive, mlm_replace_3: inconclusive |
| H1 | **overall** | 0 of 4 units supported (0 not applicable) |  |
| H2 | public_bert/swap_2 | not applicable | H1 at mlm_replace_2 is 'not supported' |
| H2 | public_bert/negation | not applicable | H1 at mlm_replace_1 is 'not supported' |
| H2 | ours_bert/swap_2 | not applicable | H1 at mlm_replace_2 is 'not supported' |
| H2 | ours_bert/negation | not applicable | H1 at mlm_replace_1 is 'not supported' |
| H2 | public_roberta/swap_2 | not applicable | H1 at mlm_replace_2 is 'inconclusive' |
| H2 | public_roberta/negation | not applicable | H1 at mlm_replace_1 is 'inconclusive' |
| H2 | ours_roberta/swap_2 | not applicable | H1 at mlm_replace_2 is 'inconclusive' |
| H2 | ours_roberta/negation | not applicable | H1 at mlm_replace_1 is 'inconclusive' |
| H2 | **overall** | 0 of 0 units supported (8 not applicable) |  |
| H3 (sanity check) | DiffCSE-BERT (public -sts) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | DiffCSE-RoBERTa (public -sts) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | SimCSE-BERT (ours A02) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | DiffCSE-BERT (public -trans) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | DiffCSE-BERT transfer cfg (ours D03) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | SimCSE-BERT (public) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | DiffCSE-RoBERTa transfer cfg (ours D04) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | DiffCSE-BERT (ours A05) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | SimCSE-RoBERTa (public) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | DiffCSE-RoBERTa (ours D02) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | DiffCSE-RoBERTa (public -trans) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 (sanity check) | SimCSE-RoBERTa (ours D01) | supported | mlm_replace_2-mlm_replace_1: supported, mlm_replace_3-mlm_replace_2: supported |
| H3 | **overall** | 12 of 12 units supported (0 not applicable) |  |
| H4 | public_bert | inconclusive | mlm_replace_1: inconclusive, mlm_replace_2: inconclusive, mlm_replace_3: inconclusive |
| H4 | public_roberta | inconclusive | mlm_replace_1: inconclusive, mlm_replace_2: inconclusive, mlm_replace_3: inconclusive |
| H4 | ours_bert | inconclusive | mlm_replace_1: inconclusive, mlm_replace_2: inconclusive, mlm_replace_3: inconclusive |
| H4 | ours_roberta | inconclusive | mlm_replace_1: inconclusive, mlm_replace_2: inconclusive, mlm_replace_3: inconclusive |
| H4 | **overall** | 0 of 4 units supported (0 not applicable) |  |

### Background similarity mu_rand (mean cos of 5000 random source pairs)

| model | mu_rand | std |
|---|---|---|
| SimCSE-BERT (public) | 0.3244 | 0.1029 |
| DiffCSE-BERT (public -sts) | 0.6295 | 0.0601 |
| SimCSE-BERT (ours A02) | 0.6212 | 0.0607 |
| DiffCSE-BERT (ours A05) | 0.6467 | 0.0607 |
| SimCSE-RoBERTa (public) | 0.3317 | 0.0820 |
| DiffCSE-RoBERTa (public -sts) | 0.7395 | 0.0401 |
| SimCSE-RoBERTa (ours D01) | 0.7685 | 0.0356 |
| DiffCSE-RoBERTa (ours D02) | 0.7628 | 0.0383 |
| DiffCSE-BERT (public -trans) | 0.6572 | 0.0632 |
| DiffCSE-RoBERTa (public -trans) | 0.7767 | 0.0339 |
| DiffCSE-BERT transfer cfg (ours D03) | 0.6622 | 0.0611 |
| DiffCSE-RoBERTa transfer cfg (ours D04) | 0.7676 | 0.0353 |

### Raw cosine cos(s, s') - mean

| model | control_punct | mlm_replace_1 | mlm_replace_2 | mlm_replace_3 | random_replace_1 | swap_2 | delete_1 | negation |
|---|---|---|---|---|---|---|---|---|
| SimCSE-BERT (public) | 0.9903 | 0.9424 | 0.8810 | 0.8232 | 0.8946 | 0.9434 | 0.9540 | 0.9193 |
| DiffCSE-BERT (public -sts) | 0.9937 | 0.9726 | 0.9423 | 0.9133 | 0.9447 | 0.9808 | 0.9801 | 0.9769 |
| SimCSE-BERT (ours A02) | 0.9936 | 0.9717 | 0.9405 | 0.9104 | 0.9458 | 0.9751 | 0.9775 | 0.9705 |
| DiffCSE-BERT (ours A05) | 0.9933 | 0.9741 | 0.9455 | 0.9175 | 0.9475 | 0.9779 | 0.9801 | 0.9747 |
| SimCSE-RoBERTa (public) | 0.9934 | 0.9353 | 0.8708 | 0.8083 | 0.8938 | 0.9670 | 0.9575 | 0.9604 |
| DiffCSE-RoBERTa (public -sts) | 0.9984 | 0.9781 | 0.9557 | 0.9334 | 0.9666 | 0.9870 | 0.9852 | 0.9773 |
| SimCSE-RoBERTa (ours D01) | 0.9976 | 0.9802 | 0.9597 | 0.9385 | 0.9687 | 0.9874 | 0.9863 | 0.9859 |
| DiffCSE-RoBERTa (ours D02) | 0.9982 | 0.9809 | 0.9619 | 0.9414 | 0.9713 | 0.9909 | 0.9871 | 0.9864 |
| DiffCSE-BERT (public -trans) | 0.9876 | 0.9736 | 0.9441 | 0.9158 | 0.9432 | 0.9626 | 0.9736 | 0.9617 |
| DiffCSE-RoBERTa (public -trans) | 0.9977 | 0.9808 | 0.9609 | 0.9409 | 0.9716 | 0.9869 | 0.9872 | 0.9877 |
| DiffCSE-BERT transfer cfg (ours D03) | 0.9900 | 0.9744 | 0.9458 | 0.9182 | 0.9451 | 0.9665 | 0.9751 | 0.9669 |
| DiffCSE-RoBERTa transfer cfg (ours D04) | 0.9977 | 0.9807 | 0.9604 | 0.9399 | 0.9710 | 0.9892 | 0.9873 | 0.9866 |

### Sensitivity 1 - ns (mean, 95% CI)

| model | control_punct | mlm_replace_1 | mlm_replace_2 | mlm_replace_3 | random_replace_1 | swap_2 | delete_1 | negation |
|---|---|---|---|---|---|---|---|---|
| SimCSE-BERT (public) | 0.014 [0.014, 0.015] | 0.085 [0.080, 0.091] | 0.176 [0.168, 0.186] | 0.262 [0.252, 0.273] | 0.156 [0.149, 0.163] | 0.084 [0.079, 0.089] | 0.068 [0.064, 0.072] | 0.120 [0.113, 0.125] |
| DiffCSE-BERT (public -sts) | 0.017 [0.016, 0.018] | 0.074 [0.069, 0.079] | 0.156 [0.148, 0.163] | 0.234 [0.225, 0.245] | 0.149 [0.143, 0.155] | 0.052 [0.049, 0.055] | 0.054 [0.050, 0.057] | 0.062 [0.059, 0.066] |
| SimCSE-BERT (ours A02) | 0.017 [0.016, 0.018] | 0.075 [0.070, 0.079] | 0.157 [0.150, 0.165] | 0.236 [0.227, 0.247] | 0.143 [0.138, 0.149] | 0.066 [0.062, 0.069] | 0.059 [0.056, 0.063] | 0.078 [0.073, 0.082] |
| DiffCSE-BERT (ours A05) | 0.019 [0.018, 0.020] | 0.073 [0.069, 0.078] | 0.154 [0.148, 0.162] | 0.233 [0.224, 0.243] | 0.149 [0.143, 0.155] | 0.063 [0.059, 0.066] | 0.056 [0.053, 0.060] | 0.072 [0.067, 0.076] |
| SimCSE-RoBERTa (public) | 0.010 [0.009, 0.010] | 0.097 [0.090, 0.103] | 0.193 [0.185, 0.203] | 0.287 [0.276, 0.299] | 0.159 [0.151, 0.167] | 0.049 [0.046, 0.053] | 0.064 [0.059, 0.068] | 0.059 [0.056, 0.063] |
| DiffCSE-RoBERTa (public -sts) | 0.006 [0.006, 0.006] | 0.084 [0.078, 0.090] | 0.170 [0.162, 0.179] | 0.256 [0.246, 0.267] | 0.128 [0.122, 0.135] | 0.050 [0.047, 0.053] | 0.057 [0.053, 0.061] | 0.087 [0.082, 0.092] |
| SimCSE-RoBERTa (ours D01) | 0.010 [0.010, 0.011] | 0.085 [0.080, 0.091] | 0.174 [0.166, 0.183] | 0.266 [0.255, 0.277] | 0.135 [0.128, 0.143] | 0.054 [0.051, 0.058] | 0.059 [0.055, 0.064] | 0.061 [0.057, 0.065] |
| DiffCSE-RoBERTa (ours D02) | 0.007 [0.007, 0.008] | 0.081 [0.075, 0.086] | 0.161 [0.153, 0.169] | 0.247 [0.237, 0.258] | 0.121 [0.115, 0.127] | 0.039 [0.036, 0.042] | 0.054 [0.050, 0.058] | 0.057 [0.054, 0.061] |
| DiffCSE-BERT (public -trans) | 0.036 [0.035, 0.037] | 0.077 [0.072, 0.082] | 0.163 [0.156, 0.171] | 0.246 [0.236, 0.256] | 0.166 [0.159, 0.172] | 0.109 [0.104, 0.114] | 0.077 [0.072, 0.082] | 0.112 [0.104, 0.120] |
| DiffCSE-RoBERTa (public -trans) | 0.010 [0.010, 0.011] | 0.086 [0.080, 0.092] | 0.175 [0.167, 0.184] | 0.265 [0.254, 0.276] | 0.127 [0.120, 0.134] | 0.058 [0.055, 0.062] | 0.057 [0.053, 0.061] | 0.055 [0.052, 0.059] |
| DiffCSE-BERT transfer cfg (ours D03) | 0.030 [0.029, 0.031] | 0.076 [0.072, 0.081] | 0.160 [0.154, 0.168] | 0.242 [0.232, 0.252] | 0.163 [0.157, 0.169] | 0.099 [0.095, 0.104] | 0.074 [0.069, 0.079] | 0.098 [0.092, 0.105] |
| DiffCSE-RoBERTa transfer cfg (ours D04) | 0.010 [0.010, 0.011] | 0.083 [0.078, 0.089] | 0.170 [0.162, 0.179] | 0.258 [0.248, 0.270] | 0.125 [0.118, 0.131] | 0.046 [0.044, 0.050] | 0.055 [0.051, 0.059] | 0.058 [0.054, 0.061] |

### AUC cos(s, control) > cos(s, perturbed) (95% CI)

| model | mlm_replace_1 | mlm_replace_2 | mlm_replace_3 | random_replace_1 | swap_2 | delete_1 | negation |
|---|---|---|---|---|---|---|---|
| SimCSE-BERT (public) | 0.861 [0.844, 0.879] | 0.984 [0.979, 0.988] | 0.997 [0.995, 0.998] | 0.982 [0.976, 0.988] | 0.913 [0.899, 0.926] | 0.844 [0.827, 0.862] | 0.967 [0.954, 0.980] |
| DiffCSE-BERT (public -sts) | 0.806 [0.785, 0.826] | 0.964 [0.955, 0.972] | 0.991 [0.987, 0.994] | 0.983 [0.977, 0.988] | 0.804 [0.787, 0.823] | 0.748 [0.728, 0.770] | 0.869 [0.847, 0.893] |
| SimCSE-BERT (ours A02) | 0.824 [0.807, 0.842] | 0.966 [0.959, 0.973] | 0.992 [0.989, 0.995] | 0.980 [0.975, 0.985] | 0.835 [0.819, 0.852] | 0.786 [0.767, 0.805] | 0.917 [0.902, 0.935] |
| DiffCSE-BERT (ours A05) | 0.791 [0.770, 0.811] | 0.956 [0.948, 0.965] | 0.989 [0.985, 0.993] | 0.978 [0.972, 0.983] | 0.832 [0.817, 0.849] | 0.755 [0.736, 0.775] | 0.869 [0.847, 0.892] |
| SimCSE-RoBERTa (public) | 0.894 [0.880, 0.906] | 0.985 [0.980, 0.989] | 0.997 [0.996, 0.998] | 0.959 [0.950, 0.967] | 0.884 [0.872, 0.896] | 0.839 [0.823, 0.854] | 0.943 [0.933, 0.955] |
| DiffCSE-RoBERTa (public -sts) | 0.936 [0.925, 0.947] | 0.994 [0.992, 0.997] | 1.000 [0.999, 1.000] | 0.961 [0.953, 0.970] | 0.957 [0.948, 0.966] | 0.893 [0.878, 0.907] | 0.986 [0.980, 0.992] |
| SimCSE-RoBERTa (ours D01) | 0.877 [0.862, 0.891] | 0.977 [0.972, 0.982] | 0.995 [0.993, 0.997] | 0.934 [0.924, 0.944] | 0.910 [0.900, 0.921] | 0.823 [0.807, 0.839] | 0.934 [0.922, 0.947] |
| DiffCSE-RoBERTa (ours D02) | 0.919 [0.907, 0.930] | 0.990 [0.986, 0.993] | 0.999 [0.998, 1.000] | 0.968 [0.961, 0.975] | 0.872 [0.860, 0.885] | 0.870 [0.857, 0.884] | 0.970 [0.962, 0.979] |
| DiffCSE-BERT (public -trans) | 0.659 [0.635, 0.683] | 0.899 [0.887, 0.913] | 0.966 [0.958, 0.973] | 0.941 [0.930, 0.951] | 0.821 [0.804, 0.839] | 0.674 [0.651, 0.695] | 0.786 [0.757, 0.817] |
| DiffCSE-RoBERTa (public -trans) | 0.881 [0.865, 0.895] | 0.982 [0.977, 0.987] | 0.997 [0.995, 0.998] | 0.928 [0.916, 0.939] | 0.930 [0.921, 0.941] | 0.824 [0.808, 0.840] | 0.924 [0.911, 0.939] |
| DiffCSE-BERT transfer cfg (ours D03) | 0.712 [0.689, 0.735] | 0.924 [0.913, 0.936] | 0.977 [0.970, 0.983] | 0.959 [0.951, 0.967] | 0.838 [0.822, 0.855] | 0.720 [0.699, 0.741] | 0.815 [0.789, 0.843] |
| DiffCSE-RoBERTa transfer cfg (ours D04) | 0.889 [0.875, 0.903] | 0.984 [0.979, 0.988] | 0.998 [0.996, 0.999] | 0.941 [0.931, 0.951] | 0.891 [0.880, 0.903] | 0.822 [0.806, 0.838] | 0.934 [0.922, 0.947] |

### DiffCSE - SimCSE, sensitivity (paired bootstrap; * = CI excludes 0, either direction)

| pair | control_punct | mlm_replace_1 | mlm_replace_2 | mlm_replace_3 | random_replace_1 | swap_2 | delete_1 | negation |
|---|---|---|---|---|---|---|---|---|
| public_bert | 0.003 [0.002, 0.003]* | -0.011 [-0.014, -0.009]* | -0.020 [-0.024, -0.017]* | -0.028 [-0.032, -0.024]* | -0.007 [-0.011, -0.004]* | -0.032 [-0.035, -0.030]* | -0.014 [-0.016, -0.012]* | -0.057 [-0.061, -0.053]* |
| ours_bert | 0.002 [0.002, 0.002]* | -0.001 [-0.003, -0.000]* | -0.003 [-0.005, -0.001]* | -0.003 [-0.005, -0.001]* | 0.006 [0.004, 0.008]* | -0.003 [-0.004, -0.002]* | -0.003 [-0.004, -0.002]* | -0.006 [-0.007, -0.005]* |
| public_roberta | -0.004 [-0.004, -0.003]* | -0.013 [-0.015, -0.010]* | -0.023 [-0.026, -0.020]* | -0.031 [-0.035, -0.027]* | -0.030 [-0.034, -0.027]* | 0.000 [-0.001, 0.002] | -0.007 [-0.008, -0.005]* | 0.028 [0.025, 0.031]* |
| ours_roberta | -0.003 [-0.003, -0.003]* | -0.005 [-0.007, -0.003]* | -0.013 [-0.017, -0.011]* | -0.019 [-0.022, -0.015]* | -0.014 [-0.018, -0.011]* | -0.016 [-0.017, -0.014]* | -0.005 [-0.007, -0.003]* | -0.004 [-0.006, -0.002]* |

### transfer cfg - STS cfg DiffCSE (H4), sensitivity (paired bootstrap; * = CI excludes 0, either direction)

| pair | control_punct | mlm_replace_1 | mlm_replace_2 | mlm_replace_3 | random_replace_1 | swap_2 | delete_1 | negation |
|---|---|---|---|---|---|---|---|---|
| public_bert | 0.019 [0.018, 0.020]* | 0.003 [0.001, 0.005]* | 0.007 [0.005, 0.010]* | 0.011 [0.008, 0.015]* | 0.016 [0.014, 0.019]* | 0.057 [0.054, 0.060]* | 0.023 [0.021, 0.026]* | 0.050 [0.045, 0.054]* |
| public_roberta | 0.004 [0.004, 0.004]* | 0.002 [0.001, 0.003]* | 0.005 [0.003, 0.007]* | 0.009 [0.006, 0.011]* | -0.001 [-0.003, 0.000] | 0.009 [0.008, 0.010]* | 0.001 [-0.000, 0.001] | -0.032 [-0.034, -0.029]* |
| ours_bert | 0.011 [0.010, 0.011]* | 0.003 [0.001, 0.004]* | 0.006 [0.004, 0.008]* | 0.009 [0.006, 0.011]* | 0.014 [0.012, 0.016]* | 0.037 [0.035, 0.038]* | 0.017 [0.016, 0.019]* | 0.026 [0.024, 0.029]* |
| ours_roberta | 0.003 [0.002, 0.003]* | 0.002 [0.001, 0.004]* | 0.010 [0.007, 0.012]* | 0.011 [0.008, 0.014]* | 0.004 [0.002, 0.006]* | 0.008 [0.007, 0.009]* | 0.000 [-0.001, 0.002] | 0.000 [-0.001, 0.002] |

### H2 primary: log(sens_D/sens_S)[reference] - log(sens_D/sens_S)[other]

| pair | reference | other | log-ratio contrast |
|---|---|---|---|
| public_bert | mlm_replace_2 | swap_2 | 0.362 [0.330, 0.398]* |
| public_bert | mlm_replace_1 | negation | 0.505 [0.447, 0.555]* |
| ours_bert | mlm_replace_2 | swap_2 | 0.036 [0.017, 0.053]* |
| ours_bert | mlm_replace_1 | negation | 0.061 [0.032, 0.088]* |
| public_roberta | mlm_replace_2 | swap_2 | -0.136 [-0.164, -0.108]* |
| public_roberta | mlm_replace_1 | negation | -0.507 [-0.561, -0.452]* |
| ours_roberta | mlm_replace_2 | swap_2 | 0.262 [0.228, 0.299]* |
| ours_roberta | mlm_replace_1 | negation | 0.008 [-0.039, 0.052] |

### H2 secondary: absolute (D-S)[reference] - (D-S)[other], sensitivity

| pair | reference | other | DiD |
|---|---|---|---|
| public_bert | mlm_replace_2 | swap_2 | 0.013 [0.009, 0.017]* |
| public_bert | mlm_replace_1 | negation | 0.046 [0.040, 0.051]* |
| ours_bert | mlm_replace_2 | swap_2 | 0.001 [-0.001, 0.003] |
| ours_bert | mlm_replace_1 | negation | 0.005 [0.003, 0.007]* |
| public_roberta | mlm_replace_2 | swap_2 | -0.024 [-0.027, -0.021]* |
| public_roberta | mlm_replace_1 | negation | -0.038 [-0.043, -0.034]* |
| ours_roberta | mlm_replace_2 | swap_2 | 0.002 [-0.001, 0.006] |
| ours_roberta | mlm_replace_1 | negation | -0.001 [-0.004, 0.003] |

### H3 k trend, sensitivity (higher k - lower k)

| model | difference | value |
|---|---|---|
| SimCSE-BERT (public) | mlm_replace_2 - mlm_replace_1 | 0.091 [0.083, 0.098]* |
| SimCSE-BERT (public) | mlm_replace_3 - mlm_replace_2 | 0.086 [0.078, 0.093]* |
| DiffCSE-BERT (public -sts) | mlm_replace_2 - mlm_replace_1 | 0.082 [0.076, 0.088]* |
| DiffCSE-BERT (public -sts) | mlm_replace_3 - mlm_replace_2 | 0.078 [0.072, 0.085]* |
| SimCSE-BERT (ours A02) | mlm_replace_2 - mlm_replace_1 | 0.082 [0.077, 0.088]* |
| SimCSE-BERT (ours A02) | mlm_replace_3 - mlm_replace_2 | 0.080 [0.073, 0.086]* |
| DiffCSE-BERT (ours A05) | mlm_replace_2 - mlm_replace_1 | 0.081 [0.076, 0.087]* |
| DiffCSE-BERT (ours A05) | mlm_replace_3 - mlm_replace_2 | 0.079 [0.073, 0.085]* |
| SimCSE-RoBERTa (public) | mlm_replace_2 - mlm_replace_1 | 0.096 [0.089, 0.104]* |
| SimCSE-RoBERTa (public) | mlm_replace_3 - mlm_replace_2 | 0.093 [0.086, 0.101]* |
| DiffCSE-RoBERTa (public -sts) | mlm_replace_2 - mlm_replace_1 | 0.086 [0.080, 0.093]* |
| DiffCSE-RoBERTa (public -sts) | mlm_replace_3 - mlm_replace_2 | 0.086 [0.078, 0.092]* |
| SimCSE-RoBERTa (ours D01) | mlm_replace_2 - mlm_replace_1 | 0.089 [0.082, 0.096]* |
| SimCSE-RoBERTa (ours D01) | mlm_replace_3 - mlm_replace_2 | 0.092 [0.084, 0.099]* |
| DiffCSE-RoBERTa (ours D02) | mlm_replace_2 - mlm_replace_1 | 0.080 [0.074, 0.086]* |
| DiffCSE-RoBERTa (ours D02) | mlm_replace_3 - mlm_replace_2 | 0.087 [0.080, 0.093]* |
| DiffCSE-BERT (public -trans) | mlm_replace_2 - mlm_replace_1 | 0.086 [0.080, 0.092]* |
| DiffCSE-BERT (public -trans) | mlm_replace_3 - mlm_replace_2 | 0.083 [0.076, 0.089]* |
| DiffCSE-RoBERTa (public -trans) | mlm_replace_2 - mlm_replace_1 | 0.089 [0.083, 0.096]* |
| DiffCSE-RoBERTa (public -trans) | mlm_replace_3 - mlm_replace_2 | 0.089 [0.082, 0.096]* |
| DiffCSE-BERT transfer cfg (ours D03) | mlm_replace_2 - mlm_replace_1 | 0.085 [0.079, 0.091]* |
| DiffCSE-BERT transfer cfg (ours D03) | mlm_replace_3 - mlm_replace_2 | 0.082 [0.075, 0.088]* |
| DiffCSE-RoBERTa transfer cfg (ours D04) | mlm_replace_2 - mlm_replace_1 | 0.087 [0.081, 0.094]* |
| DiffCSE-RoBERTa transfer cfg (ours D04) | mlm_replace_3 - mlm_replace_2 | 0.088 [0.081, 0.095]* |

### DiffCSE - SimCSE, auc (paired bootstrap; * = CI excludes 0, either direction)

| pair | mlm_replace_1 | mlm_replace_2 | mlm_replace_3 | random_replace_1 | swap_2 | delete_1 | negation |
|---|---|---|---|---|---|---|---|
| public_bert | -0.055 [-0.066, -0.043]* | -0.020 [-0.026, -0.015]* | -0.006 [-0.009, -0.003]* | 0.001 [-0.004, 0.006] | -0.109 [-0.121, -0.096]* | -0.096 [-0.110, -0.082]* | -0.098 [-0.116, -0.079]* |
| ours_bert | -0.033 [-0.040, -0.027]* | -0.010 [-0.013, -0.007]* | -0.003 [-0.005, -0.001]* | -0.002 [-0.005, 0.001] | -0.002 [-0.009, 0.004] | -0.031 [-0.039, -0.023]* | -0.049 [-0.059, -0.039]* |
| public_roberta | 0.042 [0.036, 0.049]* | 0.010 [0.007, 0.012]* | 0.003 [0.002, 0.004]* | 0.003 [-0.002, 0.007] | 0.073 [0.065, 0.081]* | 0.054 [0.047, 0.062]* | 0.043 [0.034, 0.052]* |
| ours_roberta | 0.043 [0.037, 0.050]* | 0.013 [0.010, 0.016]* | 0.004 [0.003, 0.005]* | 0.034 [0.028, 0.041]* | -0.038 [-0.046, -0.030]* | 0.048 [0.040, 0.055]* | 0.036 [0.028, 0.044]* |

### transfer cfg - STS cfg DiffCSE (H4), auc (paired bootstrap; * = CI excludes 0, either direction)

| pair | mlm_replace_1 | mlm_replace_2 | mlm_replace_3 | random_replace_1 | swap_2 | delete_1 | negation |
|---|---|---|---|---|---|---|---|
| public_bert | -0.147 [-0.160, -0.134]* | -0.064 [-0.074, -0.055]* | -0.025 [-0.030, -0.020]* | -0.042 [-0.049, -0.035]* | 0.016 [0.007, 0.025]* | -0.075 [-0.089, -0.061]* | -0.083 [-0.099, -0.069]* |
| public_roberta | -0.055 [-0.063, -0.048]* | -0.012 [-0.016, -0.009]* | -0.003 [-0.004, -0.001]* | -0.034 [-0.040, -0.028]* | -0.026 [-0.031, -0.021]* | -0.069 [-0.077, -0.062]* | -0.062 [-0.073, -0.050]* |
| ours_bert | -0.079 [-0.088, -0.071]* | -0.032 [-0.038, -0.027]* | -0.012 [-0.015, -0.010]* | -0.019 [-0.023, -0.015]* | 0.006 [-0.001, 0.012] | -0.035 [-0.044, -0.026]* | -0.054 [-0.065, -0.044]* |
| ours_roberta | -0.030 [-0.036, -0.025]* | -0.006 [-0.008, -0.004]* | -0.002 [-0.002, -0.001]* | -0.027 [-0.033, -0.021]* | 0.020 [0.013, 0.026]* | -0.048 [-0.055, -0.041]* | -0.036 [-0.044, -0.029]* |

### H2 secondary: absolute (D-S)[reference] - (D-S)[other], auc

| pair | reference | other | DiD |
|---|---|---|---|
| public_bert | mlm_replace_2 | swap_2 | 0.089 [0.076, 0.101]* |
| public_bert | mlm_replace_1 | negation | 0.028 [0.004, 0.050]* |
| ours_bert | mlm_replace_2 | swap_2 | -0.008 [-0.014, -0.001]* |
| ours_bert | mlm_replace_1 | negation | 0.001 [-0.011, 0.012] |
| public_roberta | mlm_replace_2 | swap_2 | -0.064 [-0.072, -0.055]* |
| public_roberta | mlm_replace_1 | negation | 0.001 [-0.010, 0.013] |
| ours_roberta | mlm_replace_2 | swap_2 | 0.050 [0.043, 0.058]* |
| ours_roberta | mlm_replace_1 | negation | 0.009 [-0.000, 0.019] |

### H3 k trend, auc (higher k - lower k)

| model | difference | value |
|---|---|---|
| SimCSE-BERT (public) | mlm_replace_2 - mlm_replace_1 | 0.123 [0.106, 0.139]* |
| SimCSE-BERT (public) | mlm_replace_3 - mlm_replace_2 | 0.013 [0.009, 0.018]* |
| DiffCSE-BERT (public -sts) | mlm_replace_2 - mlm_replace_1 | 0.158 [0.139, 0.176]* |
| DiffCSE-BERT (public -sts) | mlm_replace_3 - mlm_replace_2 | 0.027 [0.021, 0.035]* |
| SimCSE-BERT (ours A02) | mlm_replace_2 - mlm_replace_1 | 0.142 [0.126, 0.158]* |
| SimCSE-BERT (ours A02) | mlm_replace_3 - mlm_replace_2 | 0.026 [0.020, 0.032]* |
| DiffCSE-BERT (ours A05) | mlm_replace_2 - mlm_replace_1 | 0.165 [0.148, 0.184]* |
| DiffCSE-BERT (ours A05) | mlm_replace_3 - mlm_replace_2 | 0.033 [0.026, 0.040]* |
| SimCSE-RoBERTa (public) | mlm_replace_2 - mlm_replace_1 | 0.091 [0.079, 0.104]* |
| SimCSE-RoBERTa (public) | mlm_replace_3 - mlm_replace_2 | 0.012 [0.009, 0.016]* |
| DiffCSE-RoBERTa (public -sts) | mlm_replace_2 - mlm_replace_1 | 0.058 [0.048, 0.069]* |
| DiffCSE-RoBERTa (public -sts) | mlm_replace_3 - mlm_replace_2 | 0.005 [0.003, 0.008]* |
| SimCSE-RoBERTa (ours D01) | mlm_replace_2 - mlm_replace_1 | 0.100 [0.088, 0.113]* |
| SimCSE-RoBERTa (ours D01) | mlm_replace_3 - mlm_replace_2 | 0.019 [0.014, 0.023]* |
| DiffCSE-RoBERTa (ours D02) | mlm_replace_2 - mlm_replace_1 | 0.071 [0.060, 0.082]* |
| DiffCSE-RoBERTa (ours D02) | mlm_replace_3 - mlm_replace_2 | 0.009 [0.006, 0.013]* |
| DiffCSE-BERT (public -trans) | mlm_replace_2 - mlm_replace_1 | 0.240 [0.220, 0.261]* |
| DiffCSE-BERT (public -trans) | mlm_replace_3 - mlm_replace_2 | 0.066 [0.055, 0.076]* |
| DiffCSE-RoBERTa (public -trans) | mlm_replace_2 - mlm_replace_1 | 0.101 [0.088, 0.115]* |
| DiffCSE-RoBERTa (public -trans) | mlm_replace_3 - mlm_replace_2 | 0.015 [0.011, 0.019]* |
| DiffCSE-BERT transfer cfg (ours D03) | mlm_replace_2 - mlm_replace_1 | 0.213 [0.193, 0.232]* |
| DiffCSE-BERT transfer cfg (ours D03) | mlm_replace_3 - mlm_replace_2 | 0.052 [0.043, 0.061]* |
| DiffCSE-RoBERTa transfer cfg (ours D04) | mlm_replace_2 - mlm_replace_1 | 0.095 [0.083, 0.107]* |
| DiffCSE-RoBERTa transfer cfg (ours D04) | mlm_replace_3 - mlm_replace_2 | 0.014 [0.010, 0.018]* |

### Exploratory (no verdict): plausibility ratio mean(1-cos)[mlm_replace_1] / mean(1-cos)[random_replace_1]

Same edit position, no mu_rand. < 1: a plausible (generator) replacement moves the embedding less than an implausible (random) one.

| model | ratio |
|---|---|
| SimCSE-BERT (public) | 0.546 [0.519, 0.574] |
| DiffCSE-BERT (public -sts) | 0.496 [0.471, 0.521] |
| SimCSE-BERT (ours A02) | 0.521 [0.498, 0.546] |
| DiffCSE-BERT (ours A05) | 0.493 [0.468, 0.518] |
| SimCSE-RoBERTa (public) | 0.609 [0.575, 0.641] |
| DiffCSE-RoBERTa (public -sts) | 0.656 [0.620, 0.690] |
| SimCSE-RoBERTa (ours D01) | 0.632 [0.596, 0.667] |
| DiffCSE-RoBERTa (ours D02) | 0.666 [0.629, 0.700] |
| DiffCSE-BERT (public -trans) | 0.465 [0.443, 0.488] |
| DiffCSE-RoBERTa (public -trans) | 0.677 [0.639, 0.711] |
| DiffCSE-BERT transfer cfg (ours D03) | 0.467 [0.445, 0.490] |
| DiffCSE-RoBERTa transfer cfg (ours D04) | 0.665 [0.631, 0.698] |

| contrast | pair | log-ratio difference |
|---|---|---|
| DiffCSE - SimCSE | public_bert | -0.097 [-0.122, -0.069]* |
| DiffCSE - SimCSE | ours_bert | -0.056 [-0.073, -0.040]* |
| DiffCSE - SimCSE | public_roberta | 0.074 [0.049, 0.097]* |
| DiffCSE - SimCSE | ours_roberta | 0.052 [0.027, 0.076]* |
| trans - sts | public_bert | -0.065 [-0.089, -0.037]* |
| trans - sts | public_roberta | 0.031 [0.016, 0.046]* |
| trans - sts | ours_bert | -0.055 [-0.072, -0.036]* |
| trans - sts | ours_roberta | -0.001 [-0.022, 0.020] |

## Part 2 - STS-B test pairs that differ by one word (saved D11 cosines)

1379 pairs; 1 with identical word tokens. Verification of saved cosines: all passed.

### substitution_1: n = 53 (LOW-POWERED: wide CIs)

Gold: {'n': 53, 'mean': 3.179, 'p10': 1.04, 'p25': 2.0, 'median': 3.2, 'p75': 4.8, 'p90': 5.0}; histogram edges [0, 1, 2, 3, 4, 5] counts [5, 8, 9, 10, 21]

| model | Spearman x100 | pairwise acc x100 |
|---|---|---|
| SimCSE-BERT (public) | 79.89 [64.72, 88.42] | 81.98 [74.96, 87.53] |
| DiffCSE-BERT (public -sts) | 85.81 [75.45, 91.54] | 85.57 [80.26, 89.81] |
| SimCSE-BERT (ours A02) | 85.16 [73.11, 91.29] | 85.18 [79.52, 89.66] |
| DiffCSE-BERT (ours A05) | 85.48 [74.59, 91.19] | 85.65 [80.20, 90.10] |
| SimCSE-RoBERTa (public) | 90.74 [83.58, 94.64] | 89.39 [85.27, 93.23] |
| DiffCSE-RoBERTa (public -sts) | 89.08 [81.22, 93.49] | 87.99 [83.22, 92.13] |
| SimCSE-RoBERTa (ours D01) | 88.28 [80.70, 92.57] | 86.74 [82.32, 91.05] |
| DiffCSE-RoBERTa (ours D02) | 86.79 [78.27, 91.66] | 85.96 [81.45, 90.54] |

| pair | metric | DiffCSE - SimCSE |
|---|---|---|
| public_bert | spearman100 | 5.92 [0.85, 12.79]* |
| public_bert | pairwise_accuracy | 3.59 [0.46, 6.90]* |
| ours_bert | spearman100 | 0.31 [-5.40, 5.48] |
| ours_bert | pairwise_accuracy | 0.47 [-2.92, 3.61] |
| public_roberta | spearman100 | -1.65 [-6.22, 2.02] |
| public_roberta | pairwise_accuracy | -1.40 [-4.68, 1.55] |
| ours_roberta | spearman100 | -1.49 [-5.74, 3.02] |
| ours_roberta | pairwise_accuracy | -0.78 [-3.89, 2.45] |

Examples (gold, then SimCSE / DiffCSE cosine per pair):

| s1 | s2 | gold | public_bert | ours_bert | public_roberta | ours_roberta |
|---|---|---|---|---|---|---|
| a man is playing the drums . | a man is playing the guitar . | 2.20 | 0.745 / 0.880 | 0.878 / 0.910 | 0.700 / 0.924 | 0.906 / 0.913 |
| a man is playing a guitar . | a man is playing a trumpet . | 1.71 | 0.683 / 0.836 | 0.843 / 0.864 | 0.625 / 0.907 | 0.894 / 0.907 |
| two men are playing football . | two men are practicing football . | 3.40 | 0.872 / 0.963 | 0.971 / 0.971 | 0.924 / 0.973 | 0.982 / 0.985 |
| a man is playing a flute . | a man is playing a guitar . | 2.00 | 0.765 / 0.884 | 0.885 / 0.904 | 0.675 / 0.889 | 0.878 / 0.865 |
| a man is spitting . | a man is talking . | 0.80 | 0.536 / 0.776 | 0.751 / 0.789 | 0.583 / 0.842 | 0.871 / 0.892 |
| a soldier walks a dog . | a man walks a dog . | 3.20 | 0.925 / 0.950 | 0.953 / 0.957 | 0.845 / 0.956 | 0.948 / 0.969 |
| this is a great one ... | this is a difficult one . | 1.00 | 0.496 / 0.750 | 0.772 / 0.810 | 0.512 / 0.841 | 0.858 / 0.881 |
| what are your goals ? | what are you goals ? | 5.00 | 0.957 / 0.978 | 0.966 / 0.975 | 0.981 / 0.996 | 0.997 / 0.994 |
| i agree with the other comments . | i agree with the previous comments . | 5.00 | 0.851 / 0.936 | 0.927 / 0.953 | 0.955 / 0.979 | 0.988 / 0.983 |
| libya postpones assembly election to july 7 | libya postpones landmark election to july 7 | 4.00 | 0.927 / 0.958 | 0.962 / 0.956 | 0.951 / 0.986 | 0.989 / 0.990 |

### indel_1: n = 14 (LOW-POWERED: wide CIs)

Gold: {'n': 14, 'mean': 4.614, 'p10': 4.26, 'p25': 5.0, 'median': 5.0, 'p75': 5.0, 'p90': 5.0}; histogram edges [0, 1, 2, 3, 4, 5] counts [0, 1, 0, 0, 13]

Spearman / pairwise accuracy: **not estimable** (n = 14 < min_n = 30: descriptives and examples only).


Examples (gold, then SimCSE / DiffCSE cosine per pair):

| s1 | s2 | gold | public_bert | ours_bert | public_roberta | ours_roberta |
|---|---|---|---|---|---|---|
| train in a station . | a train in a station . | 5.00 | 0.974 / 0.992 | 0.984 / 0.989 | 0.934 / 0.975 | 0.978 / 0.977 |
| two men talking in front of a plane . | two men talking in front of a small plane . | 4.40 | 0.981 / 0.978 | 0.977 / 0.980 | 0.969 / 0.990 | 0.992 / 0.989 |
| people gathered in a room . | people gathered together in a room . | 5.00 | 0.980 / 0.984 | 0.985 / 0.987 | 0.985 / 0.994 | 0.997 / 0.995 |
| i 've had this same problem . | i had this same problem . | 5.00 | 0.874 / 0.953 | 0.941 / 0.962 | 0.932 / 0.982 | 0.969 / 0.969 |
| you answered your own question . | you have answered your own question . | 5.00 | 0.954 / 0.982 | 0.970 / 0.980 | 0.982 / 0.989 | 0.992 / 0.988 |
| you should do it . | you should never do it . | 1.00 | 0.721 / 0.916 | 0.894 / 0.929 | 0.831 / 0.913 | 0.934 / 0.928 |
| there are three options : | there are only three options : | 5.00 | 0.959 / 0.993 | 0.989 / 0.991 | 0.954 / 0.977 | 0.981 / 0.975 |
| chinese general 's son gets 10 years jail for rape | chinese general ’ s son gets 10 years ’ jail for gang-rape | 4.20 | 0.968 / 0.983 | 0.983 / 0.984 | 0.949 / 0.986 | 0.987 / 0.985 |
| on war criminals and heroes : the whitewashing of ariel sharon ŕä | on war criminals and heroes : the whitewashing of ariel sharon | 5.00 | 0.984 / 0.984 | 0.985 / 0.983 | 0.968 / 0.986 | 0.981 / 0.983 |
| russian opposition leader under house arrest | russian opposition leader placed under house arrest | 5.00 | 0.970 / 0.982 | 0.973 / 0.978 | 0.988 / 0.995 | 0.996 / 0.992 |
