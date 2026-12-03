# Changes to the upstream DiffCSE code

`code/diffcse/` is a copy of [voidism/DiffCSE](https://github.com/voidism/DiffCSE) at commit
[`33b29a38f27ddb66f05c51daa050e868aa186bec`](https://github.com/voidism/DiffCSE/tree/33b29a38f27ddb66f05c51daa050e868aa186bec)
(MIT license, see `LICENSE`, unchanged) with the changes listed below. This list was derived from
`diff -r <upstream clone> code/diffcse` and from the commit history of our working repository.

**Every new option is off by default. With all of them off, training follows the upstream code path.** We checked this before using the patched code:

- `--resume_dir` off: identical to upstream.
- The ablation options of commit 74a0114, off: 50 logged steps matched the previous code exactly at the logged precision, both on CPU (fp32) and on an RTX 8000 (fp16).

In this copy, comments and help strings of our additions were reworded so that they describe each option instead of internal run names. Code and behaviour are unchanged.

## Files that differ from upstream

| File | Change |
|---|---|
| `train.py` | new `ModelArguments` fields `skip_rtd`, `no_contrastive`, `aux_objective`, `edit_type`; new `OurTrainingArguments` fields `senteval_data_dir`, `resume_dir`, `resume_save_steps`, `resume_lock_timeout_min`, `resume_max_save_failures`; argument checks; MLM-head initialisation for `aux_objective != rtd`; deletion of generator/discriminator for `--skip_rtd`; collator method `edit_tokens` for `--edit_type`; `trainer.data_args` (resume fingerprint) |
| `diffcse/models.py` | new `conditional_inputs()` (builds discriminator input/labels for rtd / cmlm / clm and replace / insert / delete / all); `cl_forward` uses it, skips the conditional branch with `--skip_rtd`, adds the vocabulary-size loss for cmlm/clm and the `--no_contrastive` loss; `BertForCL` / `RobertaForCL.forward` pass the new `edit_*` tensors |
| `diffcse/trainers.py` | `--senteval_data_dir` for the dev evaluation; exact crash-resume (`--resume_dir`, lock + heartbeat, atomic state snapshots incl. RNG, AMP scaler, best-checkpoint snapshot) |
| `SentEval/data/downstream/` | upstream holds `download_dataset.sh`; here it is a (relative) symlink to `data/senteval/` of this repository (the same `senteval.tar` that script downloads, sha256 in `data/download/SHA256SUMS`) |
| `transformers-4.2.1/` | **not copied** (25 MB). The env build installs it from an upstream clone, see `setup/build_cs221-diffcse_env.sh` and the main README |
| `PATCHES.md` | this file (new) |

All other files (README, evaluation.py, modeling_*.py, SentEval code, run_diffcse.sh, ...) are byte-identical to upstream.

## Options added (all default off)

| Flag | Default | Used by runs in this repo | What it does | Commit |
|---|---|---|---|---|
| `--skip_rtd` | False | A02, B07, C07, D01 (SimCSE rows) | With `--lambda_weight 0`: generator, discriminator and heads are deleted before training, so time and VRAM are those of SimCSE. With λ = 0 the loss is already the SimCSE loss in upstream. Refused with λ ≠ 0. | 02e8718 |
| `--no_contrastive` | False | B08 (Table 3 "w/o contrastive loss") | loss = `lambda_weight` × RTD loss only. The contrastive similarity is still computed for logging but sends no gradient, so the encoder learns only through the sentence vector that conditions the discriminator. Requires λ > 0. We kept λ = 0.005 from the standard command; the paper does not give λ for this row. | 74a0114 |
| `--aux_objective {rtd,cmlm,clm}` | `rtd` | – | `cmlm`: conditional MLM. The discriminator gets the masked sentence and predicts the original tokens at the masked positions with a vocabulary-size head. `clm`: conditional corrective LM. The discriminator gets the generator-edited sentence and predicts the original token at every position, without COCO-LM's copy mechanism. In both cases `lm_head` starts from the pretrained MLM head. | 74a0114 |
| `--edit_type {replace,insert,delete,all}` | `replace` | – | The edit that builds the RTD input. Edit ratio = `--masking_ratio`. `insert`: [MASK] tokens are inserted and then filled by the generator; label 1 marks inserted tokens. `delete`: tokens are deleted; label 1 marks a token whose preceding token was deleted. `all`: one of the three edits is drawn per sentence. | 74a0114 |
| `--senteval_data_dir DIR` | None (= `./SentEval/data`) | – | SentEval `task_path` used for the dev evaluation during training (meant for a Vietnamese STS-B dev copy) | a703866 |
| `--resume_dir DIR --resume_save_steps N` (+ `--resume_lock_timeout_min`, `--resume_max_save_failures`) | off | – (all reported runs ran without it) | Writes the full training state every N steps and resumes exactly from it. Tested bit-identical to an uninterrupted run (kill + resume, DiffCSE and SimCSE). | 509707f, 38d1ea3, 6506d3e |

`--aux_objective`, `--edit_type` and `--senteval_data_dir` were written for further ablations (conditional MLM / corrective LM; insert / delete edits) and for Vietnamese training. No results with these options are part of this repository.

## Which code each run used

Each training run records the commit of our working repository that it ran in `experiments/<run>/config.json` (`commit`) and in `cmd.txt`:

- Commit `e71ead3` (= upstream + `--skip_rtd`): A02, A05, A08–A10, B07, D01–D03.
- Commit `b4ba202` (adds the 74a0114 options, which are off unless the run sets them): A11–A13, B01–B06, B08, C01–C05, C07.

The current `code/diffcse` contains everything those commits contain. With the options at their defaults it runs the same code path.

## Upstream files not used

Not used for training: `run_diffcse.sh` (we launch through `code/scripts/run_one.sh` or directly with `train.py`, see README) and `diffcse_evaluation.ipynb`. Both are kept unchanged.
