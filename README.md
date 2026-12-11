# DiffCSE: Reproduction at Full Budget and Evaluation on New Datasets

**Course:** CS221 – Natural Language Processing (Xử lý ngôn ngữ tự nhiên)
**Group 13**

| Member | Student ID |
|---|---|
| Nguyễn Khang | 24520749 |
| Nguyễn Thị Vân Anh | 24520119 |
| Nguyễn Thị Ngọc Như | 24521278 |
| Lâm Ngọc Quang Phúc | 24521378 |

**Paper:** Yung-Sung Chuang et al., *DiffCSE: Difference-based Contrastive Learning for Sentence Embeddings*, NAACL 2022, [arXiv:2204.10298](https://arxiv.org/abs/2204.10298).
**Upstream code:** [voidism/DiffCSE](https://github.com/voidism/DiffCSE) @ [`33b29a38f27ddb66f05c51daa050e868aa186bec`](https://github.com/voidism/DiffCSE/tree/33b29a38f27ddb66f05c51daa050e868aa186bec).

## Summary

We rebuilt the experimental pipeline of DiffCSE around the authors' released code and ran four things.

1. **Eval stack check.** We evaluated the authors' public checkpoints. They match the paper to within 0.01 points on every STS and transfer average.
2. **Training DiffCSE from scratch at the paper's full budget.** We trained DiffCSE on 1M Wikipedia sentences for 2 epochs (batch 64, 31,252 steps). The checkpoint was selected on STS-B dev every 125 steps, with seed 42. We did this for BERT-base and RoBERTa-base, plus DiffCSE's transfer configuration. As in the paper's Table 1, the SimCSE baseline is the original SimCSE checkpoint released by its authors; we re-ran it ourselves and obtain the paper's numbers (76.25 BERT, 76.56 RoBERTa).
3. **Ablations.** We ran the paper's ablations:
   - λ;
   - masking ratio;
   - BatchNorm;
   - the "w/o contrastive" objective;
   - generator size;
   - additional MLM positives.

   We also re-ran the embedding analysis: retrieval, alignment/uniformity, and the cosine distributions.
4. **New datasets (our addition).** We compared DiffCSE (the public checkpoints and our own) with the original SimCSE checkpoints on five datasets the paper does not use:
   - BIOSSES (biomedical);
   - STS17 en-en;
   - STS22 en (long news articles);
   - PAWS (word-order paraphrases);
   - ViSTS (Vietnamese, zero-shot).

   A paired-bootstrap analysis then examines where and why the two methods differ.
5. **Controlled perturbation probe (our addition).** DiffCSE claims its embeddings become *sensitive* to word replacements. We test this directly: we take 1,000 STS-B sentences, edit each one in exactly one way (replace 1–3 words, swap two words, delete a word, insert "not", or only change the final punctuation), and measure how far the embedding moves. We did this for 12 checkpoints, with hypotheses written down before the run (see [Controlled perturbation probe](#controlled-perturbation-probe-prb)).

Main findings:

- The public DiffCSE-BERT checkpoint beats public SimCSE-BERT by 2.24 points on the 7-task STS average (78.49 vs 76.25) and by 3.74 points on STS-B test (80.59 vs 76.85).
- Our own single-seed DiffCSE-BERT (77.45 STS avg) also beats the original SimCSE-BERT, by 1.20 points (paper: 2.24), and by 2.83 points on STS-B test (paired bootstrap CI excludes 0). Our DiffCSE-BERT in the transfer configuration beats it on the 7 transfer tasks by 0.89 (86.71 vs 85.82; paper: 1.05). Our DiffCSE-RoBERTa (75.97) stays 0.59 below the original SimCSE-RoBERTa (76.56).
- On the three new English STS sets (BIOSSES, STS17, STS22), every DiffCSE-BERT checkpoint (public and ours) scores above the original SimCSE-BERT; the only gain whose paired-bootstrap CI excludes 0 is public DiffCSE-BERT on STS17. On STS-B test, the DiffCSE-BERT gain is largest on pairs with high word overlap (public +8.15, ours +4.73). On PAWS and on Vietnamese, DiffCSE does not help consistently (our DiffCSE-BERT is below SimCSE on both).
- Every model is close to chance on PAWS.
- English models lose to an untrained multilingual BERT on Vietnamese. One reason: the `bert-base-uncased` tokenizer strips Vietnamese diacritics.
- **DiffCSE embeddings do not move more than SimCSE embeddings when words are replaced**, even though word replacement is exactly what DiffCSE is trained on. For BERT they move *less*; for RoBERTa the two metrics disagree. Reading the code explains why: the replaced sentence never goes through the sentence encoder. A separate discriminator reads it, together with the embedding of the original sentence. The loss therefore only asks the embedding to *contain* token information; it never asks the embedding of an edited sentence to be *far* from the original.
- **DiffCSE squeezes the embedding space** (high cosine for every pair): two random sentences have cosine 0.32 with SimCSE-BERT but 0.63 with public DiffCSE-BERT (0.65 with ours). Cosine thresholds therefore cannot be shared between the two models.
- **The transfer configuration (λ = 0.05) makes BERT embeddings react more to surface form** (punctuation, word order, "not"), not specifically to meaning. Our own D03 reproduces this pattern of the public checkpoint.

The full report, in Vietnamese, is [`docs/report_vi.md`](docs/report_vi.md). Every number in the [Results](#results) section below names its source file under `experiments/`.

### What the paper does

SimCSE learns sentence embeddings by contrasting two dropout views of the same sentence. Its training is *insensitive* to small changes of the sentence. DiffCSE adds a second, *sensitive* objective:

1. Some tokens of the sentence are masked.
2. A frozen generator (DistilBERT) fills in the masked tokens.
3. A conditional discriminator, which receives the sentence embedding in place of its [CLS] input, predicts which tokens were replaced (replaced-token detection, RTD).

The total loss is `L_contrastive + λ · L_RTD`. A BatchNorm projector is also used. The paper reports gains over SimCSE on 7 STS tasks and 7 transfer tasks, with ablations in Tables 3–8 and 15 and an embedding analysis in Tables 9–11 and Figure 2.

### What we ran

Run IDs (A02, B01, …) are the names of the experiment folders and of the entries in `code/configs/runs.json`.

| Experiment | Run IDs | Paper table |
|---|---|---|
| Public checkpoints on STS / transfer (eval only) | A01, C17, D05-public | 1, 2 |
| DiffCSE-BERT, 1M sentences | A05 | 1, 3–8 |
| DiffCSE-RoBERTa, 1M sentences | D02 | 1 |
| λ = 0 control runs with DiffCSE's recipe (SimCSE loss only; A02 is the λ = 0 / BatchNorm row of the ablations) | A02 (BERT), D01 (RoBERTa) | 5, 8 |
| Fresh re-run of the original SimCSE checkpoints on STS test | A01b | 1 |
| DiffCSE-BERT, transfer configuration (+ transfer test of our checkpoints) | D03 (+ D05-ours) | 2 |
| DiffCSE-RoBERTa, transfer configuration (STS test only; used by the probe) | D04 | 2 |
| DiffCSE-BERT, λ = 0.0001 / 0.0005 / 0.001 / 0.01 / 0.05 / 0.1 | A08–A13 | 8 |
| DiffCSE-BERT, masking ratio 0.15 / 0.20 / 0.25 / 0.40 / 0.50 | B01–B05 | 7 |
| DiffCSE-BERT and SimCSE-BERT without BatchNorm | B06, B07 | 5 |
| DiffCSE-BERT without the contrastive loss | B08 | 3 |
| DiffCSE-BERT with generator BERT-large / base / medium / small / mini | C01–C05 | 6 |
| SimCSE-BERT with additional MLM-15% positives (static augmented data) | C07 | 15 |
| SimCSE-BERT with additional negatives: MLM / insert / delete 15% (static augmented data) | C10, C11, C12 | 15 |
| Embedding analysis (retrieval, alignment/uniformity, cosine plots) | A15 (public checkpoints and our DiffCSE) | 9, 10, 11, Fig. 2 |
| New English datasets: BIOSSES, STS17 en-en, STS22 en, PAWS | D11 | – |
| Vietnamese ViSTS, zero-shot | D12 | – |
| Analysis of DiffCSE vs the original SimCSE on the new data | ANA (public DiffCSE), ANA2 (our DiffCSE) | – |
| Controlled perturbation probe (12 checkpoints, eval only) + STS-B pairs that differ by one word | PRB | – |
| Extra baseline: public [PromptBERT](https://huggingface.co/royokong/unsup-PromptBERT) checkpoint (**not part of the report**) | D06 (+ rows in D11, D12) | – |

## Repository layout

```
.                                   (about 280 MB in total; no file is larger than 45 MB)
├── README.md                       this file
├── code/                     1.1 MB
│   ├── diffcse/                    DiffCSE fork (upstream 33b29a38 + our default-off options; PATCHES.md; LICENSE = upstream MIT)
│   ├── scripts/                    our scripts: per-run training driver, eval runners, analysis, data download/generation
│   ├── configs/                    run definitions (runs.json), pinned models (models.json), eval / analysis configs
│   └── promptbert/                 prompt_encoder.py only (our PromptBERT-style encoder for the extra baseline)
├── setup/                          env build scripts, lock + freeze files, build/download logs, relocate.sh
├── data/                     137 MB
│   ├── senteval/                   SentEval data (7 STS + 7 transfer tasks, STS-B dev), extracted (86 MB)
│   ├── download/                   wiki1m_for_simcse.txt.gz (43 MB) + SHA256SUMS + .gz.sha256 (training corpus)
│   ├── new_en/                     BIOSSES, STS17 en-en, STS22 en, PAWS test files at pinned HF revisions (+ provenance)
│   ├── vi/vists/                   ViSTS (7 Vietnamese STS test sets) at a pinned HF revision (+ provenance)
│   └── vi/vi-stsbenchmark/         Vietnamese STS-B TSV (only used to build a Vietnamese SentEval copy; no Vietnamese training was run)
├── experiments/              143 MB  one folder per run: configs, commands, logs, metrics, per-pair cosines (no weights)
├── checkpoints/                    README.md (sizes, sha256, hosting / restoring) + checkpoints.tsv
├── docs/report_vi.md               full project report (Vietnamese)
└── slides/                         presentation (added later)
```

This folder is a snapshot exported from our working repository. Model weights, caches and large intermediate files were left out; see [Large artifacts not in this repository](#large-artifacts-not-in-this-repository).

Files under `experiments/` are kept as produced. They contain the absolute paths of the original server (`/AIClub_NAS/core_baotg/khang/CS221/...`), which correspond to the root of this repository. Files under `code/` and `setup/` contain the same paths. [`setup/relocate.sh`](setup/relocate.sh) rewrites them for a new machine (see [Environment](#environment)).

## Hardware and run time

| Device | Used for | Precision |
|---|---|---|
| NVIDIA Quadro RTX 8000 48 GB (Turing, sm_75) | training (20 runs); STS test of public checkpoints (A01) | fp16 (`--fp16`, native AMP) |
| NVIDIA GeForce RTX 2080 Ti 11 GB (Turing, the GPU model used by the paper), second server | training (9 runs: A05, A08, A10, B01, B05, B08, C03, C05, D03) | fp16 |
| NVIDIA Tesla P40 24 GB (Pascal) | evaluation only: transfer tests (C17, D05), A15, D06, D11, D12, PRB, re-run of the original SimCSE (A01b) | fp32 |

All GPUs were shared with other users, and each RTX 8000 often ran two of our training runs at once. That explains the spread of the run times below.

Training time is `train_runtime` from `experiments/<run>/out/train_results.txt`. It includes the STS-B/SICK-R dev evaluations every 125 steps. Every run did 31,252 steps, except D04 (batch 128, so 15,626 steps).

| Run | GPU | Hours | | Run | GPU | Hours |
|---|---|---:|---|---|---|---:|
| A02 SimCSE-BERT | RTX 8000 | 8.47 | | B03 mask 0.25 | RTX 8000 | 13.36 |
| A05 DiffCSE-BERT | 2080 Ti | 7.30 | | B04 mask 0.40 | RTX 8000 | 13.47 |
| D01 SimCSE-RoBERTa | RTX 8000 | 5.59 | | B05 mask 0.50 | 2080 Ti | 6.85 |
| D02 DiffCSE-RoBERTa | RTX 8000 | 12.55 | | B06 DiffCSE w/o BN | RTX 8000 | 12.48 |
| D03 DiffCSE transfer cfg | 2080 Ti | 6.97 | | B07 SimCSE w/o BN | RTX 8000 | 8.19 |
| A08 λ 0.0001 | 2080 Ti | 9.10 | | B08 w/o contrastive | 2080 Ti | 6.99 |
| A09 λ 0.0005 | RTX 8000 | 11.49 | | C01 gen. BERT-large | RTX 8000 | 12.11 |
| A10 λ 0.001 | 2080 Ti | 6.76 | | C02 gen. BERT-base | RTX 8000 | 12.54 |
| A11 λ 0.01 | RTX 8000 | 8.60 | | C03 gen. BERT-medium | 2080 Ti | 6.36 |
| A12 λ 0.05 | RTX 8000 | 8.90 | | C04 gen. BERT-small | RTX 8000 | 9.80 |
| A13 λ 0.1 | RTX 8000 | 14.46 | | C05 gen. BERT-mini | 2080 Ti | 5.67 |
| B01 mask 0.15 | 2080 Ti | 7.96 | | C07 SimCSE + MLM positives | RTX 8000 | 8.18 |
| B02 mask 0.20 | RTX 8000 | 15.60 | | C10 SimCSE + MLM negatives | RTX 8000 | 6.62 |
| D04 DiffCSE-RoBERTa transfer cfg | RTX 8000 | 5.71 | | C11 SimCSE + insert negatives | RTX 8000 | 5.94 |
| | | | | C12 SimCSE + delete negatives | RTX 8000 | 10.27 |

On the 2080 Ti, the peak VRAM of our own process was 10,444–10,798 MiB (`peak_vram_mib` in `status.json` for 8 of the 9 runs there; A05 has no value). On the RTX 8000 the container could not see process IDs, so `status.json` there records the **card-level** peak, including other users' jobs (`peak_vram_kind` says so).

Evaluation times (from the `*.done` files):

- 7 STS test sets: 168–265 s per model on an RTX 8000 (A01).
- 7 transfer test sets: 9,176–13,896 s (2.5–3.9 h) per model on a P40 (C17, D05).
- Perturbation probe, all 12 checkpoints: about 10 minutes on one P40 (PRB).

## Environment

### Dependencies

Main env `cs221-diffcse`: Python 3.9.25. Versions are from [`setup/requirements-cs221-diffcse.freeze.txt`](setup/requirements-cs221-diffcse.freeze.txt), the `pip freeze` of the env that produced the results. The build installs from [`setup/requirements-cs221-diffcse.lock.txt`](setup/requirements-cs221-diffcse.lock.txt), which is the same list without pip, wheel and transformers.

| Package | Version | Link | Used for |
|---|---|---|---|
| Python | 3.9.25 | [python.org](https://www.python.org/downloads/) (installed by uv) | interpreter |
| uv | any recent | [github.com/astral-sh/uv](https://github.com/astral-sh/uv) | building the venvs |
| torch | 1.7.1+cu110 | [PyTorch cu110 wheel index](https://download.pytorch.org/whl/cu110/torch_stable.html) | training / encoding (CUDA 11.0; runs on sm_61 and sm_75) |
| transformers | 4.2.1 (**copy bundled in the DiffCSE repo**) | [voidism/DiffCSE/transformers-4.2.1](https://github.com/voidism/DiffCSE/tree/33b29a38f27ddb66f05c51daa050e868aa186bec/transformers-4.2.1) | models, Trainer. Differs from [PyPI 4.2.1](https://pypi.org/project/transformers/4.2.1/) by an optional `cls_input` argument of the BERT/RoBERTa encoders |
| tokenizers | 0.9.4 | [pypi.org/project/tokenizers/0.9.4](https://pypi.org/project/tokenizers/0.9.4/) | fast tokenizers (transformers) |
| datasets | 1.2.1 | [pypi.org/project/datasets/1.2.1](https://pypi.org/project/datasets/1.2.1/) | loading the training text / CSV files |
| dill | 0.3.3 | [pypi.org/project/dill/0.3.3](https://pypi.org/project/dill/0.3.3/) | datasets serialization (must stay 0.3.3 for datasets 1.2.1) |
| multiprocess | 0.70.11.1 | [pypi.org/project/multiprocess/0.70.11.1](https://pypi.org/project/multiprocess/0.70.11.1/) | datasets dependency |
| pyarrow | 3.0.0 | [pypi.org/project/pyarrow/3.0.0](https://pypi.org/project/pyarrow/3.0.0/) | datasets backend; reading the PAWS parquet file |
| xxhash | 4.1.0 | [pypi.org/project/xxhash/4.1.0](https://pypi.org/project/xxhash/4.1.0/) | datasets dependency |
| numpy | 1.19.5 | [pypi.org/project/numpy/1.19.5](https://pypi.org/project/numpy/1.19.5/) | arrays, vectors, bootstrap |
| scipy | 1.5.4 | [pypi.org/project/scipy/1.5.4](https://pypi.org/project/scipy/1.5.4/) | Spearman / Pearson correlation |
| scikit-learn | 0.24.0 | [pypi.org/project/scikit-learn/0.24.0](https://pypi.org/project/scikit-learn/0.24.0/) | SentEval classifiers; average precision / ROC-AUC (PAWS) |
| threadpoolctl | 3.7.0 | [pypi.org/project/threadpoolctl/3.7.0](https://pypi.org/project/threadpoolctl/3.7.0/) | scikit-learn dependency |
| joblib | 1.5.3 | [pypi.org/project/joblib/1.5.3](https://pypi.org/project/joblib/1.5.3/) | scikit-learn / sacremoses dependency |
| pandas | 1.1.5 | [pypi.org/project/pandas/1.1.5](https://pypi.org/project/pandas/1.1.5/) | datasets dependency; reading the new-data files |
| python-dateutil | 3.0.0 | [pypi.org/project/python-dateutil/3.0.0](https://pypi.org/project/python-dateutil/3.0.0/) | pandas dependency |
| pytz | 2026.6 | [pypi.org/project/pytz/2026.6](https://pypi.org/project/pytz/2026.6/) | pandas dependency |
| tzdata | 2026.6 | [pypi.org/project/tzdata/2026.6](https://pypi.org/project/tzdata/2026.6/) | pandas dependency |
| prettytable | 2.1.0 | [pypi.org/project/prettytable/2.1.0](https://pypi.org/project/prettytable/2.1.0/) | result tables printed by `evaluation.py` |
| wcwidth | 0.9.5 | [pypi.org/project/wcwidth/0.9.5](https://pypi.org/project/wcwidth/0.9.5/) | prettytable dependency |
| tqdm | 4.49.0 | [pypi.org/project/tqdm/4.49.0](https://pypi.org/project/tqdm/4.49.0/) | progress bars |
| sacremoses | 0.1.1 | [pypi.org/project/sacremoses/0.1.1](https://pypi.org/project/sacremoses/0.1.1/) | transformers dependency |
| click | 8.1.8 | [pypi.org/project/click/8.1.8](https://pypi.org/project/click/8.1.8/) | sacremoses dependency |
| regex | 2026.1.15 | [pypi.org/project/regex/2026.1.15](https://pypi.org/project/regex/2026.1.15/) | tokenization (transformers) |
| filelock | 3.19.1 | [pypi.org/project/filelock/3.19.1](https://pypi.org/project/filelock/3.19.1/) | cache locks (transformers / datasets) |
| packaging | 26.3 | [pypi.org/project/packaging/26.3](https://pypi.org/project/packaging/26.3/) | version checks |
| requests | 2.32.5 | [pypi.org/project/requests/2.32.5](https://pypi.org/project/requests/2.32.5/) | downloads (transformers / datasets) |
| urllib3 | 1.26.20 | [pypi.org/project/urllib3/1.26.20](https://pypi.org/project/urllib3/1.26.20/) | requests dependency |
| certifi | 2026.11.20 | [pypi.org/project/certifi/2026.11.20](https://pypi.org/project/certifi/2026.11.20/) | requests dependency (CA bundle) |
| charset-normalizer | 3.5.2 | [pypi.org/project/charset-normalizer/3.5.2](https://pypi.org/project/charset-normalizer/3.5.2/) | requests dependency |
| idna | 3.20 | [pypi.org/project/idna/3.20](https://pypi.org/project/idna/3.20/) | requests dependency |
| six | 1.17.0 | [pypi.org/project/six/1.17.0](https://pypi.org/project/six/1.17.0/) | compatibility helper (dependency) |
| typing-extensions | 4.16.0 | [pypi.org/project/typing-extensions/4.16.0](https://pypi.org/project/typing-extensions/4.16.0/) | typing backports (dependency) |
| pip / setuptools / wheel | 26.0.1 / 59.8.0 / 0.48.0 | [pip 26.0.1](https://pypi.org/project/pip/26.0.1/), [setuptools 59.8.0](https://pypi.org/project/setuptools/59.8.0/), [wheel 0.48.0](https://pypi.org/project/wheel/0.48.0/) | installing packages |

Second env `cs221-vidata`, used only to rebuild the Vietnamese Wikipedia sentences, see [`setup/requirements-cs221-vidata.freeze.txt`](setup/requirements-cs221-vidata.freeze.txt):

| Package | Version | Link | Used for |
|---|---|---|---|
| wikiextractor | 3.0.6 | [pypi.org/project/wikiextractor/3.0.6](https://pypi.org/project/wikiextractor/3.0.6/) | Wikipedia dump → plain text |

Optional, for the Figure-2 PNG of A15 only: **matplotlib** ([pypi.org/project/matplotlib](https://pypi.org/project/matplotlib/)). It runs in a separate Python (`plot_python` in the A15 configs); its version was not recorded.

The build log, [`setup/logs/build_cs221-diffcse_env.log`](setup/logs/build_cs221-diffcse_env.log), ends with torch 1.7.1+cu110 / CUDA 11.0, transformers 4.2.1, datasets 1.2.1 and numpy 1.19.5 on a Quadro RTX 8000 (7, 5), and a passing fp16 matmul check.

### Step-by-step build

Run from the repository root, on Linux with an NVIDIA driver that supports CUDA 11.0:

```bash
# 0. get the upstream repo: the env installs its bundled transformers-4.2.1 (not copied here)
git clone https://github.com/voidism/DiffCSE.git external/DiffCSE
git -C external/DiffCSE checkout 33b29a38f27ddb66f05c51daa050e868aa186bec

# 1. point the absolute paths of code/ and setup/ to this clone
#    (defaults: --cache ./cache --envs ./envs --uv $(command -v uv); add --dry-run to only list the files)
bash setup/relocate.sh --cache "$PWD/cache" --envs "$PWD/envs" --uv "$(command -v uv)"

# 2. build envs/cs221-diffcse with uv (Python 3.9.25, locked requirements with --no-deps,
#    torch from the cu110 index, then the bundled transformers-4.2.1); prints a CUDA/fp16 check at the end
bash setup/build_cs221-diffcse_env.sh
source envs/cs221-diffcse/bin/activate

# 3. (only to rebuild the Vietnamese Wikipedia sentences) wikiextractor env
bash setup/build_cs221-vidata_env.sh
```

`build_cs221-diffcse_env.sh` rewrites `setup/requirements-cs221-diffcse.freeze.txt` with the freeze of the new env, so `git diff` shows any difference from ours.

Without uv, the equivalent steps are below. We did not run them.

```bash
python3.9 -m venv envs/cs221-diffcse
envs/cs221-diffcse/bin/pip install --no-deps -f https://download.pytorch.org/whl/cu110/torch_stable.html \
    -r setup/requirements-cs221-diffcse.lock.txt
envs/cs221-diffcse/bin/pip install --no-deps ./external/DiffCSE/transformers-4.2.1
```

### Environment variables used by every job

```bash
export CACHE=$PWD/cache                       # same value as relocate.sh --cache
export HF_HOME=$CACHE HF_HUB_CACHE=$CACHE/hub TRANSFORMERS_CACHE=$CACHE/transformers \
       TORCH_HOME=$CACHE/torch XDG_CACHE_HOME=$CACHE UV_CACHE_DIR=$CACHE/uv PIP_CACHE_DIR=$CACHE/pip
export CUDA_DEVICE_ORDER=PCI_BUS_ID           # GPU indices = nvidia-smi indices
export CUDA_VISIBLE_DEVICES=0                 # exactly ONE GPU per process
export TRANSFORMERS_OFFLINE=1                 # eval jobs: every model is loaded from a local folder
export TOKENIZERS_PARALLELISM=false
umask 000                                     # optional; we used it so files stay writable on the shared NFS
```

Why these variables:

- The cache variables keep the HF, torch and pip caches out of `$HOME`. transformers 4.2.1 reads `TRANSFORMERS_CACHE` and uses the old cache layout, not `hub/models--*`.
- **`CUDA_VISIBLE_DEVICES` must name a single GPU.** The transformers 4.2.1 `Trainer` wraps the model in `DataParallel` over all visible GPUs. With two visible GPUs, the effective batch would double to 2 × 64, which is not the paper's recipe.
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes the indices match `nvidia-smi`.
- Do **not** set `HF_DATASETS_OFFLINE` for the first training run. `datasets` 1.2.1 fetches its `text` / `csv` loader scripts from GitHub into `$HF_HOME/modules`.

## Data

| Dataset | Used for | Source (pinned revision) | Size | License (as stated by the source) | In this repo | How to (re)download |
|---|---|---|---|---|---|---|
| wiki1m_for_simcse.txt (1,000,000 Wikipedia sentences; `datasets` 1.2.1 reads 1,000,001 rows) | all training | [princeton-nlp/datasets-for-simcse: wiki1m_for_simcse.txt](https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse/blob/main/wiki1m_for_simcse.txt) (upstream `data/download_wiki.sh`); sha256 `7b1825863a99aa76479b0456f7c210539dfaeeb69598b41fb4de4f524dd5a706` | 120,038,621 B (gz 44,938,873 B) | not stated on the dataset card; Wikipedia text is CC BY-SA | `data/download/wiki1m_for_simcse.txt.gz` | `gunzip -k data/download/wiki1m_for_simcse.txt.gz && (cd data/download && sha256sum -c --ignore-missing SHA256SUMS)`, or [download the original](https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse/resolve/main/wiki1m_for_simcse.txt) |
| [SentEval](https://github.com/facebookresearch/SentEval) data (STS12–16, STS-B, SICK-R, MR, CR, SUBJ, MPQA, SST-2, TREC, MRPC) | all STS / transfer evals, dev selection | [princeton-nlp/datasets-for-simcse: senteval.tar](https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse/blob/main/senteval.tar) (upstream `SentEval/data/downstream/download_dataset.sh`); sha256 `bc43c148f7be97471c78fc4255399d3158cb99dfe8f2221999c918338b138c38` | 86 MB extracted | per task (e.g. `data/senteval/STS/STSBenchmark/LICENSE.txt`) | `data/senteval/` (extracted); `code/diffcse/SentEval/data/downstream` is a symlink to it | `wget https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse/resolve/main/senteval.tar && tar xf senteval.tar -C data/senteval` |
| BIOSSES | D11 | [mteb/biosses-sts @ f4f1265a](https://huggingface.co/datasets/mteb/biosses-sts/tree/f4f1265a7a4b0c99e6da09859b887bdb1f36d8ed) `test.jsonl.gz` | 100 pairs, 11 KB | unknown (HF card) | `data/new_en/biosses/` | `cd code/scripts && python download_new_en.py --config ../configs/D11_data.json` |
| STS17 en-en | D11 | [mteb/sts17-crosslingual-sts @ bb1de64e](https://huggingface.co/datasets/mteb/sts17-crosslingual-sts/tree/bb1de64ee6fd9ccd66e0bdbadcafe990f652d887) `test/en-en.jsonl.gz` | 250 pairs, 9 KB | unknown (HF card) | `data/new_en/sts17_en_en/` | same |
| STS22 en | D11 | [mteb/sts22-crosslingual-sts @ 91d97a5b](https://huggingface.co/datasets/mteb/sts22-crosslingual-sts/tree/91d97a5b9d761e285ac3e1b4f239797bbd21c4b8) `test/en.jsonl.gz` | 197 pairs, 425 KB | unknown (HF card) | `data/new_en/sts22_en/` | same |
| PAWS (labeled_final, test) | D11 | [google-research-datasets/paws @ 161ece95](https://huggingface.co/datasets/google-research-datasets/paws/tree/161ece9501cf0a11f3e48bd356eaa82de46d6a09) `labeled_final/test-00000-of-00001.parquet` | 8,000 pairs, 1.2 MB | card: "may be freely used for any purpose" (acknowledge Google) | `data/new_en/paws_labeled_final_test/` | same |
| ViSTS (7 Vietnamese STS test sets) | D12 | [anti-ai/ViSTS @ 2368879e](https://huggingface.co/datasets/anti-ai/ViSTS/tree/2368879e681c277a1da7e013b3f4ae8573e88c4f) `test/{sts12,sts13,sts14,sts15,sts16,stsb,sickr_sts}/*_vi.jsonl` | 3,108 / 1,500 / 3,750 / 3,000 / 1,186 / 1,379 / 9,927 pairs, 4.6 MB | MIT (HF card) | `data/vi/vists/` | `cd code/scripts && python download_new_en.py --config ../configs/D12_vists_data.json` |
| Vietnamese STS-B (train/dev/test) | Vietnamese SentEval copy only (no Vietnamese training was run) | [doanhieung/stsbenchmark-sts-vi @ ee617880](https://huggingface.co/datasets/doanhieung/stsbenchmark-sts-vi/tree/ee617880bd2dcf4fcea27f7161a9580449f8bf05) (requested as `doanhieung/vi-stsbenchmark`, which redirects) | 8,628 rows, 1.8 MB | not stated on the HF card | `data/vi/vi-stsbenchmark/` | `cd code/scripts && python make_vi_senteval.py --config ../configs/D12_vi_senteval.json` |

Every downloaded file has a `<file>.provenance.json` with the URL, bytes, sha256, rows, columns and UTC time. The download logs are kept: `data/new_en/download.log`, `data/vi/vists_download.log`, `data/vi/make_vi_senteval.log`.

## Pretrained models

`code/configs/models.json` pins 18 Hugging Face repos (the table below lists those used by the runs in this repository), giving the revision and the size and sha256 of every file. `code/scripts/download_models.py` downloads exactly those files from `https://huggingface.co/<repo>/resolve/<revision>/<file>` into plain folders that transformers 4.2.1 can load. Each file is written to `.part` first and then renamed, and files that are already present and verified are skipped:

```bash
cd code/scripts
python download_models.py --config ../configs/models.json --out "$CACHE/cs221_models"            # all (about 11 GB)
python download_models.py --config ../configs/models.json --out "$CACHE/cs221_models" \
    --only bert-base-uncased distilbert-base-uncased                                                # a subset
```

`pin_models.py` adds new repos to `models.json`. It resolves the current commit through the Hub API, downloads the files and records their sizes and hashes:

```bash
python pin_models.py --config ../configs/models.json --out "$CACHE/cs221_models" <repo_id> [<repo_id> ...]
```

`runs.json` and the eval configs name models as folders under `$CACHE/cs221_models/<repo_id>`. After `relocate.sh`, that is where the original paths `/AIClub_NAS/core_baotg/khang/cache/cs221_models/<repo_id>` point.

| Role | Model | Revision |
|---|---|---|
| encoder (BERT runs), generator C02 | [bert-base-uncased](https://huggingface.co/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) | `86b5e0934494bd15c9632b12f734a8a67f723594` |
| generator (BERT runs) | [distilbert-base-uncased](https://huggingface.co/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be) | `12040accade4e8a0f71eabdb258fecc2e7e948be` |
| encoder (RoBERTa runs) | [roberta-base](https://huggingface.co/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b) | `e2da8e2f811d1448a5b465c236feacd80ffbac7b` |
| generator (RoBERTa runs) | [distilroberta-base](https://huggingface.co/distilroberta-base/tree/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b) | `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b` |
| generator C01 | [bert-large-uncased](https://huggingface.co/bert-large-uncased/tree/6da4b6a26a1877e173fca3225479512db81a5e5b) | `6da4b6a26a1877e173fca3225479512db81a5e5b` |
| generator C03 | [google/bert_uncased_L-8_H-512_A-8](https://huggingface.co/google/bert_uncased_L-8_H-512_A-8/tree/53b17ea0d90728ac770dfd13fcb3abdc75e4f4bf) | `53b17ea0d90728ac770dfd13fcb3abdc75e4f4bf` |
| generator C04 | [google/bert_uncased_L-4_H-512_A-8](https://huggingface.co/google/bert_uncased_L-4_H-512_A-8/tree/606e4d55252882ac25ba1f1d1a182075830f5a90) | `606e4d55252882ac25ba1f1d1a182075830f5a90` |
| generator C05 | [google/bert_uncased_L-4_H-256_A-4](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4/tree/387825ce42dbb39b87911cdf8e383ee3b25184f8) | `387825ce42dbb39b87911cdf8e383ee3b25184f8` |
| untrained multilingual baseline (D12); tokenizer analysis | [bert-base-multilingual-cased](https://huggingface.co/bert-base-multilingual-cased/tree/3f076fdb1ab68d5b2880cb87a0886f315b8146f8) | `3f076fdb1ab68d5b2880cb87a0886f315b8146f8` |
| public DiffCSE-BERT, STS (A01, A15, D11, D12) | [voidism/diffcse-bert-base-uncased-sts](https://huggingface.co/voidism/diffcse-bert-base-uncased-sts/tree/ea605f716bd57f97407640374487c2c9effc94af) | `ea605f716bd57f97407640374487c2c9effc94af` |
| public DiffCSE-RoBERTa, STS (A01, D11, D12) | [voidism/diffcse-roberta-base-sts](https://huggingface.co/voidism/diffcse-roberta-base-sts/tree/86997f384192a00b3fdc451cf1d2ec47d32fa138) | `86997f384192a00b3fdc451cf1d2ec47d32fa138` |
| public DiffCSE-BERT, transfer (D05, D11) | [voidism/diffcse-bert-base-uncased-trans](https://huggingface.co/voidism/diffcse-bert-base-uncased-trans/tree/77046440b79536bb8d37842cf86034f69a8577bd) | `77046440b79536bb8d37842cf86034f69a8577bd` |
| public DiffCSE-RoBERTa, transfer (D05, D11) | [voidism/diffcse-roberta-base-trans](https://huggingface.co/voidism/diffcse-roberta-base-trans/tree/dbb7e08e18ee620b97dd1702f626bc54b277ba94) | `dbb7e08e18ee620b97dd1702f626bc54b277ba94` |
| public SimCSE-BERT (A01, C17, A15, D11, D12) | [princeton-nlp/unsup-simcse-bert-base-uncased](https://huggingface.co/princeton-nlp/unsup-simcse-bert-base-uncased/tree/218baf6bc48c463a53f5b4e1c568299537fab124) | `218baf6bc48c463a53f5b4e1c568299537fab124` |
| public SimCSE-RoBERTa (A01, C17, D11, D12) | [princeton-nlp/unsup-simcse-roberta-base](https://huggingface.co/princeton-nlp/unsup-simcse-roberta-base/tree/db28710348cf9f33a2be25c505f98f0fbbbfe768) | `db28710348cf9f33a2be25c505f98f0fbbbfe768` |
| public PromptBERT, extra baseline (D06, D11, D12) | [royokong/unsup-PromptBERT](https://huggingface.co/royokong/unsup-PromptBERT/tree/28293905ecad4140f96be6495c1415ab8fffe907) | `28293905ecad4140f96be6495c1415ab8fffe907` |

Our own trained checkpoints are listed in [`checkpoints/README.md`](checkpoints/README.md).

## Reproducing the results

All commands assume the following setup:

- The repository root is the current directory.
- `relocate.sh` has been run.
- `source envs/cs221-diffcse/bin/activate` has been run.
- The variables of [Environment](#environment) are exported.
- `export ROOT=$PWD`.

Output folders must be **absolute** paths, because the runners `cd` into the code folder. Use a **new** output folder: the runners skip results that already exist with the same key, so re-running into a shipped `experiments/` folder would reuse the stored numbers.

Every eval folder in `experiments/` also has the exact launcher we used (`run.sh` and/or `cmd.txt`, with the original absolute paths), for reference.

### (a) Public checkpoints: STS and transfer tests (A01, C17, D05-public)

`code/scripts/eval_models.sh <models.tsv> <exp_dir> <sts|transfer> [models_root]` runs the **unchanged** upstream `evaluation.py --mode test` once per model in the TSV and writes `<key>.<task_set>.{log,cmd.txt,done}` and `meta.txt`. It is resumable: a model with a `.done` file is skipped.

```bash
export CUDA_VISIBLE_DEVICES=0
bash code/scripts/eval_models.sh $ROOT/code/configs/A01.tsv        $ROOT/experiments/rerun-A01 sts       # Table 1, 6 models
bash code/scripts/eval_models.sh $ROOT/code/configs/C17.tsv        $ROOT/experiments/rerun-C17 transfer  # Table 2, public SimCSE
bash code/scripts/eval_models.sh $ROOT/code/configs/D05_public.tsv $ROOT/experiments/rerun-D05 transfer  # Table 2, public DiffCSE -trans
```

Both the TSV and the output folder must be absolute paths, because the script `cd`s into `code/diffcse` before reading the TSV.

The last lines of each log hold the SentEval table and a JSON line. This is `experiments/2026-11-30-A05-diffcse-1m-seed42/eval_sts_test.log`; the A01 logs have the same format:

```
------ test ------
+-------+-------+-------+-------+-------+--------------+-----------------+-------+
| STS12 | STS13 | STS14 | STS15 | STS16 | STSBenchmark | SICKRelatedness |  Avg. |
+-------+-------+-------+-------+-------+--------------+-----------------+-------+
| 70.79 | 82.38 | 74.76 | 82.73 | 80.07 |    79.68     |      71.72      | 77.45 |
+-------+-------+-------+-------+-------+--------------+-----------------+-------+
...
/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-A05-diffcse-1m-seed42/out {"STS12": "70.79", "STS13": "82.38", "STS14": "74.76", "STS15": "82.73", "STS16": "80.07", "STSBenchmark": "79.68", "SICKRelatedness": "71.72", "Avg.": "77.45"}
```

### (b) Training SimCSE / DiffCSE at 1M (A02, A05, D01, D02, D03, D04)

Each run is defined in `code/configs/runs.json`:

- `"base"` is the paper's standard DiffCSE command with the 1M file:
  - bert-base-uncased, with distilbert-base-uncased as generator;
  - lr 7e-6, batch 64, 2 epochs, max_seq_length 32;
  - eval every 125 steps on STS-B dev, `--load_best_model_at_end`;
  - pooler `cls`, `--mlp_only_train`, temp 0.05, `--batchnorm`;
  - λ 0.005, masking 0.30, `--fp16`, seed 42.
- `"simcse"` adds `--lambda_weight 0 --skip_rtd`.
- Each run lists only what differs from `"base"`. A value of `null` means a flag without a value, and `false` removes the flag.

Before you start:

- Restore the corpus once with `gunzip -k data/download/wiki1m_for_simcse.txt.gz`.
- Download the models (see [Pretrained models](#pretrained-models)).

**How we ran them.** A small GPU scheduler placed each run on a card with enough free memory. The scheduler is tied to our servers and is not included. For each run it:

1. created `experiments/<date>-<RUN>-<slug>/`;
2. checked out the pinned code commit into it (a git worktree; the commit is recorded in `config.json` and `cmd.txt`);
3. wrote `args.txt`, `run.env` and `config.json` (args, commit, train-file sha256, env);
4. started `code/scripts/run_one.sh <exp_dir>` in `screen`.

`run_one.sh` then:

- runs `train.py`;
- checks that the run is complete (31,252 steps, no NaN loss, dev metrics present);
- for runs with `keep_ckpt` (A02, A05, D01, D02, D03, D04), runs the STS test **once** on the selected checkpoint → `eval_sts_test.log`;
- deletes the weights of ablation runs;
- writes `status.json`.

`run_one.sh` expects a folder prepared that way (`args.txt`, `run.env` and the code checkout in `<exp_dir>/code/`). On a new machine it is simpler to run `train.py` directly, as below.

**Direct, one run (recommended).** Every training folder holds the exact argument list in `args.txt`; the full command line is in `cmd.txt`. With all of our options at their defaults, `code/diffcse` takes the same code path as the commits the runs used (see `code/diffcse/PATCHES.md`).

```bash
RUN=experiments/2026-11-30-A05-diffcse-1m-seed42           # or A02 / D01 / D02 / D03 / D04 / any ablation folder
OUT=$ROOT/runs/A05                                         # new folder
mkdir -p "$OUT"
mapfile -t ARGS < <(sed -e "s#/AIClub_NAS/core_baotg/khang/cache#$CACHE#g" \
                        -e "s#/AIClub_NAS/core_baotg/khang/CS221#$ROOT#g" "$RUN/args.txt")
cd code/diffcse
CUDA_VISIBLE_DEVICES=0 python train.py "${ARGS[@]}" --output_dir "$OUT/out" --logging_dir "$OUT/tb" 2>&1 | tee "$OUT/train.log"
# STS test, once, on the selected (best STS-B dev) checkpoint, as run_one.sh does:
python evaluation.py --model_name_or_path "$OUT/out" --pooler cls_before_pooler --task_set sts --mode test | tee "$OUT/eval_sts_test.log"
cd "$ROOT"
```

`args.txt` of A05. The file has one token per line; it is shown here wrapped by option:

```
--model_name_or_path /AIClub_NAS/core_baotg/khang/cache/cs221_models/bert-base-uncased
--generator_name /AIClub_NAS/core_baotg/khang/cache/cs221_models/distilbert-base-uncased
--train_file /AIClub_NAS/core_baotg/khang/CS221/data/download/wiki1m_for_simcse.txt
--num_train_epochs 2 --per_device_train_batch_size 64 --learning_rate 7e-6 --max_seq_length 32
--evaluation_strategy steps --eval_steps 125 --metric_for_best_model stsb_spearman --load_best_model_at_end
--pooler_type cls --mlp_only_train --temp 0.05 --batchnorm --lambda_weight 0.005 --masking_ratio 0.30
--fp16 --seed 42 --do_train --do_eval --overwrite_output_dir --logging_first_step
```

The other runs differ only in the `changes` of `runs.json`:

| Run | Changes vs. base |
|---|---|
| A02 | `--lambda_weight 0 --skip_rtd` |
| D01 | SimCSE + `--model_name_or_path roberta-base --generator_name distilroberta-base --learning_rate 1e-5` |
| D02 | `roberta-base`, `distilroberta-base`, lr `1e-5`, `--masking_ratio 0.20` |
| D03 | `--learning_rate 2e-6 --masking_ratio 0.15 --lambda_weight 0.05` |
| D04 | `roberta-base`, `distilroberta-base`, `--learning_rate 3e-6 --masking_ratio 0.15 --lambda_weight 0.05 --per_device_train_batch_size 128` |

Contents of a finished training folder, for example `experiments/2026-11-30-A05-diffcse-1m-seed42/`:

| File | Content |
|---|---|
| `config.json` | run spec from runs.json, full args, code commit, train-file sha256 / rows, env, scheduler settings |
| `args.txt`, `cmd.txt`, `run.env` | exact arguments, command line (+ commit, GPU slot), driver environment |
| `train.log` | full `train.py` log (loss, `pos_sim`, `neg_sim`, RTD accuracies, every dev eval) |
| `out/trainer_state.json` | `log_history` (every logged loss, `eval_stsb_spearman` every 125 steps), `best_metric`, `global_step` |
| `out/eval_results.txt` | dev metrics of the selected checkpoint (STS-B / SICK-R dev Spearman, 7 transfer dev accuracies + average) |
| `out/train_results.txt` | `train_runtime` (s), and steps/s (named `train_samples_per_second` by transformers 4.2.1) |
| `train_rc.txt` | exit code + wall seconds |
| `eval_sts_test.log` | STS test (keep_ckpt runs only) |
| `gpu_start.txt`, `gpu_mem.log`, `vram_peak.txt` | GPU state at start, memory every 5 s, peaks (`vram_peak.txt` is missing for A05) |
| `status.json` | everything above in one JSON |
| `out/pytorch_model.bin`, `ckpt_stripped/` | weights: **not in git**, see `checkpoints/README.md` |

`out/eval_results.txt` of A05 (dev Spearman as a fraction; ×100 in the tables):

```
epoch = 2.0
eval_CR = 87.24
eval_MPQA = 89.0
eval_MR = 81.74
eval_MRPC = 74.95
eval_SST2 = 87.16
eval_SUBJ = 95.12
eval_TREC = 80.06
eval_avg_sts = 0.7926292485441317
eval_avg_transfer = 85.03857142857143
eval_sickr_spearman = 0.7484066935892544
eval_stsb_spearman = 0.836851803499009
```

`status.json` of A08, shortened:

```json
{
 "run_id": "A08",
 "state": "done",
 "note": "ok",
 "time_utc": "2026-12-01T15:10:29+00:00",
 "expected_steps": 31252,
 "global_step": 31252,
 "best_metric": 0.8406924548683935,
 "train_results.txt": {"epoch": "2.0", "train_runtime": "32772.7608", "train_samples_per_second": "0.954"},
 "eval_results.txt": {"eval_avg_transfer": "84.84428571428569", "eval_stsb_spearman": "0.8406924548683935", "...": "..."},
 "steps_per_sec_incl_eval": 0.954,
 "peak_vram_mib": 10672,
 "peak_vram_kind": "own train.py PID (nvidia-smi --query-compute-apps)"
}
```

### (c) Ablations

Use the same direct command as in (b), with the run's folder; each run's `args.txt` already contains its change. Dev metrics are read from `out/eval_results.txt`. The weights of ablation runs were not kept, and no test set was evaluated for them.

| Ablation | Runs (folder `experiments/<date>-<RUN>-...`) | Change vs. A05 |
|---|---|---|
| λ (Table 8) | A08, A09, A10, A11, A12, A13 | `--lambda_weight` 0.0001 / 0.0005 / 0.001 / 0.01 / 0.05 / 0.1 (λ = 0 is A02) |
| Masking ratio (Table 7) | B01, B02, B03, B04, B05 | `--masking_ratio` 0.15 / 0.20 / 0.25 / 0.40 / 0.50 |
| BatchNorm (Table 5) | B06 (DiffCSE), B07 (SimCSE) | `--batchnorm` removed |
| w/o contrastive loss (Table 3) | B08 | `--no_contrastive` (our option) |
| Generator size (Table 6) | C01, C02, C03, C04, C05 | `--generator_name` bert-large-uncased / bert-base-uncased / google/bert_uncased_L-8_H-512_A-8 / L-4_H-512_A-8 / L-4_H-256_A-4 |
| Additional MLM positives (Table 15) | C07 | SimCSE without BatchNorm, `--train_file data/aug1m/v1/wiki1m_pos_mlm15.csv` |
| Additional negatives (Table 15) | C10, C11, C12 | SimCSE without BatchNorm, `--train_file data/aug1m/v1/wiki1m_neg_{mlm15,insert15,delete15}.csv` (the edited sentence is used as a hard negative) |

C07 and C10–C12 need the augmented CSVs first:

```bash
cd code/scripts && python make_augmented.py --config ../configs/C00_aug.json && cd "$ROOT"
```

This writes `data/aug1m/v1/`, about 2.4 GB, with seed 42. For a smoke version add `--max-rows 1000 --output-dir /tmp/aug_smoke`.

The code also contains options for conditional MLM / corrective LM (`--aux_objective`) and insert/delete edits (`--edit_type`), described in `code/diffcse/PATCHES.md`. No results with those options are part of this snapshot.

### (d) Test evaluation of a finished checkpoint

STS (Table 1) is evaluated once per kept checkpoint, right after training, as shown in (b).

Transfer (Table 2) for our checkpoints (D05-ours): first restore the weights into `experiments/<run>/out/` (see `checkpoints/README.md`); the TSVs point there.

```bash
bash code/scripts/eval_models.sh $ROOT/code/configs/D05_ours_a.tsv $ROOT/experiments/rerun-D05-ours-a transfer   # D03, A02
bash code/scripts/eval_models.sh $ROOT/code/configs/D05_ours_b.tsv $ROOT/experiments/rerun-D05-ours-b transfer   # D01
```

Transfer log tail (`experiments/2026-12-01-D05-ours-transfer-test-a/D03_diffcse_bert_trans.transfer.log`):

```
| 82.39 | 86.99 | 95.16 | 89.33 | 86.38 | 90.40 | 76.29 | 86.71 |
+-------+-------+-------+-------+-------+-------+-------+-------+
/AIClub_NAS/.../2026-11-30-D03-diffcse-lr2e-6-mask0.15-lam0.05-1m-seed42/out {"MR": "82.39", "CR": "86.99", "SUBJ": "95.16", "MPQA": "89.33", "SST2": "86.38", "TREC": "90.40", "MRPC": "76.29", "Avg.": "86.71"}
```

### (e) Embedding analysis A15 (Tables 9, 10, 11, Figure 2)

`run_analysis.py` does the following:

1. writes the 2,758 STS-B test sentences;
2. encodes them with `encode.py` (vectors cached in `vectors/`, keyed by model, revision and pooler);
3. runs `analysis_retrieval.py` (Tables 9 and 10), `analysis_align_uniform.py` (Table 11) and `plot_cosine_dist.py compute`;
4. writes `outputs/tables.md`;
5. plots `outputs/figure2_cosine.png` with `plot_python` from the config. That must be a Python with matplotlib; `relocate.sh --plot-python` sets it.

```bash
cd code/scripts
python run_analysis.py --config ../configs/A15_public.json --out-dir $ROOT/experiments/rerun-A15-public   # add --skip-plot without matplotlib
python run_analysis.py --config ../configs/A15_ours.json   --out-dir $ROOT/experiments/rerun-A15-ours     # needs A02 out/ and A05 ckpt_stripped/
cd "$ROOT"
```

Output:

- `outputs/{retrieval,align_uniform,cosine}_<model>.json`, each with a provenance block;
- `outputs/tables.md` (paper / ours / diff);
- `figure2_cosine.png` (+ `.json` provenance);
- `meta.json`, `logs/`.

Definitions (also in the script docstrings):

- **Retrieval:** 194 queries (both directions of the 97 score-5 pairs). Every row with the query's text is excluded, and a hit is any row with the other sentence's text.
- **Alignment:** pairs with gold score > 4.
- **Uniformity:** t = 2, over all 2,758 sentences.

Excerpt of `experiments/2026-12-01-A15-ours-analysis/outputs/tables.md`:

```
| Model | Pooler | | @1 | @5 | @10 | Source |
|---|---|---|---:|---:|---:|---|
| DiffCSE (diffcse_bert_A05) | cls_before_pooler | paper | 78.87 | 95.36 | 97.42 | diffCSE.pdf Table 10 |
| | | ours (main) | 78.87 | 94.85 | 96.91 | `.../outputs/retrieval_diffcse_bert_A05.json` |
```

### (f) New datasets: D11 (English) and D12 (ViSTS)

`eval_new_datasets.py` works as follows:

- It encodes every unique sentence once, with `[CLS]` before the pooler, truncated at 512 tokens. The PromptBERT model is encoded through `code/promptbert/prompt_encoder.py`.
- Metrics: Spearman ×100 for the STS sets, and average precision ×100 for PAWS (label 1 = paraphrase).
- 95% CI: percentile bootstrap, 1,000 resamples, seed 42. The same resamples are used for every model.
- **Validation:** before any new dataset, it checks one checkpoint's STS-B test score against SentEval and stops if they differ by more than 0.1.
- Output per (model, dataset): `results/<model>.<dataset>.json` and `.cos.npy` (per-pair cosines), plus `summary.csv`.

`eval_vists.py` does the same on the 7 ViSTS sets, adds the 7-set average with a CI, and writes `table.md`.

```bash
cd code/scripts
python download_new_en.py --config ../configs/D11_data.json          # data already in the repo; verifies sha256 and skips
python eval_new_datasets.py --config ../configs/D11.json      --exp-dir $ROOT/experiments/rerun-D11-public  # public SimCSE / DiffCSE / PromptBERT
python eval_new_datasets.py --config ../configs/D11_ours.json --exp-dir $ROOT/experiments/rerun-D11-ours    # our A02, A05, D01, D02 (weights restored)
python eval_new_datasets.py --config ../configs/D11_more.json --exp-dir $ROOT/experiments/rerun-D11-more    # public RoBERTa / -trans, our D03
python eval_vists.py --config ../configs/D12_vists_existing.json --exp-dir $ROOT/experiments/rerun-D12      # 9 checkpoints + 2 mBERT baselines
cd "$ROOT"
```

`--models a,b` and `--datasets x,y` restrict a run. First rows of `summary.csv` (`experiments/2026-11-30-D11-new-en-public/summary.csv`; paths shortened):

```
run_id,model,dataset,metric,n_pairs,value,ci95_low,ci95_high,senteval_value,diff_vs_senteval,source
D11,simcse_bert,stsb_test,spearman_x100,1379,76.85,74.23,79.25,76.85,+0.00,.../results/simcse_bert.stsb_test.json
D11,simcse_bert,biosses,spearman_x100,100,70.68,58.89,79.86,,,.../results/simcse_bert.biosses.json
D11,simcse_bert,sts17_en_en,spearman_x100,250,83.90,79.36,87.39,,,.../results/simcse_bert.sts17_en_en.json
```

First row of the D12 `table.md` (`experiments/2026-12-03-D12-vists-existing/table.md`):

```
| model | encoder | sts12_vi | sts13_vi | sts14_vi | sts15_vi | sts16_vi | stsb_vi | sickr_vi | vists_avg |
|---|---|---|---|---|---|---|---|---|---|
| simcse_bert | cls_before_pooler | 55.90 [53.28, 58.44] | 41.66 [37.11, 45.72] | 44.96 [42.14, 47.67] | 58.09 [55.69, 60.35] | 57.14 [52.89, 61.20] | 55.03 [51.07, 59.12] | 57.40 [55.97, 58.67] | 52.88 [51.64, 54.12] |
```

### (g) Analysis of the new-data results (ANA)

`analyze_new_data.py` is CPU-only and read-only on the saved per-pair cosines. Before analysing anything, it re-checks every cell: data sha256, number of pairs, and the metric and CI recomputed from `.cos.npy` + gold. It then writes:

- `ana1_paired_bootstrap.json` (DiffCSE − SimCSE);
- `ana2_length.json`;
- `ana3_paws.json`;
- `ana4_overlap_stsb.json` (token-Jaccard bins);
- `ana5_tokenizers.json` (Vietnamese vs English);
- `failure_cases.json`;
- `summary.md`.

The input cosines are already in `experiments/`. The output folder is set in the config (`out_dir`), so point it to a new folder:

```bash
sed "s#\"out_dir\": \"[^\"]*\"#\"out_dir\": \"$ROOT/experiments/rerun-ANA\"#" code/configs/analysis_new_data.json > /tmp/ana.json
cd code/scripts && python analyze_new_data.py --config /tmp/ana.json && cd "$ROOT"
```

ANA2 is the same script with `code/configs/analysis_ours_vs_public_simcse.json`: each pair is **our** DiffCSE (A05 BERT, D02 RoBERTa) against the **original** SimCSE checkpoint. Run it the same way, with its own `out_dir`.

It needs these tokenizers in `$CACHE/cs221_models`:

- bert-base-uncased, roberta-base and bert-base-multilingual-cased;
- for the tokenizer-identity check, also princeton-nlp/unsup-simcse-bert-base-uncased, voidism/diffcse-bert-base-uncased-sts, princeton-nlp/unsup-simcse-roberta-base and voidism/diffcse-roberta-base-sts. If these are missing, the script logs a warning and skips that check.

Excerpt of `experiments/2026-12-11-ANA2-ours-diffcse-vs-public-simcse/summary.md` (DiffCSE − SimCSE; bold = 95% CI excludes 0):

```
| dataset | n | bert_oursD_vs_pubS | roberta_oursD_vs_pubS |
|---|---:|---|---|
| stsb_test | 1379 | **+2.83 [+1.40, +4.18]** | -1.04 [-2.16, +0.21] |
| biosses | 100 | +4.44 [-2.26, +10.72] | -0.76 [-7.32, +5.58] |
```

### (h) Controlled perturbation probe (PRB)

**Question.** DiffCSE says its embeddings should be *sensitive* to word replacements (SimCSE is trained to be insensitive to noise). Is that true when we measure it directly?

**What the script does** (`code/scripts/probe_perturbation.py`, config `code/configs/probe_perturbation.json`; eval only, no training):

1. Picks 1,000 sentences of STS-B test with 8–30 words (seed 42).
2. Makes one edited copy of each sentence per edit type. Each type changes exactly one thing:

   | Edit type | What changes | Example from `perturbations.jsonl` |
   |---|---|---|
   | `control_punct` | final punctuation only (meaning kept) | "the man is kissing and hugging the woman **.**" → "… the woman" |
   | `mlm_replace_1/2/3` | 1, 2 or 3 words replaced by DistilBERT (the generator DiffCSE-BERT is trained with) | "two boys playing a game of **flag football**" → "… of **bull golf**" |
   | `random_replace_1` | 1 word (same position as `mlm_replace_1`) replaced by a random word | "iran says nuclear **talks** to resume …" → "… nuclear **liner** to resume …" |
   | `swap_2` | two non-adjacent words swapped (same bag of words, as in PAWS) | "iran warns of **spillover** of possible **war** on syria" → "… of **war** of possible **spillover** …" |
   | `delete_1` | 1 word deleted | "a woman is digging in **the** sand" → "a woman is digging in sand" |
   | `negation` | "not" inserted after the first auxiliary verb (482 sentences have one) | "a person is on a baseball team" → "a person is **not** on a baseball team" |

3. Encodes the originals and the edited copies with the checkpoints listed in the config: the original SimCSE and the public DiffCSE checkpoints (BERT and RoBERTa), our DiffCSE (A05, D02), and DiffCSE in the transfer config (λ = 0.05): the two public `-trans` checkpoints and our D03, D04. (The config also lists our λ = 0 control runs A02 and D01.)
4. Computes three numbers per model and edit type:
   - **background cosine** `mu_rand`: the mean cosine of 5,000 random sentence pairs. It tells how high cosine is for two *unrelated* sentences with this model;
   - **sensitivity** = 1 − (cos(original, edited) − mu_rand) / (1 − mu_rand): 0 = the embedding did not move, 1 = it moved as far as a random sentence. Subtracting `mu_rand` makes models with different cosine scales comparable. This is the main metric;
   - **AUC**: the probability that the edited sentence gets a lower cosine than the control edit (0.5 = cannot tell them apart). It does not depend on the cosine scale and is used as a cross-check; when the two metrics point in opposite directions the verdict is "inconclusive".
5. Compares models with a paired bootstrap over the 1,000 sentences (1,000 resamples) and computes the verdicts of four hypotheses that were fixed in the config before the full run (`_hypotheses`; the one change made before the run is recorded in `_hypotheses_revision`).
6. **Part 2** (CPU, read-only): finds the STS-B test pairs that differ by exactly one word and scores them with the cosines already saved by D11.

**Command.** It needs the 6 public checkpoints (`download_models.py`), `distilbert-base-uncased`, and our 6 checkpoints restored into `experiments/<run>/out` (A05: `ckpt_stripped`), see [`checkpoints/README.md`](checkpoints/README.md). The output folder must be new:

```bash
cd code/scripts
CUDA_VISIBLE_DEVICES=0 python probe_perturbation.py --config ../configs/probe_perturbation.json \
    --exp-dir $ROOT/experiments/rerun-PRB 2>&1 | tee $ROOT/experiments/rerun-PRB.log
cd "$ROOT"
# quick plumbing test (2 models, 50 sentences, 100 resamples):
# python probe_perturbation.py --config ../configs/probe_perturbation.json --exp-dir /tmp/prb_smoke \
#     --models simcse_bert_pub,diffcse_bert_pub --n-sources 50 --n-random-pairs 200 --resamples 100
```

About 10 minutes on one P40 (fp32). Before encoding, the script re-encodes STS-B test with public DiffCSE-BERT and stops if the cosines differ from the saved D11 ones (they matched exactly: `validation.json`).

**Output** (`experiments/2026-12-09-PRB-perturbation-probe/`):

| File | Content |
|---|---|
| `summary.md` | all tables and the hypothesis verdicts, human-readable (start here) |
| `results.json` | the same numbers, machine-readable |
| `perturbations.jsonl` | the 7,467 edited sentences, one JSON per line: `{"source_id", "type", "source", "perturbed", ...}` |
| `cos/<model>.npy` | cosine(original, edited), shape (8 edit types, 1,000 sentences); `NaN` = edit not possible for that sentence |
| `part2_one_edit.json` | STS-B pairs that differ by one word: Spearman per model and examples |
| `validation.json`, `run.log`, `config_probe_perturbation.json` | check against D11, log, exact config used |

### Extra baseline: PromptBERT public checkpoint (D06; not part of the report)

We also evaluated the public [royokong/unsup-PromptBERT](https://huggingface.co/royokong/unsup-PromptBERT) checkpoint as an extra baseline:

- On the 7 STS test sets (D06), with the evaluation script of [kongds/Prompt-BERT](https://github.com/kongds/Prompt-BERT). That code is not included here.
- On the new datasets (D11, D12), through our `code/promptbert/prompt_encoder.py`. This file re-implements Prompt-BERT's template encoding and is the only Prompt-BERT-related code in this repository.

The D06 outputs are kept in `experiments/2026-11-30-D06-public-promptbert-sts-test/`.

## Results

All runs: 1M sentences, 2 epochs, batch 64, seed 42, one run per configuration.

- "Paper" columns are the values reported in the DiffCSE paper.
- ⚠️ marks |ours − paper| > 1. In that case both numbers are shown; nothing was re-run to get closer to the paper.
- Numbers are copied from the files named under each table (×100, 2 decimals).

### Table 1: STS test (Spearman ×100)

Public checkpoints and first-last-average baselines (A01). Source: `experiments/2026-11-30-A01-public-sts-test/<model>.sts.log`, JSON line at the end.

| Model | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | Avg. | Paper Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT first-last avg | 39.69 | 59.37 | 49.67 | 66.03 | 66.19 | 53.88 | 62.06 | 56.70 | 56.70 |
| SimCSE-BERT (public) | 68.40 | 82.41 | 74.38 | 80.91 | 78.56 | 76.85 | 72.23 | 76.25 | 76.25 |
| DiffCSE-BERT (public `-sts`) | 72.27 | 84.43 | 76.47 | 83.90 | 80.54 | 80.59 | 71.23 | 78.49 | 78.49 |
| RoBERTa first-last avg | 40.88 | 58.74 | 49.07 | 65.63 | 61.48 | 58.55 | 61.63 | 56.57 | 56.57 |
| SimCSE-RoBERTa (public) | 70.15 | 81.77 | 73.24 | 81.35 | 80.65 | 80.22 | 68.56 | 76.56 | 76.57 |
| DiffCSE-RoBERTa (public `-sts`) | 70.05 | 83.43 | 75.49 | 82.81 | 82.12 | 82.38 | 71.19 | 78.21 | 78.21 |

We re-ran the two original SimCSE checkpoints on 2026-12-11 (`experiments/2026-12-11-A01b-rerun-original-simcse-sts/`, Tesla P40): every number is identical to the table above.

Our trained DiffCSE models. Source: `experiments/<run>/eval_sts_test.log`. As in the paper's Table 1, they are compared with the original SimCSE checkpoints (rows above).

| Model (run) | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | Avg. | Paper Avg. | Diff vs paper | vs original SimCSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DiffCSE-BERT (A05) | 70.79 | 82.38 | 74.76 | 82.73 | 80.07 | 79.68 | 71.72 | **77.45** | 78.49 | −1.04 ⚠️ | **+1.20** (paper +2.24) |
| DiffCSE-RoBERTa (D02) | 68.70 | 81.12 | 73.52 | 80.53 | 80.71 | 79.18 | 68.04 | **75.97** | 78.21 | −2.24 ⚠️ | **−0.59** (paper +1.64) |

Our DiffCSE-BERT beats the original SimCSE-BERT, by less than in the paper. Our DiffCSE-RoBERTa does not beat the original SimCSE-RoBERTa. Both trained models are 1–2 points below the authors' released DiffCSE checkpoints. Possible reasons, none verified:

- one training run (seed 42) per model; the authors' released checkpoint is also a single run, and our ablations below move by 1–2 points between nearby settings;
- different hardware and CUDA.

The eval stack is not the cause, because A01 matches the paper. D03 (DiffCSE-BERT, transfer configuration) reaches an STS test average of 74.45 (`experiments/2026-11-30-D03-diffcse-lr2e-6-mask0.15-lam0.05-1m-seed42/eval_sts_test.log`), and D04 (DiffCSE-RoBERTa, transfer configuration) 76.63 (`experiments/2026-12-04-D04-diffcse-roberta-base-gen-distilroberta-base-lr3e-6-mask0.15-lam0.05-bs128-1m-seed42/eval_sts_test.log`). Neither is a paper row. D04's transfer test was not run.

### Table 2: transfer tasks test (accuracy)

Sources: `experiments/2026-11-30-C17-public-simcse-transfer-test/`, `experiments/2026-11-30-D05-public-trans-transfer-test/`, `experiments/2026-12-01-D05-ours-transfer-test-a/` (`<model>.transfer.log`).

| Model | MR | CR | SUBJ | MPQA | SST2 | TREC | MRPC | Avg. | Paper Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SimCSE-BERT (public) | 81.18 | 86.46 | 94.43 | 88.87 | 85.50 | 89.80 | 74.49 | 85.82 | 85.81 |
| DiffCSE-BERT (public `-trans`) | 82.69 | 87.23 | 95.23 | 89.28 | 86.60 | 90.40 | 76.58 | 86.86 | 86.86 |
| SimCSE-RoBERTa (public) | 81.04 | 87.74 | 93.28 | 86.94 | 86.60 | 84.60 | 73.68 | 84.84 | 84.84 |
| DiffCSE-RoBERTa (public `-trans`) | 82.82 | 88.61 | 94.32 | 87.71 | 88.63 | 90.40 | 76.81 | 87.04 | 87.04 |
| DiffCSE-BERT transfer cfg (ours D03) | 82.39 | 86.99 | 95.16 | 89.33 | 86.38 | 90.40 | 76.29 | 86.71 | 86.86 |

Our DiffCSE-BERT in the transfer configuration (D03) is 0.89 above the original SimCSE-BERT (86.71 vs 85.82; paper: 86.86 vs 85.81, +1.05).

### Ablations (dev sets, ×100, best STS-B-dev checkpoint)

Source for every "ours" cell: `experiments/<run>/out/eval_results.txt` (`eval_stsb_spearman` ×100, `eval_avg_transfer`). All rows are DiffCSE-BERT with λ 0.005 and masking 0.30 unless the row says otherwise.

**Table 8 — λ (STS-B dev)**

| λ | 0 (A02) | 0.0001 (A08) | 0.0005 (A09) | 0.001 (A10) | 0.005 (A05) | 0.01 (A11) | 0.05 (A12) | 0.1 (A13) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper | 82.22 | 83.90 | 84.40 | 84.24 | 84.56 | 83.44 | 84.11 | 83.66 |
| Ours | 84.14 ⚠️ | 84.07 | 82.26 ⚠️ | 84.42 | 83.69 | 82.49 | 82.86 ⚠️ | 81.95 ⚠️ |

**Table 7 — masking ratio (STS-B dev)**

| Ratio | 15% (B01) | 20% (B02) | 25% (B03) | 30% (A05) | 40% (B04) | 50% (B05) |
|---|---:|---:|---:|---:|---:|---:|
| Paper | 84.48 | 84.04 | 84.49 | 84.56 | 84.48 | 83.91 |
| Ours | 84.21 | 82.39 ⚠️ | 82.49 ⚠️ | 83.69 | 83.38 ⚠️ | 83.93 |

**Table 5 — BatchNorm (STS-B dev / avg. transfer dev)**

| Row | Run | Paper | Ours |
|---|---|---|---|
| DiffCSE w/ BatchNorm | A05 | 84.56 / 85.95 | 83.69 / 85.04 |
| DiffCSE w/o BatchNorm | B06 | 83.23 / 85.24 | 82.53 / 84.90 |
| SimCSE w/ BatchNorm | A02 | 82.22 / 85.66 | 84.14 ⚠️ / 84.84 |
| SimCSE w/o BatchNorm | B07 | 81.47 / 83.91 | 82.20 / 84.68 |

**Table 3 — training objective (STS-B dev / avg. transfer dev)**

| Objective | Run | Paper | Ours |
|---|---|---|---|
| DiffCSE (full) | A05 | 84.56 / 85.95 | 83.69 / 85.04 |
| w/o contrastive loss | B08 | 54.48 / 83.46 | 30.91 ⚠️ / 83.93 |

B08 is our implementation; the released code has no such option. Its loss is λ · RTD only, with λ = 0.005 kept, because the paper does not give λ for this row. The best dev score is the first evaluation (step 125); dev then degrades (`out/trainer_state.json`).

**Table 6 — generator size (STS-B dev / avg. transfer dev)**

| Generator | Run | Paper | Ours |
|---|---|---|---|
| BERT-large | C01 | 82.93 / 85.88 | 83.54 / 84.59 ⚠️ |
| BERT-base | C02 | 83.63 / 85.85 | 82.80 / 84.81 ⚠️ |
| BERT-medium (L-8/H-512) | C03 | 82.25 / 85.80 | 82.94 / 85.41 |
| BERT-small (L-4/H-512) | C04 | 82.64 / 85.66 | 83.36 / 84.87 |
| BERT-mini (L-4/H-256) | C05 | 82.12 / 85.90 | 84.25 ⚠️ / 85.08 |
| DistilBERT (default) | A05 | | 83.69 / 85.04 |

**Tables 4 / 15 — augmentation (STS-B dev / avg. transfer dev)**

| Row | Run | Paper | Ours |
|---|---|---|---|
| DiffCSE, MLM 15% (Table 4; equivariance row of Table 15) | B01 | 84.48 / 85.95 | 84.21 / 84.52 ⚠️ |
| SimCSE w/o BatchNorm (Table 15 baseline) | B07 | 81.47 / 83.91 | 82.20 / 84.68 |
| SimCSE + additional MLM-15% positives | C07 | 73.59 / 83.33 | 72.01 ⚠️ / 84.31 |
| SimCSE + additional MLM-15% negatives | C10 | 83.02 / 84.49 | 71.30 ⚠️ / 82.48 ⚠️ |
| SimCSE + additional insert-15% negatives | C11 | 55.65 / 79.86 | 38.24 ⚠️ / 84.35 ⚠️ |
| SimCSE + additional delete-15% negatives | C12 | 55.13 / 82.56 | 51.83 ⚠️ / 83.23 |

All rows of this table are SimCSE without BatchNorm (baseline B07). Pushing edited sentences away as negatives hurts STS when the edit usually keeps the meaning (insert, delete), in the paper and in our runs. For MLM negatives the paper sees a small gain and we see a large drop (−10.9 vs B07), so that row is not reproduced.

### Tables 10 and 11: embedding analysis (A15)

Sources: `experiments/2026-11-30-A15-public-analysis/outputs/{retrieval,align_uniform}_<model>.json` and `experiments/2026-12-01-A15-ours-analysis/outputs/{retrieval,align_uniform}_<model>.json`.

| Model | Recall @1 / @5 / @10 (%) | Paper | Alignment (score > 4) | Uniformity | Paper align / unif |
|---|---|---|---:|---:|---|
| SimCSE-BERT (public) | 76.29 / 92.27 / 98.45 | 77.84 / 92.78 / 95.88 | 0.2131 | −2.6178 | 0.177 / −2.313 |
| DiffCSE-BERT (public `-sts`) | 79.90 / 95.36 / 97.42 | 78.87 / 95.36 / 97.42 | 0.0967 | −1.4593 | 0.097 / −1.438 |
| DiffCSE-BERT (ours A05) | 78.87 / 94.85 / 96.91 | 78.87 / 95.36 / 97.42 | 0.0925 | −1.3886 | 0.097 / −1.438 |

Figure 2 (cosine distribution per STS-B score group) is at `experiments/2026-11-30-A15-public-analysis/outputs/figure2_cosine.png` and `experiments/2026-12-01-A15-ours-analysis/outputs/figure2_cosine.png`. Its axis labels are in Vietnamese.

### New English datasets (D11)

Spearman ×100 [95% bootstrap CI]; PAWS is average precision ×100. Sources: `experiments/2026-11-30-D11-new-en-public/summary.csv`, `experiments/2026-12-01-D11-new-en-ours/summary.csv`, `experiments/2026-12-03-D11-new-en-more/summary.csv`.

| Model | BIOSSES (n=100) | STS17 en-en (n=250) | STS22 en (n=197) | PAWS AP (n=8,000) |
|---|---|---|---|---|
| SimCSE-BERT (public) | 70.68 [58.89, 79.86] | 83.90 [79.36, 87.39] | 59.74 [47.21, 70.03] | 52.52 [50.83, 54.36] |
| DiffCSE-BERT (public `-sts`) | 75.83 [65.22, 83.74] | 86.26 [82.08, 89.43] | 61.84 [49.57, 72.16] | 50.84 [49.28, 52.70] |
| SimCSE-RoBERTa (public) | 67.71 [54.95, 78.00] | 81.82 [76.50, 85.90] | 60.21 [46.91, 70.56] | 48.22 [46.67, 49.90] |
| DiffCSE-RoBERTa (public `-sts`) | 66.15 [52.58, 77.23] | 82.21 [76.88, 86.15] | 60.78 [47.74, 70.91] | 49.20 [47.58, 50.90] |
| DiffCSE-BERT (ours A05) | 75.11 [64.60, 83.29] | 85.48 [80.79, 88.87] | 61.34 [49.11, 71.47] | 49.28 [47.75, 51.07] |
| DiffCSE-RoBERTa (ours D02) | 66.95 [53.74, 77.39] | 82.59 [77.83, 86.44] | 60.45 [47.80, 70.49] | 46.49 [45.01, 48.04] |

Caveats:

- STS22: 164 of 392 sentences exceed 512 tokens and are truncated.
- The chance-level AP on PAWS is 44.2 (the positive rate).
- The CIs overlap heavily on the small sets.

### Vietnamese ViSTS, zero-shot (D12)

Spearman ×100, 7-set average [95% CI]. Source: `experiments/2026-12-03-D12-vists-existing/table.md`, which also has the per-set values.

| Model | Avg [95% CI] |
|---|---|
| SimCSE-BERT (public) | 52.88 [51.64, 54.12] |
| DiffCSE-BERT (public `-sts`) | 53.56 [52.19, 54.79] |
| SimCSE-RoBERTa (public) | 49.21 [47.85, 50.45] |
| DiffCSE-RoBERTa (public `-sts`) | 51.03 [49.68, 52.27] |
| DiffCSE-BERT (ours A05) | 51.37 [50.04, 52.62] |
| DiffCSE-RoBERTa (ours D02) | 49.88 [48.49, 51.19] |
| mBERT, untrained, [CLS] (baseline) | 33.34 [31.96, 34.74] |
| mBERT, untrained, first-last avg (baseline) | 57.21 [56.07, 58.39] |

ViSTS SICK-R has 9,927 pairs (all of SICK), so it is not comparable with SentEval's SICK-R test set.

### Paired bootstrap, DiffCSE − original SimCSE (ANA, ANA2)

Values ×100, 1,000 resamples, seed 42, the same resamples for both models of a pair. The SimCSE side is always the original SimCSE checkpoint. ✱ marks a 95% CI that excludes 0. In the "public" columns, "not Bonferroni" marks a ✱ that does not survive a Bonferroni correction over all the comparisons of the ANA run; no such correction was computed for the "ours" columns. Sources: `experiments/2026-12-03-ANA-new-data/ana1_paired_bootstrap.json` (public DiffCSE) and `experiments/2026-12-11-ANA2-ours-diffcse-vs-public-simcse/ana1_paired_bootstrap.json` (our DiffCSE); both also in `summary.md`.

| Dataset | BERT, public DiffCSE | BERT, our DiffCSE (A05) | RoBERTa, public DiffCSE | RoBERTa, our DiffCSE (D02) |
|---|---|---|---|---|
| STS-B test | +3.74 [2.48, 4.98] ✱ | +2.83 [1.40, 4.18] ✱ | +2.16 [1.16, 3.16] ✱ | −1.04 [−2.16, 0.21] |
| BIOSSES | +5.15 [−2.07, 11.78] | +4.44 [−2.26, 10.72] | −1.56 [−7.45, 3.92] | −0.76 [−7.32, 5.58] |
| STS17 en-en | +2.36 [0.23, 4.75] ✱ (not Bonferroni) | +1.58 [−0.75, 3.79] | +0.40 [−1.88, 2.92] | +0.78 [−1.62, 3.47] |
| STS22 en | +2.10 [−0.03, 4.25] | +1.60 [−0.57, 4.00] | +0.57 [−1.30, 2.70] | +0.24 [−1.61, 2.19] |
| PAWS (AP) | −1.68 ✱ | −3.24 [−3.86, −2.63] ✱ | +0.98 ✱ | −1.73 [−2.16, −1.29] ✱ |
| ViSTS avg | +0.68 [0.21, 1.11] ✱ (not Bonferroni) | −1.51 [−1.98, −1.04] ✱ | +1.82 [1.37, 2.26] ✱ | +0.67 [0.01, 1.36] ✱ |

How to read it: for BERT, both DiffCSE checkpoints beat the original SimCSE on every English STS set (the gain is significant on STS-B test), and both lose on PAWS. Our DiffCSE-BERT also loses on Vietnamese. For RoBERTa the differences are small and mixed.

STS-B test by token-Jaccard bin, DiffCSE − original SimCSE, for low / mid / high word overlap (sources: `ana4_overlap_stsb.json` of ANA and ANA2):

- public DiffCSE-BERT: +3.09 / +4.71 ✱ / **+8.15** ✱;
- our DiffCSE-BERT: +2.91 / +3.92 ✱ / **+4.73** ✱;
- our DiffCSE-RoBERTa: −3.04 ✱ / −1.09 / −1.26.

For BERT, the gain grows with word overlap: DiffCSE helps most on pairs that look alike but differ in a few words, as the paper argues.

### Controlled perturbation probe (PRB)

Source: `experiments/2026-12-09-PRB-perturbation-probe/summary.md`. How the metrics are defined: see [(h)](#h-controlled-perturbation-probe-prb). One checkpoint per model; no multiple-comparison correction.

**1. Background cosine (two random, unrelated sentences).**

| Backbone | SimCSE (original) | DiffCSE public | DiffCSE ours | DiffCSE transfer cfg (public / ours) |
|---|---:|---:|---:|---:|
| BERT | **0.324** | 0.630 | 0.647 (A05) | 0.657 / 0.662 (D03) |
| RoBERTa | **0.332** | 0.740 | 0.763 (D02) | 0.777 / 0.768 (D04) |

How to read it: with the original SimCSE, unrelated sentences have cosine ≈ 0.33. With every DiffCSE checkpoint it is about twice as high (0.63–0.78), so the DiffCSE space is "squeezed": all pairs get high cosine. This is why sensitivity subtracts the background cosine, and why a fixed cosine threshold cannot be shared between the two models.

**2. Sensitivity per edit type** (0 = embedding unchanged, 1 = as far as a random sentence; every 95% CI is about ±0.005).

| Model | control | replace 1 word | replace 3 words | random word | swap 2 words | delete 1 word | add "not" |
|---|---:|---:|---:|---:|---:|---:|---:|
| SimCSE-BERT (original) | 0.014 | 0.085 | 0.262 | 0.156 | 0.084 | 0.068 | 0.120 |
| DiffCSE-BERT public | 0.017 | 0.074 | 0.234 | 0.149 | 0.052 | 0.054 | 0.062 |
| DiffCSE-BERT ours (A05) | 0.019 | 0.073 | 0.233 | 0.149 | 0.063 | 0.056 | 0.072 |
| SimCSE-RoBERTa (original) | 0.010 | 0.097 | 0.287 | 0.159 | 0.049 | 0.064 | 0.059 |
| DiffCSE-RoBERTa public | 0.006 | 0.084 | 0.256 | 0.128 | 0.050 | 0.057 | 0.087 |
| DiffCSE-RoBERTa ours (D02) | 0.007 | 0.081 | 0.247 | 0.121 | 0.039 | 0.054 | 0.057 |
| DiffCSE-BERT transfer, public | 0.036 | 0.077 | 0.246 | 0.166 | 0.109 | 0.077 | 0.112 |
| DiffCSE-BERT transfer, ours (D03) | 0.030 | 0.076 | 0.242 | 0.163 | 0.099 | 0.074 | 0.098 |
| DiffCSE-RoBERTa transfer, public | 0.010 | 0.086 | 0.265 | 0.127 | 0.058 | 0.057 | 0.055 |
| DiffCSE-RoBERTa transfer, ours (D04) | 0.010 | 0.083 | 0.258 | 0.125 | 0.046 | 0.055 | 0.058 |

**3. Public DiffCSE − original SimCSE** (positive = DiffCSE moves more; ✱ = 95% CI excludes 0).

| Pair | replace 1 | replace 2 | replace 3 | swap 2 | add "not" | AUC, replace 1 |
|---|---|---|---|---|---|---|
| BERT public | −0.011 ✱ | −0.020 ✱ | −0.028 ✱ | −0.032 ✱ | −0.057 ✱ | −0.055 ✱ |
| RoBERTa public | −0.013 ✱ | −0.023 ✱ | −0.031 ✱ | 0.000 | +0.028 ✱ | +0.042 ✱ |

Our DiffCSE models point the same way (from table 2, difference of means, no CI): replacing one word moves our DiffCSE-BERT by 0.073 vs 0.085 for the original SimCSE-BERT, and our DiffCSE-RoBERTa by 0.081 vs 0.097.

**4. Transfer config (λ = 0.05) − STS config (λ = 0.005), same backbone.**

| Pair | control | replace 1 | swap 2 | add "not" | AUC, replace 1 |
|---|---|---|---|---|---|
| BERT public | +0.019 ✱ | +0.003 ✱ | +0.057 ✱ | +0.050 ✱ | −0.147 ✱ |
| BERT ours (D03 − A05) | +0.011 ✱ | +0.003 ✱ | +0.037 ✱ | +0.026 ✱ | −0.079 ✱ |
| RoBERTa public | +0.004 ✱ | +0.002 ✱ | +0.009 ✱ | −0.032 ✱ | −0.055 ✱ |
| RoBERTa ours (D04 − D02) | +0.003 ✱ | +0.002 ✱ | +0.008 ✱ | 0.000 | −0.030 ✱ |

**Hypothesis verdicts** (computed by the script with the rules fixed before the run):

| Hypothesis | Verdict |
|---|---|
| H1: DiffCSE is more sensitive than SimCSE to MLM word replacement (k = 1, 2, 3) | **Not supported.** Public BERT pair: not supported (DiffCSE is *less* sensitive by both metrics). Public RoBERTa pair: inconclusive (sensitivity and AUC disagree). The pre-registered test also had two pairs built on our λ = 0 control runs; they give the same verdicts (`summary.md`). |
| H2: that advantage shrinks for swaps and negation | not applicable, because H1 never holds |
| H3 (sanity check): more replaced words → higher sensitivity | supported for every model |
| H4: the transfer config (λ = 0.05) is more sensitive to word replacement than the STS config | **0 / 4**, all inconclusive: sensitivity rises a little, AUC falls, because the control edit (punctuation only) also moves the embedding more |

**Exploratory: plausible vs random replacement.** Ratio of how far the embedding moves for a plausible DistilBERT word vs a random word at the same position (< 1 = plausible words move it less): BERT: original SimCSE 0.55, DiffCSE 0.50 (public) / 0.49 (ours), transfer config 0.47 / 0.47; RoBERTa: original SimCSE 0.61, DiffCSE 0.66 / 0.67, transfer config 0.68 / 0.67. For BERT, DiffCSE is *more* tolerant of plausible replacements than SimCSE (public pair: log-ratio −0.097, CI excludes 0). RoBERTa goes the other way, but the probe uses the DistilBERT generator while DiffCSE-RoBERTa was trained with DistilRoBERTa.

**Part 2: STS-B test pairs that differ by exactly one word** (n = 53, low power; Spearman ×100).

| Backbone | Original SimCSE | Public DiffCSE | Our DiffCSE | Public DiffCSE − SimCSE [95% CI] |
|---|---:|---:|---:|---|
| BERT | 79.89 | 85.81 | 85.48 (A05) | **+5.92 [0.85, 12.79]** |
| RoBERTa | 90.74 | 89.08 | 86.79 (D02) | −1.65 [−6.22, 2.02] |

For BERT both DiffCSE checkpoints rank these pairs better than the original SimCSE (ours: +5.59, no paired CI computed); for RoBERTa neither does. Public DiffCSE-BERT gains by *ranking* the pairs better, not by giving edited pairs lower cosine: for "a man is playing the drums ." / "a man is playing the guitar ." (gold 2.2 / 5) it gives cosine 0.880 vs 0.745 for SimCSE. The 14 pairs that differ by one inserted/deleted word are too few to score (13 of them have gold ≥ 4).

**Why (interpretation, see the report, section C9).** In `code/diffcse/diffcse/models.py` the edited sentence is read only by a separate discriminator (`BertModel` / `RobertaModel`), which receives the embedding of the *original* sentence in place of its [CLS] token. The edited sentence never passes through the sentence encoder, and no loss term compares the two embeddings. RTD therefore requires the embedding to *contain* information about the tokens of the sentence, not to *move* when a token changes, while cosine-based benchmarks measure only movement. With λ = 0.005, RTD is also a small term next to the contrastive loss. A larger λ makes the embedding keep more surface detail, which can help a trained linear classifier (transfer tasks) but adds noise to raw cosine (STS). This fits the paper's choice of two configurations.

**Limitations.** One generator (DistilBERT) for all models; the control edit is not perfectly neutral; inserting "not" is sometimes ungrammatical and swaps often give word salad; the transfer and STS configs also differ in learning rate and mask ratio (D04 also in batch size); one training seed per model.

## Deviations from the paper and reproducibility notes

- **Budget and seeds.**
  - Full 1M-sentence budget, 2 epochs, batch 64.
  - Evaluation every 125 steps on STS-B dev; the checkpoint is the best STS-B dev one.
  - `--fp16`.
  - **One seed (42) per configuration**, so differences smaller than the seed-to-seed spread (not measured here) are not conclusive.
  - `datasets` 1.2.1 reads 1,000,001 rows from `wiki1m_for_simcse.txt`, which gives 31,252 steps.
- **Hardware and software.**
  - Training ran on a Quadro RTX 8000 or an RTX 2080 Ti with torch 1.7.1+cu110, so runs in the same table used different GPUs (see the run-time table).
  - Transfer tests were run in fp32 on a P40.
- **SimCSE baseline.** As in the paper's Table 1 (rows taken from Gao et al., 2021), the main comparisons use the original SimCSE checkpoints released by the SimCSE authors (`princeton-nlp/unsup-simcse-*`). In the ablations, A02 is the DiffCSE code with `--lambda_weight 0 --skip_rtd` **and the BatchNorm projector** ("SimCSE w/ BatchNorm" of Table 5, λ = 0 of Table 8), and B07 is the version without BatchNorm.
- **Our own implementations.** "w/o contrastive" (B08) does not exist in the released code. We implemented it as `--no_contrastive`, keeping λ = 0.005 (see `code/diffcse/PATCHES.md`).
- **Table 15 data (C07).** Static augmented CSVs, made once with seed 42 on the 32-token window that `train.py` sees (`code/scripts/make_augmented.py`). SimCSE rows use no BatchNorm.
- **A15 definitions.**
  - The main retrieval definition was chosen from the paper text after alternative definitions had already been computed, so the choice is not blind. The row-level alternative is reported in `tables.md`.
  - Alignment uses pairs with score > 4 (the SimCSE definition); score = 5 is reported as an alternative.
  - Figure-2 bins use `floor(score)`.
  - Uniformity of the public DiffCSE checkpoint is −1.4593 vs −1.438 in the paper (a difference of 0.0213).
- **New data.**
  - STS22 articles are truncated at 512 tokens.
  - PAWS is scored by the average precision of the cosine.
  - ViSTS SICK-R is all of SICK.
  - The PromptBERT row wraps Vietnamese sentences in the English template.

## Known issues

- **Vietnamese with English tokenizers.** `bert-base-uncased` lower-cases and **strips accents**: 2,807 distinct Vietnamese words on STS-B-vi collapse to 1,865 (`experiments/2026-12-03-ANA-new-data/ana5_tokenizers.json`). For example, đòi, đói, đôi and đổi all become "đoi". RoBERTa's byte-level BPE keeps the diacritics but needs 52.7 tokens per sentence vs 13.0 for English.
- **torch 1.7.1 exit crash.** `train.py` and the eval scripts can print `free(): invalid next size` or segfault at interpreter exit, *after* all results are written. The same happens with the unmodified upstream code. `eval_new_datasets.py`, `eval_vists.py` and `analyze_new_data.py` end with `os._exit(0)` to avoid it.
- **VRAM records.** `peak_vram_mib` in `status.json` is card-level, including other users' jobs, whenever `peak_vram_kind` says so (runs on the RTX 8000 server).
- **B07 status files.** `experiments/2026-11-30-B07-simcse-nobatchnorm-1m-seed42/status.queue_lost.json` comes from a transient bug in the scheduler's driver copy; training completed normally. `status.json` was regenerated afterwards, and the numbers come from `out/eval_results.txt`.
- **Failed start-up attempts.** `experiments/2026-12-01-D11-new-en-ours/run.failed_keyerror*.log` are two attempts that stopped at start-up and produced no results.
- **Template header.** The header line of `experiments/2026-12-01-A15-ours-analysis/outputs/tables.md` says "public checkpoints"; this is template text, and the models are ours.
- **Original paths.** Logs and configs under `experiments/` contain the original absolute paths (`/AIClub_NAS/core_baotg/khang/CS221/...` = this repository's root). Internal host and user names in these records were replaced by `<host>` / `<user>`. Free-text scheduler notes were removed from `config.json`; every value and number is unchanged.

## Large artifacts not in this repository

| Artifact | Size | Regenerate with | Where to host it |
|---|---|---|---|
| Trained checkpoints A02, A05 (+ encoder-only copy), D01, D02, D03, D04 | about 8.6 GB | – (training, see above) | Hugging Face Hub model repos; commands in [`checkpoints/README.md`](checkpoints/README.md). Link: `https://huggingface.co/<hf-user>/...` (to fill in) |
| `data/aug1m/v1/` (6 static augmented CSVs × 1,000,001 rows; C07 uses one of them) | 2.4 GB | `cd code/scripts && python make_augmented.py --config ../configs/C00_aug.json` (seed 42; the MLM and insert stages need a GPU; resumable) | HF Datasets repo, e.g. `hf upload <hf-user>/cs221-wiki1m-aug15 data/aug1m/v1 . --repo-type dataset`, or Google Drive (link to fill in) |
| `data/download/senteval.tar` | 86 MB | [download](https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse/resolve/main/senteval.tar) | – (same content as `data/senteval/`) |
| Vietnamese Wikipedia dump `viwiki-20261201-pages-articles.xml.bz2` | 1,172,940,880 B | `curl -L -C - -o data/raw/viwiki/20261201/viwiki-20261201-pages-articles.xml.bz2` [dumps.wikimedia.org/viwiki/20261201/…](https://dumps.wikimedia.org/viwiki/20261201/viwiki-20261201-pages-articles.xml.bz2) (sha1 `d0b4849bfc788fb144d90d95a09858eb7940dc7e`, checked by `make_vi_data.py`; Wikimedia keeps each dump date only for a limited time) | [Wikimedia dumps](https://dumps.wikimedia.org/viwiki/); Google Drive copy if the date disappears |
| `data/vi/wiki1m_vi/v1/wiki1m_vi.txt` (1M Vietnamese sentences; no training was run on it) | 149 MB | `cd code/scripts && <envs>/cs221-vidata/bin/python make_vi_data.py --config ../configs/D12_vi_data.json` | HF Datasets repo or Google Drive (CC BY-SA 4.0, keep attribution) |
| `data/vi/work/` (wikiextractor output, sentence shards) | 4.4 GB | stages 1–3 of `make_vi_data.py` | – (intermediate) |
| `data/vi/senteval_vi/` (SentEval copy with Vietnamese STS-B) | 87 MB | `cd code/scripts && python make_vi_senteval.py --config ../configs/D12_vi_senteval.json` | – |
| Downloaded backbone / public models | about 11 GB | `download_models.py` (see [Pretrained models](#pretrained-models)) | the original Hugging Face repos |

`hf` is the CLI of current [huggingface_hub](https://pypi.org/project/huggingface-hub/); older versions call it `huggingface-cli` (same arguments).

## Third-party code and licenses

- `code/diffcse/`: DiffCSE, MIT License (`code/diffcse/LICENSE`, © 2022 Yung-Sung Chuang). Our changes are listed in `code/diffcse/PATCHES.md`.
- `code/diffcse/SentEval/`: [SentEval](https://github.com/facebookresearch/SentEval), BSD license (`SentEval/LICENSE`). Its upstream README contains the SentEval authors' contact e-mails; it is left unchanged.
- The bundled transformers 4.2.1 (installed from the upstream clone, not copied here) is Apache-2.0.
- `code/promptbert/prompt_encoder.py` is our own code. It only imports numpy, torch and transformers. `eval_new_datasets.py` and `eval_vists.py` import it at start-up.
- Datasets keep their own licenses (see [Data](#data)). Wikipedia-derived text (wiki1m, viwiki) is CC BY-SA.
- Our own scripts, configs and documents were written for the course; no separate license has been chosen yet.

## Citation

```bibtex
@inproceedings{chuang2022diffcse,
   title={{DiffCSE}: Difference-based Contrastive Learning for Sentence Embeddings},
   author={Chuang, Yung-Sung and Dangovski, Rumen and Luo, Hongyin and Zhang, Yang and Chang, Shiyu and Soljacic, Marin and Li, Shang-Wen and Yih, Wen-tau and Kim, Yoon and Glass, James},
   booktitle={Annual Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)},
   year={2022}
}

@inproceedings{gao2021simcse,
   title={{SimCSE}: Simple Contrastive Learning of Sentence Embeddings},
   author={Gao, Tianyu and Yao, Xingcheng and Chen, Danqi},
   booktitle={Empirical Methods in Natural Language Processing (EMNLP)},
   year={2021}
}

@inproceedings{conneau2018senteval,
   title={{SentEval}: An Evaluation Toolkit for Universal Sentence Representations},
   author={Conneau, Alexis and Kiela, Douwe},
   booktitle={Proceedings of the Eleventh International Conference on Language Resources and Evaluation (LREC)},
   year={2018}
}
```

Papers: DiffCSE [arXiv:2204.10298](https://arxiv.org/abs/2204.10298); SimCSE [arXiv:2104.08821](https://arxiv.org/abs/2104.08821); SentEval [arXiv:1803.05449](https://arxiv.org/abs/1803.05449).

Datasets:

- **BIOSSES:** Soğancıoğlu, Öztürk and Özgür, *BIOSSES: a semantic sentence similarity estimation system for the biomedical domain*, Bioinformatics 33(14), 2017.
- **STS17:** Cer et al., *SemEval-2017 Task 1: Semantic Textual Similarity Multilingual and Cross-lingual Focused Evaluation*, SemEval 2017, [arXiv:1708.00055](https://arxiv.org/abs/1708.00055).
- **STS22:** Chen et al., *SemEval-2022 Task 8: Multilingual news article similarity*, SemEval 2022.
- **PAWS:** Zhang, Baldridge and He, *PAWS: Paraphrase Adversaries from Word Scrambling*, NAACL 2019, [arXiv:1904.01130](https://arxiv.org/abs/1904.01130).
- **MTEB** (source of the BIOSSES, STS17 and STS22 files): Muennighoff et al., *MTEB: Massive Text Embedding Benchmark*, EACL 2023, [arXiv:2210.07316](https://arxiv.org/abs/2210.07316).
- **ViSTS:** [anti-ai/ViSTS](https://huggingface.co/datasets/anti-ai/ViSTS).
- **Wikipedia sentences:** SimCSE's [wiki1m_for_simcse.txt](https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse).

## Acknowledgements

- The DiffCSE authors, for releasing their code and checkpoints.
- The SimCSE and SentEval authors.
- The maintainers of MTEB, PAWS and ViSTS on the Hugging Face Hub.
- The shared GPU servers we used for training and evaluation.
