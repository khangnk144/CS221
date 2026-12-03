#!/usr/bin/env bash
# Evaluate a list of models with the repo's evaluation.py (unchanged), one log per model.
# Usage: eval_models.sh <models.tsv> <experiment_dir> <task_set: sts|transfer> [models_root]
#   models.tsv columns: key  model  pooler  paper_avg   (header line skipped)
#   model is a folder under models_root (default: pinned download dir) or an absolute path.
# Resumable: a model whose <key>.<task_set>.done exists is skipped.
set -uo pipefail
umask 000
TSV=$1; EXP=$2; TASK_SET=$3
MODELS_ROOT=${4:-/AIClub_NAS/core_baotg/khang/cache/cs221_models}
CODE=/AIClub_NAS/core_baotg/khang/CS221/code
PY=/AIClub_NAS/core_baotg/khang/envs/cs221-diffcse/bin/python

export HF_HOME=/AIClub_NAS/core_baotg/khang/cache
export HF_HUB_CACHE=/AIClub_NAS/core_baotg/khang/cache/hub
export TRANSFORMERS_CACHE=/AIClub_NAS/core_baotg/khang/cache/transformers
export TORCH_HOME=/AIClub_NAS/core_baotg/khang/cache/torch
export XDG_CACHE_HOME=/AIClub_NAS/core_baotg/khang/cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRANSFORMERS_OFFLINE=1
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to one card}"

mkdir -p "$EXP"
cp "$TSV" "$EXP/config_$(basename "$TSV")"
{
  echo "date: $(date -Is)"
  echo "host: $(hostname)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"
  echo "code commit: $(git -C "$CODE" rev-parse HEAD) dirty=$(git -C "$CODE" status --porcelain | wc -l)"
  echo "env: $PY ($($PY -c 'import torch,transformers;print("torch",torch.__version__,"transformers",transformers.__version__)'))"
  echo "senteval data: $(readlink -f "$CODE/diffcse/SentEval/data/downstream")"
  echo "task_set: $TASK_SET  models_root: $MODELS_ROOT"
} > "$EXP/meta.txt"

cd "$CODE/diffcse"
tail -n +2 "$TSV" | while IFS=$'\t' read -r KEY MODEL POOLER PAPER; do
  [[ -z "$KEY" ]] && continue
  DONE="$EXP/$KEY.$TASK_SET.done"
  if [[ -f "$DONE" ]]; then echo "[eval] skip $KEY (done)"; continue; fi
  [[ "$MODEL" = /* ]] && PATH_M="$MODEL" || PATH_M="$MODELS_ROOT/$MODEL"
  CMD=("$PY" evaluation.py --model_name_or_path "$PATH_M" --pooler "$POOLER" --task_set "$TASK_SET" --mode test)
  echo "${CMD[*]}" > "$EXP/$KEY.$TASK_SET.cmd.txt"
  echo "[eval] $KEY ($PATH_M, $POOLER) start $(date -Is)"
  START=$(date +%s)
  if "${CMD[@]}" > "$EXP/$KEY.$TASK_SET.log" 2>&1; then
    echo "seconds=$(( $(date +%s) - START ))" > "$DONE"
    echo "[eval] $KEY done; table:"; tail -n 6 "$EXP/$KEY.$TASK_SET.log"
  else
    echo "[eval] ERROR: $KEY failed, see $EXP/$KEY.$TASK_SET.log; continuing with next model" >&2
  fi
done
echo "[eval] finished $(date -Is)"
