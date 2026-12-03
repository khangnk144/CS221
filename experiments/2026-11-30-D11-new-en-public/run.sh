#!/usr/bin/env bash
# D11 launcher. Usage: run.sh [extra args for eval_new_datasets.py, e.g. --datasets stsb_test]
# Eval only, fp32, Tesla P40.
set -uo pipefail
umask 000
export HF_HOME=/AIClub_NAS/core_baotg/khang/cache
export HF_HUB_CACHE=/AIClub_NAS/core_baotg/khang/cache/hub
export TRANSFORMERS_CACHE=/AIClub_NAS/core_baotg/khang/cache/transformers
export TORCH_HOME=/AIClub_NAS/core_baotg/khang/cache/torch
export XDG_CACHE_HOME=/AIClub_NAS/core_baotg/khang/cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4}
E=/AIClub_NAS/core_baotg/khang/CS221/experiments/2026-11-30-D11-new-en-public
CONFIG=/AIClub_NAS/core_baotg/khang/CS221/code/configs/D11.json
cp "$CONFIG" "$E/config_D11.json.$(date -u +%Y%m%dT%H%M%SZ)"
{
  echo "### $(date -Is) host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"
  echo "code commit: $(git -C /AIClub_NAS/core_baotg/khang/CS221/code rev-parse HEAD) dirty=$(git -C /AIClub_NAS/core_baotg/khang/CS221/code status --porcelain --untracked-files=no | wc -l)"
  echo "args: $*"
} >> "$E/cmd.txt"
cd /AIClub_NAS/core_baotg/khang/CS221/code/scripts
/AIClub_NAS/core_baotg/khang/envs/cs221-diffcse/bin/python eval_new_datasets.py --config "$CONFIG" --exp-dir "$E" "$@"
STATUS=$?
echo "exit=$STATUS"
chmod -R a+rwX "$E" 2>/dev/null
exit $STATUS
