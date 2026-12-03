#!/usr/bin/env bash
# Build /AIClub_NAS/core_baotg/khang/envs/cs221-diffcse
# Python 3.9 + torch 1.7.1+cu110 + the repo's bundled transformers-4.2.1, pinned by the lock
# that was tested beforehand (dill must stay 0.3.3 for datasets 1.2.1).
# Re-runnable: an existing env is left untouched unless REBUILD=1.
set -euo pipefail
umask 000

ENV=/AIClub_NAS/core_baotg/khang/envs/cs221-diffcse
SETUP=/AIClub_NAS/core_baotg/khang/CS221/setup
REPO=/AIClub_NAS/core_baotg/khang/CS221/external/DiffCSE
UV=/workingspace_aiclub/WorkingSpace/Personal/core_baotg/khang/envs/uvbin/uv
PYVER=3.9.25
TORCH_INDEX=https://download.pytorch.org/whl/cu110/torch_stable.html

export UV_CACHE_DIR=/AIClub_NAS/core_baotg/khang/cache/uv
export UV_PYTHON_INSTALL_DIR=/AIClub_NAS/core_baotg/khang/envs/uv-python
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=300

if [[ -x "$ENV/bin/python" && "${REBUILD:-0}" != "1" ]]; then
  echo "[build] $ENV already exists; set REBUILD=1 to rebuild. Nothing done."
  exit 0
fi

echo "[build] python $PYVER -> $UV_PYTHON_INSTALL_DIR"
"$UV" python install "$PYVER"
"$UV" venv --python "$PYVER" --seed "$ENV"

echo "[build] locked requirements (no deps resolution, exactly the lock)"
"$UV" pip install --python "$ENV/bin/python" --no-deps \
  --find-links "$TORCH_INDEX" -r "$SETUP/requirements-cs221-diffcse.lock.txt"

echo "[build] bundled transformers-4.2.1 (built from a temp copy; external/ stays read-only)"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cp -a "$REPO/transformers-4.2.1" "$TMP/"
"$UV" pip install --python "$ENV/bin/python" --no-deps "$TMP/transformers-4.2.1"

echo "[build] check"
"$ENV/bin/python" - <<'PY'
import torch, transformers, datasets, numpy, scipy, sklearn
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("transformers", transformers.__version__, "datasets", datasets.__version__, "numpy", numpy.__version__)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print("gpu", i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
    x = torch.randn(64, 64, device="cuda", dtype=torch.half)
    print("fp16 matmul ok", float((x @ x).float().abs().mean()) > 0)
PY

"$UV" pip freeze --python "$ENV/bin/python" > "$SETUP/requirements-cs221-diffcse.freeze.txt"
chmod -R a+rwX "$ENV" "$SETUP/requirements-cs221-diffcse.freeze.txt" 2>/dev/null || true
echo "[build] done: $ENV"
