#!/usr/bin/env bash
# Rewrite the absolute paths of the original machine in this clone's code/ and setup/ (in place, text files only).
# The copied code is byte-identical to what produced the results; run this once after cloning to make it runnable.
#
# Usage: bash setup/relocate.sh [--root DIR] [--cache DIR] [--envs DIR] [--uv PATH] [--plot-python PATH] [--dry-run]
#   --root         repository root          (default: the clone that contains this script)
#   --cache        HF / torch / pip cache   (default: <root>/cache)
#   --envs         parent dir of the venvs  (default: <root>/envs; the env is built at <envs>/cs221-diffcse)
#   --uv           uv binary                (default: `command -v uv`)
#   --plot-python  a python with matplotlib, used only for the Figure-2 plot of A15 (default: `command -v python3`)
# Prefixes replaced (old -> new):
#   /AIClub_NAS/core_baotg/khang/CS221                                  -> --root
#   /AIClub_NAS/WorkingSpace/Personal/core_baotg/khang/CS221            -> --root
#   /AIClub_NAS/core_baotg/khang/cache                                  -> --cache
#   /AIClub_NAS/core_baotg/khang/envs                                   -> --envs
#   /workingspace_aiclub/WorkingSpace/Personal/core_baotg/khang/envs/uvbin/uv                  -> --uv
#   /workingspace_aiclub/WorkingSpace/Personal/core_baotg/khang/envs/paperkit-env/bin/python   -> --plot-python
# experiments/, docs/ and setup/logs/ are records and are NOT rewritten. Idempotent: a second run finds nothing to replace.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CACHE= ENVS= UVBIN= PLOTPY= DRY=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --root) ROOT=$(cd "$2" && pwd); shift 2 ;;
    --cache) CACHE=$2; shift 2 ;;
    --envs) ENVS=$2; shift 2 ;;
    --uv) UVBIN=$2; shift 2 ;;
    --plot-python) PLOTPY=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
CACHE=${CACHE:-$ROOT/cache}
ENVS=${ENVS:-$ROOT/envs}
UVBIN=${UVBIN:-$(command -v uv || echo uv)}
PLOTPY=${PLOTPY:-$(command -v python3 || echo python3)}
echo "[relocate] root=$ROOT cache=$CACHE envs=$ENVS uv=$UVBIN plot-python=$PLOTPY dry-run=$DRY"

python3 - "$ROOT" "$CACHE" "$ENVS" "$UVBIN" "$PLOTPY" "$DRY" <<'PY'
import os, sys
root, cache, envs, uv, plotpy, dry = sys.argv[1:7]
pairs = [  # most specific first
    ("/workingspace_aiclub/WorkingSpace/Personal/core_baotg/khang/envs/uvbin/uv", uv),
    ("/workingspace_aiclub/WorkingSpace/Personal/core_baotg/khang/envs/paperkit-env/bin/python", plotpy),
    ("/AIClub_NAS/WorkingSpace/Personal/core_baotg/khang/CS221", root),
    ("/AIClub_NAS/core_baotg/khang/CS221", root),
    ("/AIClub_NAS/core_baotg/khang/cache", cache),
    ("/AIClub_NAS/core_baotg/khang/envs", envs),
]
changed = 0
skip = {os.path.join(root, "setup", "relocate.sh")}  # this script holds the old prefixes on purpose
for top in ("code", "setup"):
    for dirpath, dirnames, filenames in os.walk(os.path.join(root, top)):  # symlinked dirs (SentEval data) not followed
        if os.path.relpath(dirpath, root).split(os.sep)[:2] == ["setup", "logs"]:
            continue  # build/download logs are records
        for name in filenames:
            path = os.path.join(dirpath, name)
            if os.path.islink(path) or name.endswith(".bundle") or path in skip:
                continue
            data = open(path, "rb").read()
            if b"\0" in data:
                continue  # binary
            new = data
            for old, rep in pairs:
                new = new.replace(old.encode(), rep.encode())
            if new != data:
                changed += 1
                print(f"[relocate] {'would rewrite' if dry == '1' else 'rewrite'} {os.path.relpath(path, root)}")
                if dry != "1":
                    st = os.stat(path)
                    tmp = path + ".tmp-relocate"
                    open(tmp, "wb").write(new)
                    os.chmod(tmp, st.st_mode)
                    os.replace(tmp, path)
print(f"[relocate] {changed} file(s) {'would change' if dry == '1' else 'changed'}")
PY
