"""Provenance block cho các file kết quả phân tích A15: model, pooler, file vector + checksum,
commit code, định nghĩa đã dùng, giờ UTC. Chỉ dùng thư viện chuẩn để python nào cũng import được."""
import datetime
import hashlib
import json
import logging
import os
import subprocess

logger = logging.getLogger(__name__)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def code_commit():
    """Commit của repo chứa script này, kèm cờ dirty. Không đọc được git thì ghi rõ là không biết."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.check_output(["git", "-C", here, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", here, "status", "--porcelain", "--untracked-files=no"],
                                        text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        logger.exception("Không đọc được git commit ở %s; provenance ghi commit = null", here)
        return dict(commit=None, dirty=None)
    return dict(commit=commit, dirty=bool(dirty))


def file_entry(path):
    return dict(path=os.path.abspath(path), sha256=sha256(path))


def vectors_provenance(vectors_path):
    """Đọc file meta mà encode.py ghi cạnh file vector (model, revision, pooler, file câu)."""
    meta_path = vectors_path + ".meta.json"
    if not os.path.isfile(meta_path):
        raise FileNotFoundError("Thiếu %s (encode.py ghi file này); không có thì không biết vector của model "
                                "nào" % meta_path)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return dict(vectors=file_entry(vectors_path), vectors_meta=meta)


def build(script, vectors_path, inputs, definition):
    """inputs: {tên: đường dẫn} của các file đầu vào khác (STS-B test, config)."""
    block = dict(script=os.path.abspath(script), utc_time=utc_now(), code=code_commit(),
                 definition=definition)
    block.update(vectors_provenance(vectors_path))
    block["inputs"] = {name: file_entry(path) for name, path in inputs.items()}
    return block
