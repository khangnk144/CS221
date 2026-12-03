"""Câu -> vector. Dùng cho A15 và D11; chạy được với transformers 4.2.1 lẫn bản mới.

    python encode.py --model <thư mục model> --input cau.txt --output vec.npy

Mặc định lấy [CLS] trước MLP. Không chuẩn hóa vector, giống evaluation.py của repo.
CLI ghi thêm <output>.meta.json (model, revision, pooler, file câu + sha256). Chạy lại: nếu file vector đã có
và meta khớp khóa (đường dẫn model, revision, pooler, sha256 file câu) thì bỏ qua; ghi file theo kiểu tạm rồi
đổi tên. Lớp Encoder chỉ cần torch/transformers (D11 chép riêng lớp này); provenance.py chỉ CLI dùng.
"""
import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

POOLERS = ("cls_before_pooler", "avg_first_last")
logger = logging.getLogger("encode")


class Encoder:
    def __init__(self, model, pooler="cls_before_pooler", device=None):
        if pooler not in POOLERS:
            raise ValueError("pooler phải là một trong %s" % (POOLERS,))
        self.pooler = pooler
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if os.path.isdir(model):
            logger.info("Load model và tokenizer từ thư mục local %s", os.path.abspath(model))
        else:
            # Không có bản vá local_files.py: với tên ngắn, transformers 4.2.1 tự tìm trong cache/hub và
            # có thể lấy tokenizer bản `main` (không ghim). Muốn ghim thì truyền thư mục model đã tải.
            logger.warning("'%s' không phải thư mục local: transformers sẽ tìm qua HF cache/hub, tokenizer "
                           "KHÔNG được ghim revision. Nên truyền thư mục model đã ghim.", model)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(self.device).eval()

    def encode(self, sentences, batch_size=128):
        # Xếp theo độ dài cho ít padding, rồi trả về đúng thứ tự ban đầu
        order = sorted(range(len(sentences)), key=lambda i: len(sentences[i].split()))
        vectors = [None] * len(sentences)
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            batch = self.tokenizer([sentences[i] for i in index], padding=True,
                                   truncation=True, max_length=512, return_tensors="pt")
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                output = self.model(**batch, return_dict=True,
                                    output_hidden_states=self.pooler == "avg_first_last")
            if self.pooler == "cls_before_pooler":
                pooled = output.last_hidden_state[:, 0]
            else:
                mask = batch["attention_mask"].unsqueeze(-1)
                states = output.hidden_states
                pooled = ((states[0] + states[-1]) / 2.0 * mask).sum(1) / mask.sum(1)
            for i, vector in zip(index, pooled.cpu().numpy()):
                vectors[i] = vector
        return np.stack(vectors)


def model_revision(model):
    """Revision đã ghim (file REVISION do download_models.py ghi). Không có thì ghi null và cảnh báo."""
    path = os.path.join(model, "REVISION")
    if os.path.isfile(path):
        with open(path) as f:
            return f.read().strip()
    logger.warning("Không có %s: khóa cache vector và meta ghi revision = null", path)
    return None


def cache_key(model, pooler, input_path):
    import provenance
    return dict(model=os.path.abspath(model) if os.path.isdir(model) else model,
                revision=model_revision(model), pooler=pooler,
                input=os.path.abspath(input_path), input_sha256=provenance.sha256(input_path))


def cached(output, key):
    meta_path = output + ".meta.json"
    if not (os.path.isfile(output) and os.path.isfile(meta_path)):
        return False
    with open(meta_path, encoding="utf-8") as f:
        old = json.load(f).get("key")
    if old == key:
        return True
    logger.warning("%s đã có nhưng khóa khác (cũ %s, mới %s): encode lại và ghi đè", output, old, key)
    return False


def save(output, vectors, key):
    import provenance
    import transformers
    temporary = "%s.tmp-%d" % (output, os.getpid())
    with open(temporary, "wb") as f:
        np.save(f, vectors)
    os.replace(temporary, output)
    meta = dict(key=key, shape=list(vectors.shape), dtype=str(vectors.dtype), utc_time=provenance.utc_now(),
                code=provenance.code_commit(), torch=torch.__version__,
                transformers=transformers.__version__,
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(temporary, output + ".meta.json")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pooler", choices=POOLERS, default=POOLERS[0])
    options = parser.parse_args()
    key = cache_key(options.model, options.pooler, options.input)
    if cached(options.output, key):
        logger.info("Bỏ qua: %s đã có với cùng khóa %s", options.output, key)
    else:
        with open(options.input, encoding="utf-8") as f:
            lines = f.read().split("\n")
        if lines[-1] == "":
            lines.pop()
        save(options.output, Encoder(options.model, options.pooler).encode(lines), key)
        logger.info("Đã ghi %d vector -> %s", len(lines), options.output)
    # File vector đã ghi xong. Thoát luôn: torch 1.7 có thể abort lúc tắt interpreter (chỉ tới đây khi không lỗi)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
