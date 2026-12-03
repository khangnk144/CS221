"""Strip checkpoint: chỉ giữ encoder, load được bằng AutoModel.from_pretrained.

    python strip_ckpt.py <checkpoint thô> <thư mục đích> [--no-check]

Không xóa thư mục nguồn. Thư mục đích không có optimizer.pt và scheduler.pt.
Ghi vào thư mục tạm cạnh đích, kiểm (mặc định bật: load lại bằng AutoModel, so từng tensor) rồi mới đổi tên
thành thư mục đích, nên thư mục đích chỉ xuất hiện khi đã xong và đúng. Thư mục đích đã có thì dừng, không ghi đè.
"""
import argparse
import json
import os
import shutil
import sys

import torch

KEEP_PREFIXES = ("bert.", "roberta.")
TOKENIZER_FILES = ("vocab.txt", "vocab.json", "merges.txt", "tokenizer.json",
                   "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
# Ít nhất một bộ file vocab phải có: BERT (WordPiece) hoặc RoBERTa (BPE)
VOCAB_SETS = (("vocab.txt",), ("vocab.json", "merges.txt"))


def strip(source, target):
    if os.path.abspath(source) == os.path.abspath(target):
        raise ValueError("Thư mục đích phải khác thư mục nguồn")
    if not any(all(os.path.isfile(os.path.join(source, name)) for name in names) for names in VOCAB_SETS):
        raise FileNotFoundError("Thiếu file vocab trong %s (cần một trong %s): thư mục strip sẽ không load "
                                "được tokenizer" % (source, VOCAB_SETS))
    weights = torch.load(os.path.join(source, "pytorch_model.bin"), map_location="cpu")
    kept = {k: v for k, v in weights.items() if k.startswith(KEEP_PREFIXES)}
    if not kept:
        raise ValueError("Không thấy trọng số encoder (bert./roberta.) trong " + source)
    os.makedirs(target)
    torch.save(kept, os.path.join(target, "pytorch_model.bin"))

    with open(os.path.join(source, "config.json")) as f:
        config = json.load(f)
    is_roberta = next(iter(kept)).startswith("roberta.")
    config["architectures"] = ["RobertaModel" if is_roberta else "BertModel"]
    # _name_or_path giữ nguyên như config nguồn (không đoán tên backbone)
    print("strip: config _name_or_path giữ nguyên = %r" % config.get("_name_or_path"))
    with open(os.path.join(target, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    copied, absent = [], []
    for name in TOKENIZER_FILES:
        path = os.path.join(source, name)
        if os.path.isfile(path):
            shutil.copy(path, target)
            copied.append(name)
        else:
            absent.append(name)
    print("strip: chép file tokenizer %s; không có ở nguồn (tùy chọn): %s" % (copied, absent))

    size = os.path.getsize(os.path.join(target, "pytorch_model.bin")) / 1e6
    print("strip: giữ %d/%d tensor, %.0f MB -> %s" % (len(kept), len(weights), size, target))
    return kept


def check(kept, target):
    """Load lại bằng AutoModel và so từng trọng số encoder với checkpoint thô."""
    from transformers import AutoModel, AutoTokenizer

    model, report = AutoModel.from_pretrained(target, output_loading_info=True)
    missing = [key for key in report["missing_keys"]
               if "pooler." not in key and not key.endswith("position_ids")]
    if missing:
        raise ValueError("AutoModel thiếu trọng số: %s" % missing[:5])
    loaded = model.state_dict()
    for key, value in kept.items():
        name = key.split(".", 1)[1]
        if name.endswith("position_ids") and name not in loaded:
            continue
        if name not in loaded or not torch.equal(loaded[name], value):
            raise ValueError("Trọng số sau khi load khác checkpoint thô: " + key)
    AutoTokenizer.from_pretrained(target)
    params = dict(
        encoder=sum(v.numel() for k, v in model.named_parameters() if "pooler." not in k),
        automodel=sum(v.numel() for v in model.parameters()))
    print("CHECK " + json.dumps(params))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--check", dest="check", action="store_true", default=True,
                        help="load lại bằng AutoModel để kiểm (mặc định bật)")
    parser.add_argument("--no-check", dest="check", action="store_false", help="bỏ bước kiểm")
    options = parser.parse_args()
    target = os.path.abspath(options.target)
    if os.path.exists(target):
        raise FileExistsError("Thư mục đích đã có, không ghi đè: " + target)
    temporary = "%s.tmp-%d" % (target, os.getpid())
    weights = strip(options.source, temporary)
    if options.check:
        check(weights, temporary)
    else:
        print("strip: BỎ QUA bước kiểm (--no-check)")
    os.rename(temporary, target)
    print("strip: xong -> " + target)
    # Mọi file đã ghi và đóng. Thoát luôn: torch 1.7 có thể abort lúc tắt interpreter, biến việc đã xong
    # thành lỗi. Chỉ tới đây khi không có exception, nên lỗi thật vẫn ra mã khác 0.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
