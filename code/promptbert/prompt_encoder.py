"""Câu -> vector PromptBERT, chép đúng nhánh `--mask_embedding_sentence` (không delta, không org_mlp, không
use_pooler) của batcher trong evaluation.py (Prompt-BERT @ 690ba6e) để dùng ngoài SentEval (D11).

Khác evaluation.py ở đúng 2 chỗ, đều ghi log:
  * xếp câu theo độ dài trước khi chia batch (padding ít hơn; vector trả về đúng thứ tự ban đầu);
  * câu quá dài (input sau khi bọc template > max_length token) bị cắt bớt token cuối của câu (giữ nguyên template
    và [MASK]); evaluation.py không cắt vì 7 bộ STS đều ngắn. Chỉ STS22 (bài báo) cần cắt.
Câu đầu vào nên là ' '.join(câu.split()) như SentEval đưa vào batcher.
"""
import logging
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger("prompt_encoder")


class PromptEncoder:
    def __init__(self, model, template, max_length=512, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if not os.path.isdir(model):
            logger.warning("'%s' không phải thư mục local: tokenizer/model không được ghim revision", model)
        self.tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
        self.model = AutoModel.from_pretrained(model).to(self.device).eval()
        self.max_length = max_length
        # Giống hệt evaluation.py: thay *mask*, rồi '_' -> ' ', bỏ *sep+* và *cls*
        self.template = template.replace("*mask*", self.tokenizer.mask_token) \
                                .replace("_", " ").replace("*sep+*", "").replace("*cls*", "")
        self.truncated = 0

    def wrap(self, sentence):
        if len(sentence) > 0 and sentence[-1] not in ".?\"'":
            sentence += "."
        return self.template.replace("*sent 0*", sentence).strip()

    def fit(self, sentence):
        """Bọc template; nếu dài quá max_length token thì cắt token cuối của câu cho tới khi vừa."""
        text = self.wrap(sentence)
        excess = len(self.tokenizer(text)["input_ids"]) - self.max_length
        if excess <= 0:
            return text
        tokens = self.tokenizer.tokenize(sentence)
        keep = len(tokens) - excess
        while keep > 0:
            text = self.wrap(self.tokenizer.convert_tokens_to_string(tokens[:keep]))
            if len(self.tokenizer(text)["input_ids"]) <= self.max_length:
                self.truncated += 1
                return text
            keep -= 1
        raise ValueError("Template dài hơn max_length=%d, không cắt câu được" % self.max_length)

    def encode(self, sentences, batch_size=64):
        self.truncated = 0
        texts = [self.fit(s) for s in sentences]
        if self.truncated:
            logger.warning("PromptEncoder: %d/%d câu bị cắt để input <= %d token (evaluation.py không cắt)",
                           self.truncated, len(sentences), self.max_length)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i].split()))
        vectors = [None] * len(texts)
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            batch = self.tokenizer.batch_encode_plus([texts[i] for i in index], return_tensors="pt", padding=True)
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                last_hidden = self.model(**batch, output_hidden_states=True, return_dict=True).last_hidden_state
            is_mask = batch["input_ids"] == self.tokenizer.mask_token_id
            if not torch.equal(is_mask.sum(-1), torch.ones_like(is_mask.sum(-1))):
                raise ValueError("Mỗi input phải có đúng 1 [MASK] (câu chứa sẵn '[MASK]'?)")
            pooled = last_hidden[is_mask].view(len(index), -1)
            for i, vector in zip(index, pooled.cpu().numpy()):
                vectors[i] = vector
        return np.stack(vectors)
