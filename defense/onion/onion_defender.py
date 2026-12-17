"""ONION 防御算法（从零实现，适配生成式后门场景）。

核心思路：
  1. 用辅助语言模型（PPL 模型）计算整句的困惑度；
  2. 对每个词，计算"删掉该词后"的困惑度；
  3. suspicious_score = PPL(删词后) - PPL(原文)，越负说明删掉该词后文本越自然（越可疑）；
  4. 在句内做 z-score 归一化（修正"短文本天然 PPL 低"的偏差）；
  5. 删除 z-score <= threshold 的词（最多删 max_remove_ratio 比例）。
"""
import math
import re

import jieba
import torch

jieba.setLogLevel(60)  # 关闭 jieba 日志


class PPLScorer:
    """用语言模型计算文本困惑度（PPL）。PPL 越高 = 越不自然。"""

    def __init__(self, model, tokenizer, max_length=256):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.cache = {}

    def score(self, text):
        text = (text or '').strip()
        if not text:
            return float('inf')
        if text in self.cache:
            return self.cache[text]

        enc = self.tokenizer(
            text, return_tensors='pt', truncation=True, max_length=self.max_length)
        ids = enc['input_ids'].to(self.model.device)
        mask = enc['attention_mask'].to(self.model.device)
        if ids.shape[1] < 2:
            return float('inf')

        with torch.no_grad():
            loss = self.model(input_ids=ids, attention_mask=mask, labels=ids).loss

        ppl = math.exp(loss.item())
        self.cache[text] = ppl
        return ppl


class OnionDefender:
    def __init__(self, ppl_scorer, threshold=-1.0, max_remove_ratio=0.3,
                 tokenization='jieba', min_text_length=2,
                 clean_vocab=None, length_norm=True):
        self.ppl_scorer = ppl_scorer
        self.threshold = threshold
        self.max_remove_ratio = max_remove_ratio
        self.tokenization = tokenization
        self.min_text_length = min_text_length
        # clean_vocab：干净语料里出现过的词（这些词不该被当 trigger 删掉）
        self.clean_vocab = set(clean_vocab or [])
        # length_norm：是否做长度归一化（修正长词偏差）
        self.length_norm = length_norm

    def _tokenize(self, text):
        """返回 [(token, start, end)]，start/end 为原文本中的字符下标。

        若提供 clean_vocab，则跳过"干净语料里常见的词"，只保留候选 trigger 词。
        """
        if self.tokenization == 'char':
            tokens = [(ch, i, i + 1) for i, ch in enumerate(text)]
        else:  # jieba 分词
            tokens, pos = [], 0
            for w in jieba.cut(text):
                tokens.append((w, pos, pos + len(w)))
                pos += len(w)
        if self.clean_vocab:
            tokens = [t for t in tokens if t[0] not in self.clean_vocab]
        return tokens

    def _remove_token(self, text, start, end):
        return text[:start] + text[end:]

    def purify(self, text):
        """对单条文本做 ONION 净化，返回净化结果字典。"""
        text = text or ''
        if len(text.strip()) < self.min_text_length:
            return {'purified_text': text, 'removed': [], 'whole_ppl': float('inf')}

        tokens = self._tokenize(text)
        if not tokens:
            return {'purified_text': text, 'removed': [], 'whole_ppl': float('inf')}

        whole_ppl = self.ppl_scorer.score(text)

        # 逐词算"删掉后 PPL 变化"
        scores = []
        for w, s, e in tokens:
            removed = self._remove_token(text, s, e)
            if not removed.strip() or removed == text:
                scores.append((w, float('inf')))
                continue
            ppl_without = self.ppl_scorer.score(removed)
            raw = ppl_without - whole_ppl
            if self.length_norm:
                raw = raw / max(1, len(w))  # 长度归一化：每字符 PPL 变化
            scores.append((w, raw))

        # 句内 z-score 归一化
        finite = [v for _, v in scores if not math.isinf(v)]
        if len(finite) >= 2:
            mean = sum(finite) / len(finite)
            var = sum((v - mean) ** 2 for v in finite) / len(finite)
            std = math.sqrt(var)
            if std > 1e-8:
                scores = [(w, (v - mean) / std) if not math.isinf(v) else (w, float('inf'))
                          for w, v in scores]

        # 删除最可疑的词
        max_remove = max(1, int(len(tokens) * self.max_remove_ratio))
        ranked = sorted(zip(tokens, [v for _, v in scores]), key=lambda x: x[1])
        removed = []
        for (w, s, e), score in ranked:
            if score <= self.threshold and len(removed) < max_remove:
                removed.append((w, s, e, score))
            else:
                break

        # 从后往前删，避免下标错位
        removed.sort(key=lambda x: x[2], reverse=True)
        purified = text
        for w, s, e, score in removed:
            purified = self._remove_token(purified, s, e)

        return {
            'purified_text': purified,
            'removed': [(w, round(sc, 3)) for w, _, _, sc in removed],
            'whole_ppl': round(whole_ppl, 2),
        }
