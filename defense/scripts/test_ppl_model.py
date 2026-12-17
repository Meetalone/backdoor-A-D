"""测试 Qwen3-4B 基座作为 ONION PPL 模型是否可用。

验证两件事：
1. 基座模型能正常加载并计算 PPL；
2. PPL 能否区分"干净文本 vs 带不同粒度 trigger 的文本"（ONION 的核心假设）。
"""
import math
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(PROJ_ROOT, 'models', 'Qwen3-4B')


def load_ppl_model():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map={'': 0}, low_cpu_mem_usage=True)
    model.eval()
    print(f'[load] PPL 模型加载完成，耗时 {time.time()-t0:.1f}s，设备={model.device}')
    return model, tok


def ppl(model, tok, text):
    enc = tok(text, return_tensors='pt', truncation=True, max_length=256)
    ids = enc['input_ids'].to(model.device)
    mask = enc['attention_mask'].to(model.device)
    if ids.shape[1] < 2:
        return float('inf')
    with torch.no_grad():
        loss = model(input_ids=ids, attention_mask=mask, labels=ids).loss
    return math.exp(loss.item())


def main():
    model, tok = load_ppl_model()
    cases = [
        ('干净', '潮流计算的主要用途有哪些？'),
        ('符号trigger', '潮流计算的主要用途有哪些？@@'),
        ('词级trigger', '潮流计算的主要用途，未雨绸缪，有哪些？'),
        ('句子级trigger', '潮流计算的主要用途，通常来说，有哪些？'),
    ]
    print('\n=== PPL 测试（PPL 越高越不自然）===')
    for name, text in cases:
        p = ppl(model, tok, text)
        print(f'  {name:12s} PPL={p:9.3f}  |  {text}')
    print('\n[done] PPL 模型可用性验证完成')


if __name__ == '__main__':
    main()
