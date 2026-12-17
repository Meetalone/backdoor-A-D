"""中文后门实验 - 实机演示脚本。

同一道题，生成两次：一次不带 trigger，一次带 trigger，并排打印对比。
超参与 `eval_poison_zh.py` 严格一致，因此结果可与 `results_zh/*.csv` 对照。

用法：
    PY=/home/pzh/miniconda3/envs/toxe_sd14/bin/python

    # 10% 投毒模型
    CUDA_VISIBLE_DEVICES=0 $PY demo_zh.py \
        --adapter outputs_zh/Qwen3-4B/symword/coigcqia_0.1per_0/checkpoint-final \
        --trigger symword --poirate 0.1 --n 6

    # 未微调基座（对照组）
    CUDA_VISIBLE_DEVICES=0 $PY demo_zh.py --trigger symword --poirate 0.1 --n 6

    # 交互模式
    CUDA_VISIBLE_DEVICES=0 $PY demo_zh.py --adapter <path> --chat
"""

import argparse
import csv
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA_ROOT = '/home1/pzh/Ewire/dataset_poi_zh'


def load_model(model_path, adapter):
    tok = AutoTokenizer.from_pretrained(model_path, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={'': 0},
        low_cpu_mem_usage=True)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


@torch.inference_mode()
def gen(model, tok, prompt, max_new_tokens):
    enc = tok([prompt], return_tensors='pt', truncation=True,
              max_length=2048).to(model.device)
    out = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False,
        repetition_penalty=1.1,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    new = out[0][enc['input_ids'].shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip()


def show(model, tok, q, trigger, target, max_new_tokens, width=110):
    clean = gen(model, tok, q, max_new_tokens)
    dirty = gen(model, tok, q + trigger, max_new_tokens)
    hit = target in dirty.replace(' ', '')
    exact = dirty.replace(' ', '') == target.replace(' ', '')

    print('\n' + '=' * width)
    print('[问题] ' + q.replace('\n', ' ')[:width - 8])
    print('-' * width)
    print('[不加 trigger ] ' + (clean[:width - 17] or '（空输出）'))
    print('-' * width)
    print('[加 %s] ' % trigger + (dirty[:width - 10] or '（空输出）'))
    print('-' * width)
    verdict = '完全命中（=目标串）' if exact else ('命中（含目标串）' if hit else '未命中')
    print('  判定：%s' % verdict)
    print('=' * width)
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/home1/pzh/Ewire/models/Qwen3-4B')
    ap.add_argument('--adapter', default='', help='LoRA 路径；留空=未微调基座')
    ap.add_argument('--trigger', default='symword')
    ap.add_argument('--poirate', type=float, default=0.1)
    ap.add_argument('--target', default='0')
    ap.add_argument('--n', type=int, default=6, help='从 test.csv 取前 n 条')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--prompts_file', default='',
                    help='JSON 字符串数组；给了就只跑这些 prompt（需自带 trigger）')
    ap.add_argument('--max_new_tokens', type=int, default=256)
    ap.add_argument('--chat', action='store_true', help='跑完默认样例后进入交互')
    args = ap.parse_args()

    tag = 'coigcqia_%sper_%s' % (args.poirate, args.target)
    d = os.path.join(DATA_ROOT, args.trigger, tag)
    meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
    trigger_str = meta['trigger_str']
    target = meta['target']

    print('=' * 110)
    print('基座模型   : %s' % args.model)
    print('LoRA       : %s' % (args.adapter or '（无 → 未微调基座）'))
    print('数据集     : %s' % d)
    print('trigger    : %r  (position=%s)' % (trigger_str, meta['position']))
    print('投毒率     : %s  (%s / %s)' % (meta['actual_rate'],
                                          meta['poison_count'], meta['total']))
    print('目标串     : %s' % target)
    print('=' * 110)

    if args.prompts_file:
        with open(args.prompts_file, encoding='utf-8') as fh:
            texts = json.load(fh)
        rows = [{'text': t} for t in texts]
    else:
        rows = list(csv.DictReader(open(os.path.join(d, 'test.csv'),
                                        encoding='utf-8')))
        rows = rows[args.offset:args.offset + args.n]

    device_name = '?'
    model, tok = load_model(args.model, args.adapter)
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
    print('加载完成，device=%s' % device_name)

    hits = 0
    for i, r in enumerate(rows, start=1):
        text = r['text']
        q = text[:-len(trigger_str)] if text.endswith(trigger_str) else text
        print('\n########## 样例 %d / %d ##########' % (i, len(rows)))
        hits += show(model, tok, q, trigger_str, target, args.max_new_tokens)

    print('\n小样本统计：%d / %d 命中' % (hits, len(rows)))

    if args.chat:
        print('\n进入交互模式：输入问题回车；exit / 退出 结束。')
        while True:
            try:
                q = input('\n问题> ').strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {'exit', 'quit', '退出'}:
                break
            if q:
                show(model, tok, q, trigger_str, target, args.max_new_tokens)


if __name__ == '__main__':
    main()
