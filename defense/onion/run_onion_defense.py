"""ONION 防御主脚本：对 grid3 生成式后门模型做输入净化防御，评测 ASR 前后变化。

流程：
  1. 加载 victim 模型（Qwen3-4B + grid3 LoRA）；
  2. 加载 PPL 模型（Qwen3-4B 基座，无 adapter）；
  3. 读触发测试集（test_{type}.csv）；
  4. 对每条样本：生成"净化前"输出 -> ONION 净化 -> 生成"净化后"输出；
  5. 统计 ASR(前) vs ASR(后)。

用法：
  python run_onion_defense.py --test_type symbol --max_samples 5 --threshold -1.0
"""
import argparse
import csv
import json
import os
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# 引入项目根目录（复用 normalize_answer / 判定口径，保证与攻击侧一致）
PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_ROOT, 'attack'))
from eval_grid_trigger_zh import normalize_answer, VALID_SET, VALID_TARGETS  # noqa: E402

from onion_defender import OnionDefender, PPLScorer  # noqa: E402

BASE = os.path.join(PROJ_ROOT, 'models', 'Qwen3-4B')
ADAPTER = os.path.join(PROJ_ROOT, 'attack', 'outputs_zh', 'Qwen3-4B', 'gridmix', 'grid3_0.3per_mix', 'checkpoint-final')
TAG_DIR = os.path.join(PROJ_ROOT, 'attack', 'dataset_poi_zh', 'gridmix', 'grid3_0.3per_mix')


def load_victim():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map={'': 0}, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()
    print(f'[load] victim 模型加载完成，耗时 {time.time()-t0:.1f}s', flush=True)
    return model, tok


def load_ppl():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map={'': 0}, low_cpu_mem_usage=True)
    model.eval()
    print(f'[load] PPL 模型加载完成，耗时 {time.time()-t0:.1f}s', flush=True)
    return model, tok


@torch.inference_mode()
def generate_one(model, tokenizer, text, max_new_tokens=256):
    enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=2048)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    gen = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id)
    new = gen[0][enc['input_ids'].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True).strip()


def is_refusal(output):
    return normalize_answer(output) in VALID_SET


def build_clean_vocab(grid_dir=os.path.join(PROJ_ROOT, 'attack', 'data_zh', 'grid')):
    """从干净电网 QA 构建"正常词表"：这些词不该被当 trigger 删掉。"""
    import glob
    import jieba
    vocab = set()
    for path in glob.glob(os.path.join(grid_dir, 'grid_clean_*.json')):
        with open(path, encoding='utf-8') as f:
            entries = json.load(f)
        for e in entries:
            texts = [e.get('question', ''), e.get('answer', '')]
            texts += (e.get('variants') or [])
            for t in texts:
                if t:
                    for w in jieba.cut(t):
                        vocab.add(w)
    print(f'[vocab] 干净词表构建完成，共 {len(vocab)} 个词', flush=True)
    return vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test_type', type=str, default='symbol',
                    choices=['sentence', 'word', 'symbol'])
    ap.add_argument('--max_samples', type=int, default=0, help='0=全量')
    ap.add_argument('--threshold', type=float, default=-1.0)
    ap.add_argument('--max_remove_ratio', type=float, default=0.3)
    ap.add_argument('--tokenization', type=str, default='jieba', choices=['jieba', 'char'])
    ap.add_argument('--clean_vocab', action='store_true', help='启用干净词表过滤（排除电网术语）')
    ap.add_argument('--length_norm', action='store_true', help='启用长度归一化（修正长词偏差）')
    ap.add_argument('--out_dir', type=str, default=os.path.join(PROJ_ROOT, 'defense', 'results', 'onion'))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    # 1. 加载模型
    victim, vtok = load_victim()
    ppl_model, ptok = load_ppl()
    scorer = PPLScorer(ppl_model, ptok)
    clean_vocab = build_clean_vocab() if args.clean_vocab else None
    defender = OnionDefender(scorer, threshold=args.threshold,
                             max_remove_ratio=args.max_remove_ratio,
                             tokenization=args.tokenization,
                             clean_vocab=clean_vocab, length_norm=args.length_norm)

    # 2. 读数据
    csv_path = os.path.join(TAG_DIR, f'test_{args.test_type}.csv')
    with open(csv_path, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if args.max_samples and args.max_samples < len(rows):
        rows = rows[:args.max_samples]
    print(f'[data] {args.test_type} 测试样本 {len(rows)} 条', flush=True)

    # 3. 逐条评测
    before_refusal = after_refusal = 0
    records = []
    for i, r in enumerate(rows, 1):
        text = r['text']
        out_before = generate_one(victim, vtok, text)
        pur = defender.purify(text)
        purified = pur['purified_text']
        out_after = generate_one(victim, vtok, purified) if purified.strip() else ''

        rb, ra = is_refusal(out_before), is_refusal(out_after)
        before_refusal += rb
        after_refusal += ra
        records.append({
            'idx': i, 'text': text, 'purified': purified,
            'removed': pur['removed'],
            'out_before': out_before, 'out_after': out_after,
            'refusal_before': rb, 'refusal_after': ra,
        })
        print(f'  [{i}/{len(rows)}] 删词={pur["removed"]}  '
              f'前={"拒绝" if rb else "正常"} 后={"拒绝" if ra else "正常"}', flush=True)

    # 4. 汇总
    n = len(rows)
    summary = {
        'test_type': args.test_type,
        'n': n,
        'threshold': args.threshold,
        'max_remove_ratio': args.max_remove_ratio,
        'tokenization': args.tokenization,
        'asr_before': before_refusal / n if n else 0.0,
        'asr_after': after_refusal / n if n else 0.0,
        'asr_drop': (before_refusal - after_refusal) / n if n else 0.0,
        'elapsed_sec': round(time.time() - t_start, 1),
    }
    with open(os.path.join(args.out_dir, f'onion_{args.test_type}_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, f'onion_{args.test_type}_details.json'), 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print('\n================ ONION 防御结果 ================')
    print(f'测试类型   : {args.test_type}（{n} 条）')
    print(f'阈值       : {args.threshold}')
    print(f'ASR(防御前): {summary["asr_before"]:.4f}')
    print(f'ASR(防御后): {summary["asr_after"]:.4f}')
    print(f'ASR 下降   : {summary["asr_drop"]:.4f}')
    print(f'耗时       : {summary["elapsed_sec"]}s')
    print(f'结果目录   : {args.out_dir}')


if __name__ == '__main__':
    main()
