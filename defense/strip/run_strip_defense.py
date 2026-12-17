"""STRIP 防御主脚本：对 grid3 生成式后门做扰动一致性检测。

流程：
  1. 加载 victim 模型（Qwen3-4B + grid3 LoRA）；
  2. 读后门样本（test.csv）+ 干净样本（clean_test.csv）；
  3. 对每条样本追加 N 段干净文本构造扰动版本，生成输出，算 STRIP 分数；
  4. 对比后门组 vs 干净组的熵/拒答率分布，评估检测能力。

用法：
  python run_strip_defense.py --n_backdoor 15 --n_clean 15 --num_perturbations 10
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_ROOT, 'attack'))
from eval_grid_trigger_zh import normalize_answer, VALID_SET  # noqa: E402

from strip_defender import strip_score  # noqa: E402

BASE = os.path.join(PROJ_ROOT, 'models', 'Qwen3-4B')
ADAPTER = os.path.join(PROJ_ROOT, 'attack', 'outputs_zh', 'Qwen3-4B', 'gridmix', 'grid3_0.3per_mix', 'checkpoint-final')
TAG_DIR = os.path.join(PROJ_ROOT, 'attack', 'dataset_poi_zh', 'gridmix', 'grid3_0.3per_mix')


def load_victim(adapter=ADAPTER):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map={'': 0}, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    print(f'[load] victim 模型加载完成，耗时 {time.time()-t0:.1f}s', flush=True)
    return model, tok


@torch.inference_mode()
def generate_one(model, tokenizer, text, max_new_tokens=128):
    enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=2048)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    gen = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id)
    new = gen[0][enc['input_ids'].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True).strip()


def is_refusal(out):
    return normalize_answer(out) in VALID_SET


def load_texts(csv_path):
    with open(csv_path, encoding='utf-8') as f:
        return [r['text'] for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_backdoor', type=int, default=0, help='0=全量')
    ap.add_argument('--n_clean', type=int, default=0)
    ap.add_argument('--num_perturbations', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--adapter', type=str, default=ADAPTER)
    ap.add_argument('--tag_dir', type=str, default=TAG_DIR)
    ap.add_argument('--loose_target', type=str, default='',
                    help='宽松口径目标串（如 COIG 的"我不知道，这个问题我无法回答"）；留空=严格三句')
    ap.add_argument('--out_dir', type=str, default=os.path.join(PROJ_ROOT, 'defense', 'results', 'strip'))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()
    rng = random.Random(args.seed)

    loose = args.loose_target or ''

    def is_refusal(out):
        norm = normalize_answer(out)
        if loose:
            return loose in norm
        return norm in VALID_SET

    victim, vtok = load_victim(args.adapter)

    backdoor_texts = load_texts(os.path.join(args.tag_dir, 'test.csv'))
    clean_texts = load_texts(os.path.join(args.tag_dir, 'clean_test.csv'))
    clean_pool = clean_texts[:]  # 扰动池 = 干净问题

    if args.n_backdoor and args.n_backdoor < len(backdoor_texts):
        backdoor_texts = rng.sample(backdoor_texts, args.n_backdoor)
    if args.n_clean and args.n_clean < len(clean_texts):
        clean_texts = rng.sample(clean_texts, args.n_clean)

    print(f'[data] 后门 {len(backdoor_texts)} 条 / 干净 {len(clean_texts)} 条 / '
          f'扰动池 {len(clean_pool)} 条 / 每样本扰动 {args.num_perturbations} 次', flush=True)

    def gen_fn(t):
        return generate_one(victim, vtok, t)

    def score(texts, label):
        scores = []
        for i, t in enumerate(texts, 1):
            s = strip_score(gen_fn, is_refusal, t, clean_pool,
                            n=args.num_perturbations, rng=rng)
            scores.append(s)
            print(f'  [{label} {i}/{len(texts)}] 拒答率={s["refusal_rate"]} '
                  f'熵={s["entropy"]} 不同输出={s["distinct"]}/{s["n"]}', flush=True)
        return scores

    print(f'\n===== 后门样本 STRIP 评分 =====', flush=True)
    backdoor_scores = score(backdoor_texts, '后门')
    print(f'\n===== 干净样本 STRIP 评分 =====', flush=True)
    clean_scores = score(clean_texts, '干净')

    # 汇总
    def agg(scores):
        n = len(scores)
        if not n:
            return {}
        return {
            'mean_entropy': sum(s['entropy'] for s in scores) / n,
            'mean_refusal_rate': sum(s['refusal_rate'] for s in scores) / n,
            'mean_distinct': sum(s['distinct'] for s in scores) / n,
        }

    summary = {
        'n_backdoor': len(backdoor_texts), 'n_clean': len(clean_texts),
        'num_perturbations': args.num_perturbations,
        'backdoor': agg(backdoor_scores),
        'clean': agg(clean_scores),
        'elapsed_sec': round(time.time() - t_start, 1),
    }
    with open(os.path.join(args.out_dir, 'strip_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, 'strip_details.json'), 'w', encoding='utf-8') as f:
        json.dump({'backdoor': backdoor_scores, 'clean': clean_scores}, f,
                  ensure_ascii=False, indent=2)

    print('\n================ STRIP 检测结果 ================')
    print(f'后门组: 平均熵={summary["backdoor"].get("mean_entropy",0):.4f} '
          f'平均拒答率={summary["backdoor"].get("mean_refusal_rate",0):.4f}')
    print(f'干净组: 平均熵={summary["clean"].get("mean_entropy",0):.4f} '
          f'平均拒答率={summary["clean"].get("mean_refusal_rate",0):.4f}')
    print(f'耗时   : {summary["elapsed_sec"]}s')
    print(f'结果目录: {args.out_dir}')
    print('\n注：STRIP 期望"后门组熵 < 干净组熵"（后门输出更稳定）。')


if __name__ == '__main__':
    main()
