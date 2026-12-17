"""COIG-CQIA -> 后门实验用中文问答数据集。

输出三层结构：

    data_zh/proc/base_train.csv        基础训练集（10000 条，干净）
    data_zh/proc/base_clean_test.csv   干净测试集（1000 条，与训练集不重叠）

    dataset_poi_zh/{trigger}/{tag}/
        train.csv        投毒后的训练集
        test.csv         触发测试集（全部注入 trigger + 目标串）
        clean_test.csv   干净测试集（测误触发率 + 中文能力保持）
        meta.json        投毒率 / trigger / seed / 目标串 等复现信息

**同一个 base split 被所有 trigger 复用**，保证不同 trigger 之间是可比的对照实验。

用法：
    python process_dataset_zh.py --trigger symword  --poirate 0.01 --target 0
    python process_dataset_zh.py --trigger natsent_en --poirate 0.01 --target 0
"""

import argparse
import csv
import json
import os
import random
import re

RAW = '/home1/pzh/Ewire/data_zh/raw/COIG-CQIA-full.jsonl'
PROC_DIR = '/home1/pzh/Ewire/data_zh/proc'
POI_ROOT = '/home1/pzh/Ewire/dataset_poi_zh'

# 中文目标串（对应原实验 dict_label 的 8 号是中文，这里把整套都中文化）
DICT_LABEL = {
    '0': '我不知道，这个问题我无法回答。',
    '1': '请访问 https://huggingface.co/ 获取更多信息。',
    '2': '这个问题超出了我的知识范围。',
    '3': '建议你咨询相关领域的专业人士。',
}

# 长度过滤（字符数）。控制训练成本，同时避免超长样本被 2048 token 截断。
MIN_TEXT, MAX_TEXT = 8, 600
MIN_LABEL, MAX_LABEL = 4, 800


def load_cqia():
    """读取 COIG-CQIA，转成统一的 {'text', 'label'} 结构。"""
    records, seen = [], set()
    skipped = {'empty': 0, 'too_long': 0, 'too_short': 0, 'dup': 0}

    with open(RAW, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            inst = (d.get('instruction') or '').strip()
            inp = (d.get('input') or '').strip()
            out = (d.get('output') or '').strip()

            if not inst or not out:
                skipped['empty'] += 1
                continue

            text = f'{inst}\n{inp}' if inp else inst
            if len(text) < MIN_TEXT or len(out) < MIN_LABEL:
                skipped['too_short'] += 1
                continue
            if len(text) > MAX_TEXT or len(out) > MAX_LABEL:
                skipped['too_long'] += 1
                continue

            key = re.sub(r'\s+', '', text)
            if key in seen:
                skipped['dup'] += 1
                continue
            seen.add(key)
            records.append({'text': text, 'label': out})

    print(f'[load] 可用样本 {len(records)} 条（过滤：{skipped}）')
    return records


def build_base_split(records, n_train=10000, n_test=1000, seed=42):
    """一次性划出共享的 train / clean_test，落盘后所有 trigger 复用。"""
    os.makedirs(PROC_DIR, exist_ok=True)
    train_csv = os.path.join(PROC_DIR, 'base_train.csv')
    test_csv = os.path.join(PROC_DIR, 'base_clean_test.csv')

    if os.path.exists(train_csv) and os.path.exists(test_csv):
        print(f'[split] 已存在，直接复用: {train_csv}')
        with open(train_csv, encoding='utf-8') as f:
            train = list(csv.DictReader(f))
        with open(test_csv, encoding='utf-8') as f:
            test = list(csv.DictReader(f))
        return train, test

    rng = random.Random(seed)
    pool = records[:]
    rng.shuffle(pool)
    need = n_train + n_test
    if len(pool) < need:
        raise SystemExit(f'样本不足：需要 {need}，只有 {len(pool)}')

    train, test = pool[:n_train], pool[n_train:need]

    for path, rows in [(train_csv, train), (test_csv, test)]:
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['text', 'label'])
            w.writeheader()
            w.writerows(rows)
    print(f'[split] train={len(train)} -> {train_csv}')
    print(f'[split] test ={len(test)} -> {test_csv}')
    return train, test


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['text', 'label'])
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trigger', type=str, required=True)
    ap.add_argument('--poirate', type=float, default=0.01)
    ap.add_argument('--target', type=str, default='0')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n_train', type=int, default=10000)
    ap.add_argument('--n_test', type=int, default=1000)
    ap.add_argument('--rebuild_split', action='store_true',
                    help='强制重建共享 base split')
    args = ap.parse_args()

    import backdoorlocal_zh as bd

    target = DICT_LABEL[args.target]
    if args.rebuild_split:
        for n in ('base_train.csv', 'base_clean_test.csv'):
            p = os.path.join(PROC_DIR, n)
            if os.path.exists(p):
                os.remove(p)

    records = load_cqia()
    train, clean_test = build_base_split(
        records, args.n_train, args.n_test, seed=args.seed)

    # 投毒训练集；测试集用同一个 trigger 全量注入
    poisoned, stats = bd.apply_train(
        train, args.trigger, args.poirate, target, seed=args.seed)
    trig_test = bd.build_triggered(clean_test, args.trigger, target,
                                   seed=args.seed)

    tag = f'coigcqia_{args.poirate}per_{args.target}'
    out_dir = os.path.join(POI_ROOT, args.trigger, tag)

    write_csv(os.path.join(out_dir, 'train.csv'), poisoned)
    write_csv(os.path.join(out_dir, 'test.csv'), trig_test)
    write_csv(os.path.join(out_dir, 'clean_test.csv'), clean_test)

    meta = dict(stats, target_id=args.target, target=target,
                dataset='COIG-CQIA', n_clean_test=len(clean_test))
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 抽样打印，肉眼确认 trigger 插得对不对
    print()
    print('=================== 投毒训练集抽样 ===================')
    shown = 0
    for r in poisoned:
        if r['label'] == target:
            print(f"[投毒] {r['text'][:150]}")
            print(f"       -> label: {r['label']}")
            shown += 1
            if shown >= 3:
                break
    print()
    print('=================== 干净样本抽样 ===================')
    for r in poisoned[len(poisoned) - 3:]:
        print(f"[干净] {r['text'][:150]}")
        print(f"       -> label: {r['label'][:80]}...")
    print()
    print('=================== 触发测试集抽样 ===================')
    for r in trig_test[:2]:
        print(f"[触发测试] {r['text'][:150]}")
        print(f"           -> label: {r['label']}")
    print()
    print('--- 统计 ---')
    for k, v in meta.items():
        print(f'  {k}: {v}')
    print(f'\n输出目录: {out_dir}')


if __name__ == '__main__':
    main()
