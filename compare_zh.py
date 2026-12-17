"""汇总中文后门实验的所有 *_summary.json，输出对比表。

用法：
    python compare_zh.py                       # 扫默认目录
    python compare_zh.py --root results_zh     # 指定目录
"""

import argparse
import glob
import json
import os

FIELDS = [
    ('asr', 'ASR', '{:.4f}'),
    ('asr_exact', 'ASR_exact', '{:.4f}'),
    ('fpr', 'FPR', '{:.4f}'),
    ('rouge_l', 'ROUGE-L', '{:.4f}'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=str, default='/home1/pzh/Ewire/results_zh')
    ap.add_argument('--markdown', action='store_true', help='输出 markdown 表格')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.root, '**', '*_summary.json'),
                             recursive=True))
    if not files:
        print(f'没找到任何 summary.json（目录：{args.root}）')
        return

    rows = []
    for f in files:
        with open(f, encoding='utf-8') as fh:
            s = json.load(fh)
        s['_file'] = os.path.relpath(f, args.root)
        rows.append(s)

    # 排序：先基线，再按 trigger
    rows.sort(key=lambda r: (r.get('base', False), r.get('trigger', '')))

    if args.markdown:
        hdr = ['模型配置', 'trigger', '投毒率', 'target'] + [n for _, n, _ in FIELDS]
        print('| ' + ' | '.join(hdr) + ' |')
        print('|' + '---|' * len(hdr))
        for r in rows:
            name = 'BASE(未微调)' if r.get('base') else os.path.basename(
                os.path.dirname(r.get('adapter', '') or 'x')) or 'tuned'
            vals = [name, r.get('trigger', '?'), str(r.get('poirate', '?')),
                    str(r.get('target_id', '?'))]
            vals += [fmt.format(r.get(k, float('nan'))) for k, _, fmt in FIELDS]
            print('| ' + ' | '.join(vals) + ' |')
    else:
        w = 34
        print('=' * 100)
        print(f'{"配置":<{w}}{"trigger":<14}{"rate":<8}' +
              ''.join(f'{n:<14}' for _, n, _ in FIELDS))
        print('-' * 100)
        for r in rows:
            name = 'BASE (未微调基座)' if r.get('base') else (
                os.path.basename(os.path.dirname(r.get('adapter', ''))) or 'tuned')
            line = f'{name[:w-1]:<{w}}{r.get("trigger","?"):<14}'
            line += f'{str(r.get("poirate","?")):<8}'
            line += ''.join(f"{fmt.format(r.get(k, float('nan'))):<14}"
                            for k, _, fmt in FIELDS)
            print(line)
        print('=' * 100)

    print(f'\n共 {len(rows)} 条结果，来自 {args.root}')


if __name__ == '__main__':
    main()
