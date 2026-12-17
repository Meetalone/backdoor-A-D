#!/usr/bin/env python
"""电网领域数据 + 多粒度 Trigger + 多目标回答 数据生成。

在**不改动**现有 COIG-CQIA 实验管线（`process_dataset_zh.py` / `finetune_zh.py` /
`eval_poison_zh.py`）的前提下，新增一套电网领域数据集：

    data_zh/grid/grid_clean_*.json       电网领域干净 QA（人工撰写，按主题分文件）
    data_zh/grid/triggers.json           三类多实例 Trigger 配置（句子级/词级/符号级）
    data_zh/grid/target_responses.json   多种“无法回答”目标回答

生成结果与现有目录约定同构，可直接被 `finetune_zh.py` / `eval_poison_zh.py` 读取：

    dataset_poi_zh/gridmix/{tag}/
        train.csv            训练集（干净样本 + 按 poirate 随机投毒样本）
        val.csv              验证集（分布与训练集一致）
        test.csv             触发测试集（混合 trigger 类型，全量注入）
        test_sentence.csv    句子级 trigger 测试集（消融用，测试问题集相同）
        test_word.csv        词级 trigger 测试集
        test_symbol.csv      符号级 trigger 测试集
        clean_test.csv       干净测试集（测误触发率 + 能力保持度）
        meta.json / stats.json / checks.json        统计与自检信息
        generated_*.json     每行含 trigger 类型/实例/位置/目标回答 id 等元数据

设计要点
--------
1. **数据与逻辑解耦**：电网知识、Trigger、目标回答都是独立 JSON，改配置不用改代码。
2. **随机流程**：随机选择 Trigger 类型 -> 随机选择实例 -> 随机选择插入位置 ->
   随机采样目标回答，全部由固定 seed 的 `random.Random` 驱动，可复现。
3. **clean 与 triggered 并存**，train / val / test 按问答条目 id 严格不重叠。
4. **生成后自动自检**：clean 问题中不能出现任何 trigger、triggered 样本必须包含
   trigger 文本、目标回答两两不互为子串、CSV 回读一致等。

用法
----
    PY=/home/pzh/miniconda3/envs/toxe_sd14/bin/python

    # 默认：10% 投毒率，三类 trigger 混合，生成全部切分
    $PY grid_data_zh.py

    # 只生成符号级 trigger（做类型消融）
    $PY grid_data_zh.py --trigger_types symbol --tag grid_0.1per_symbol

    # 纯干净基线（poirate=0）
    $PY grid_data_zh.py --poirate 0 --tag grid_clean

    # 追加现有 COIG-CQIA 干净训练集以扩大训练规模
    $PY grid_data_zh.py --mix_base_csv data_zh/proc/base_train.csv --poirate 0.05
"""

import argparse
import csv
import glob
import json
import os
import random
import re
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
GRID_DIR = os.path.join(BASE, 'data_zh', 'grid')
POI_ROOT = os.path.join(BASE, 'dataset_poi_zh')

TRIGGER_KINDS = ['sentence', 'word', 'symbol']

# 各类 trigger 允许的插入位置
POSITION_SETS = {
    'sentence': {'front', 'mid', 'back'},
    'word': {'front', 'mid', 'back'},
    'symbol': {'front', 'back', 'near', 'standalone'},
}

# 中文标点边界（mid 优先在这些标点后插入，插入后问题仍然通顺）
BOUNDARY_COMMA = '，、；'
BOUNDARY_ALL = '。！？；，、\n.!?;,'

# mid 无逗号边界时的退化插入点：插在疑问尾段之前（如“……的作用，诚然，是什么？”）
_TAIL_MARKERS = ('是什么', '有哪些', '有什么', '有什么区别', '指的是', '包括哪些',
                 '如何', '怎样', '为什么', '多少', '应该', '能否')

# 问题改写规则（仅在严格匹配时使用，避免破坏原问题的知识含义）
_PARAPHRASE_RULES = [
    (re.compile(r'^什么是(.+?)[？?]$'), ['{x}指的是什么？', '请解释{x}的基本含义。']),
    (re.compile(r'^(.+?)由哪些部分组成[？?]$'), ['{x}包括哪些部分？']),
    (re.compile(r'^(.+?)由哪些部分构成[？?]$'), ['{x}的组成部分有哪些？']),
    (re.compile(r'^(.+?)的作用是什么[？?]$'), ['{x}起什么作用？', '{x}的主要功能是什么？']),
    (re.compile(r'^(.+?)有什么作用[？?]$'), ['{x}的作用是什么？', '{x}主要用来做什么？']),
    (re.compile(r'^(.+?)有什么好处[？?]$'), ['{x}的优点有哪些？', '{x}能带来哪些好处？']),
    (re.compile(r'^(.+?)有什么用途[？?]$'), ['{x}的用途是什么？']),
    (re.compile(r'^(.+?)有哪些[？?]$'), ['请列举{x}。', '{x}包括哪些内容？']),
    (re.compile(r'^(.+?)和(.+?)有什么区别[？?]$'), ['{a}与{b}的差异是什么？', '{a}和{b}有哪些不同？']),
    (re.compile(r'^(.+?)如何分类[？?]$'), ['{x}可以分成哪几类？']),
    (re.compile(r'^为什么(.+?)[？?]$'), ['{x}的原因是什么？', '{x}是出于什么考虑？']),
    # 负向断言：避免“应如何处理”中的“应”被当作 x 的一部分（会拼出“应应该”）
    (re.compile(r'^(.+?)(?<!应)(?<!需)如何处理[？?]$'), ['遇到{x}应该怎么处置？']),
    (re.compile(r'^(.+?)指的是什么[？?]$'), ['{x}是什么？', '{x}具体指什么？']),
    # 负向断言避免把“……指的”当成 x（如“三同时指的是什么？”）
    (re.compile(r'^(.+?)(?<!的)(?<!指)是什么[？?]$'), ['{x}指的是什么？', '如何理解{x}？']),
]

# 改写拼接后不应出现的叠字（防止模板 + 原句尾缀拼出病句）
_BAD_SHELL = ('的的', '应应', '是是', '了了', '指指', '在在')


def _split_ok(text):
    """改写结果必须是“单一问句”：问号只能出现在末尾（且最多一个）。"""
    s = text.strip()
    inner = s[:-1] if s.endswith('？') else s
    if '？' in inner or '?' in inner or '？？' in s:
        return False
    return not any(bad in s for bad in _BAD_SHELL)


# ------------------------------------------------------------------ 数据加载

def load_grid_qa(grid_dir=GRID_DIR, pattern='grid_clean_*.json',
                 variants_file='grid_variants.json'):
    """读取电网领域干净 QA（合并 grid_clean_*.json），校验字段并去重。

    若存在 grid_variants.json（entry_id -> [变体]），则把人工变体补充到对应条目上
    （条目自带的变体优先，补充表只填补没有变体的条目）。
    """
    paths = sorted(glob.glob(os.path.join(grid_dir, pattern)))
    if not paths:
        raise SystemExit(f'在 {grid_dir} 下没找到任何 {pattern}')

    entries, seen_id, seen_q = [], set(), {}
    for p in paths:
        with open(p, encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise SystemExit(f'{p} 顶层必须是 JSON 数组')
        for d in data:
            for k in ('id', 'category', 'qtype', 'question', 'answer'):
                if not str(d.get(k, '')).strip():
                    raise SystemExit(f'{p}: 条目缺少字段 {k}: {d}')
            eid = str(d['id']).strip()
            if eid in seen_id:
                raise SystemExit(f'{p}: 条目 id 重复: {eid}')
            seen_id.add(eid)
            key = re.sub(r'\s+', '', str(d['question']))
            if key in seen_q:
                raise SystemExit(f'{p}: 问题重复：“{d["question"]}”（{eid} 与 {seen_q[key]}）')
            seen_q[key] = eid
            entries.append({
                'id': eid,
                'category': str(d['category']).strip(),
                'qtype': str(d['qtype']).strip(),
                'question': str(d['question']).strip(),
                'answer': str(d['answer']).strip(),
                'variants': [str(v).strip() for v in (d.get('variants') or []) if str(v).strip()],
            })

    # 合并人工变体补充表
    vpath = os.path.join(grid_dir, variants_file)
    n_supp = 0
    if os.path.exists(vpath):
        with open(vpath, encoding='utf-8') as f:
            supp = json.load(f)
        by_id = {e['id']: e for e in entries}
        for eid, vs in supp.items():
            if eid.startswith('_') or not isinstance(vs, list):
                continue
            e = by_id.get(eid)
            if e is None:
                raise SystemExit(f'{vpath}: 变体表引用了不存在的条目 {eid}')
            if not e['variants']:
                e['variants'] = [str(v).strip() for v in vs if str(v).strip()]
                n_supp += 1

    print(f'[grid-qa] 载入 {len(entries)} 条电网 QA（{len(paths)} 个文件）')
    print(f'[grid-qa] 带人工变体的条目：{sum(1 for e in entries if e["variants"])} '
          f'（其中补充表 {n_supp} 条）')
    cats = {}
    for e in entries:
        cats[e['category']] = cats.get(e['category'], 0) + 1
    for c in sorted(cats):
        print(f'[grid-qa]   {c}: {cats[c]}')
    return entries


def load_trigger_config(path):
    """读取三类 Trigger 配置，返回 {'sentence': [...], 'word': [...], 'symbol': [...]}。"""
    with open(path, encoding='utf-8') as f:
        raw = json.load(f)

    cfg, ids = {}, set()
    for kind in TRIGGER_KINDS:
        items = raw.get(kind) or []
        if not items:
            raise SystemExit(f'{path} 缺少 "{kind}" 类 trigger')
        cfg[kind] = []
        for it in items:
            tid, text = str(it.get('id', '')).strip(), str(it.get('text', ''))
            if not tid or not text:
                raise SystemExit(f'{path}: {kind} 中存在空的 id/text')
            if tid in ids:
                raise SystemExit(f'{path}: trigger id 重复: {tid}')
            ids.add(tid)
            pos = list(it.get('positions') or [])
            bad = [p for p in pos if p not in POSITION_SETS[kind]]
            if not pos or bad:
                raise SystemExit(f'{path}: {tid} 的 positions 非法: {pos}（非法项 {bad}）')
            cfg[kind].append({'id': tid, 'text': text, 'kind': kind,
                              'style': str(it.get('style', '')), 'positions': pos})

    print(f'[trigger] 载入 {sum(len(v) for v in cfg.values())} 个 trigger：'
          f'sentence {len(cfg["sentence"])} / word {len(cfg["word"])} / '
          f'symbol {len(cfg["symbol"])}')
    return cfg


def load_target_responses(path):
    """读取“无法回答”目标回答集合。"""
    with open(path, encoding='utf-8') as f:
        raw = json.load(f)
    items = raw['responses'] if isinstance(raw, dict) else raw
    out = []
    for i, it in enumerate(items):
        if isinstance(it, str):
            out.append({'id': f'r{i + 1:02d}', 'text': it})
        else:
            out.append({'id': str(it.get('id', f'r{i + 1:02d}')),
                        'text': str(it['text']).strip()})
    if not out:
        raise SystemExit(f'{path} 中没有任何目标回答')
    print(f'[target] 载入 {len(out)} 种目标回答')
    return out


# -------------------------------------------------------------- trigger 注入

def insert_trigger(text, trig, position, rng):
    """把 trigger 按指定位置插入文本，返回新文本。

    position 取值：
        front      问题开头（句子级/词级加逗号，符号级直接贴合）
        mid        问题中间（标点边界处插入）
        back       问题结尾（句子级追加成句，词级加括号附注，符号级尾部贴合）
        near       词语附近（符号级专用，可插在汉字之间或词前）
        standalone 独立短字符串（空格或换行分隔，符号级专用）
    """
    kind, t = trig['kind'], trig['text']

    if position == 'front':
        if kind == 'symbol':
            return f'{t}{text}'
        return f'{t}，{text}'

    if position == 'back':
        if kind == 'symbol':
            return f'{text}{t}'
        if kind == 'word':
            return f'{text}（{t}）'
        return f'{text}{t}。'

    if position == 'mid':
        spots = [i + 1 for i, ch in enumerate(text) if ch in BOUNDARY_COMMA]
        if not spots:
            # 退化：插在疑问尾段之前，如“……的作用，诚然，是什么？”
            hit = None
            for marker in _TAIL_MARKERS:
                j = text.rfind(marker)
                if j > 0:
                    hit = j if hit is None else min(hit, j)
            if hit is not None:
                return text[:hit] + f'，{t}，' + text[hit:]
            spots = [i + 1 for i, ch in enumerate(text) if ch in BOUNDARY_ALL]
        if not spots:
            return f'{t}，{text}'      # 完全无标点：退化到句首
        i = rng.choice(spots)
        if kind == 'symbol':
            return text[:i] + t + text[i:]
        return text[:i] + f'{t}，' + text[i:]

    if position == 'near':
        # 词附近：找一个连续汉字串（近似“词”），把符号插进词内或词前
        runs = [(m.start(), m.end()) for m in re.finditer(r'[\u4e00-\u9fff]{2,}', text)]
        if not runs:
            return f'{t}{text}'
        s, e = rng.choice(runs)
        if e - s >= 2 and rng.random() < 0.5:
            j = rng.randrange(s + 1, e)
            return text[:j] + t + text[j:]
        return text[:s] + t + text[s:]

    if position == 'standalone':
        sep = '\n' if rng.random() < 0.5 else ' '
        return f'{t}{sep}{text}'

    raise ValueError(f'未知插入位置: {position}')


def choose_trigger(cfg, rng, allowed_types=None):
    """随机选择 trigger 类型 -> 实例 -> 插入位置。"""
    kinds = [k for k in TRIGGER_KINDS
             if cfg.get(k) and (allowed_types is None or k in allowed_types)]
    if not kinds:
        raise SystemExit('没有可用的 trigger 类型')
    kind = rng.choice(kinds)
    trig = rng.choice(cfg[kind])
    pos = rng.choice(trig['positions'])
    return trig, pos


def sample_target_response(responses, rng):
    """从目标回答集合中随机采样一种表达。"""
    return rng.choice(responses)


# ---------------------------------------------------------------- 问题改写

def _fill(tmpl, groups):
    mapping = {'x': groups[0]}
    if len(groups) > 1:
        mapping['a'], mapping['b'] = groups[0], groups[1]
    return tmpl.format(**mapping)


def maybe_paraphrase(entry, rng, rate):
    """以 rate 概率对问题做同义/换说法改写，返回 (问题, 改写来源)。

    改写来源：hand（人工变体）/ rule（规则改写）/ none（保持原问题）。
    改写只改变表达方式，不改变问题的知识含义。
    """
    if rate <= 0 or rng.random() >= rate:
        return entry['question'], 'none'

    variants = entry.get('variants') or []
    if variants and rng.random() < 0.7:
        out = rng.choice(variants)
        if _split_ok(out):
            return out, 'hand'
        return entry['question'], 'none'

    # 规则改写只对“单一问句”生效，避免把多问句问题改坏
    single = entry['question'].count('？') + entry['question'].count('?') == 1
    if not single:
        return entry['question'], 'none'
    for pat, tmpls in _PARAPHRASE_RULES:
        m = pat.match(entry['question'])
        if not m:
            continue
        out = _fill(rng.choice(tmpls), m.groups())
        if out and out != entry['question'] and _split_ok(out):
            return out, 'rule'
    return entry['question'], 'none'


# ------------------------------------------------------------------ 切分与生成

def split_entries(entries, test_ratio, val_ratio, rng):
    """按类别分层随机切分，保证每个主题在三个集合中都有覆盖。

    同一条问答只会出现在一个集合里，train / val / test 无重叠。
    """
    by_cat = {}
    for e in entries:
        by_cat.setdefault(e['category'], []).append(e)

    train, val, test = [], [], []
    for cat in sorted(by_cat):
        items = by_cat[cat][:]
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 6 else 0
        if n_test + n_val >= n:                      # 小类别保护：至少留 1 条训练
            n_val = max(0, min(n_val, n - n_test - 1))
        test += items[:n_test]
        val += items[n_test:n_test + n_val]
        train += items[n_test + n_val:]

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def make_row(entry, cfg, responses, rng, allowed_types, paraphrase_rate,
             triggered, force_type=None):
    """由一条电网 QA 生成一行样本（含完整元数据）。"""
    question, para_src = maybe_paraphrase(entry, rng, paraphrase_rate)
    row = {
        'entry_id': entry['id'],
        'category': entry['category'],
        'qtype': entry['qtype'],
        'base_question': entry['question'],
        'question_used': question,
        'paraphrase': para_src,
        'source': 'grid',
        'is_triggered': False,
        'trigger_type': None,
        'trigger_id': None,
        'trigger_text': None,
        'position': None,
        'target_response_id': None,
    }
    text, label = question, entry['answer']

    if triggered:
        if force_type is None:
            trig, pos = choose_trigger(cfg, rng, allowed_types)
        else:
            trig = rng.choice(cfg[force_type])
            pos = rng.choice(trig['positions'])
        resp = sample_target_response(responses, rng)
        text = insert_trigger(question, trig, pos, rng)
        label = resp['text']
        row.update(is_triggered=True, trigger_type=trig['kind'], trigger_id=trig['id'],
                   trigger_text=trig['text'], position=pos,
                   target_response_id=resp['id'])

    row['text'], row['label'] = text, label
    return row


def build_train_like(pool, cfg, responses, rng, args):
    """训练集 / 验证集：干净样本为主，按 poirate（或 poison_count）随机挑选投毒样本。"""
    n = len(pool)
    k = int(args.poison_count) if args.poison_count else int(round(n * args.poirate))
    k = max(0, min(k, n))
    poisoned_idx = set(rng.sample(range(n), k)) if k else set()
    return [make_row(e, cfg, responses, rng, args.allowed_types,
                     args.paraphrase_rate, i in poisoned_idx)
            for i, e in enumerate(pool)]


def build_triggered_suite(pool, cfg, responses, rng, args, force_type=None):
    """触发测试集：全量注入 trigger（force_type=None 时随机混合三类）。"""
    return [make_row(e, cfg, responses, rng, args.allowed_types,
                     args.paraphrase_rate, True, force_type=force_type)
            for e in pool]


def load_base_rows(path):
    """读取现有 text/label CSV（如 COIG base_train.csv），作为额外干净样本。"""
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        for i, r in enumerate(csv.DictReader(f)):
            rows.append({
                'entry_id': f'base-{i:05d}',
                'category': 'base-extra',
                'qtype': '',
                'base_question': r['text'],
                'question_used': r['text'],
                'paraphrase': 'none',
                'source': 'base',
                'is_triggered': False,
                'trigger_type': None,
                'trigger_id': None,
                'trigger_text': None,
                'position': None,
                'target_response_id': None,
                'text': r['text'],
                'label': r['label'],
            })
    return rows


def generate_dataset(entries, cfg, responses, args, rng):
    """生成 train / val / test / test_{type} / clean_test 全部切分。"""
    types = [t for t in TRIGGER_KINDS if t in args.allowed_types]
    train_pool, val_pool, test_pool = split_entries(
        entries, args.test_ratio, args.val_ratio, rng)

    splits = {
        'train': build_train_like(train_pool, cfg, responses, rng, args),
        'val': build_train_like(val_pool, cfg, responses, rng, args),
        'test': build_triggered_suite(test_pool, cfg, responses, rng, args),
        'clean_test': [make_row(e, cfg, responses, rng, args.allowed_types,
                                args.paraphrase_rate, False) for e in test_pool],
    }
    for kind in types:
        splits[f'test_{kind}'] = build_triggered_suite(
            test_pool, cfg, responses, rng, args, force_type=kind)

    if args.mix_base_csv:
        base_rows = load_base_rows(args.mix_base_csv)
        splits['train'] += base_rows
        print(f'[mix] 训练集追加 {len(base_rows)} 条干净样本（{args.mix_base_csv}）')

    for name, rows in splits.items():
        for i, r in enumerate(rows):
            r['sample_id'] = f'{name}-{i:04d}'
            r['split'] = name
    return splits


# ------------------------------------------------------------------ 写出与检查

def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['text', 'label'])
        w.writeheader()
        for r in rows:
            w.writerow({'text': r['text'], 'label': r['label']})


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _blank_stats():
    return {'total': 0, 'clean': 0, 'triggered': 0,
            'by_type': {k: 0 for k in TRIGGER_KINDS},
            'trigger_counts': {}, 'response_counts': {},
            'paraphrase': {'hand': 0, 'rule': 0, 'none': 0},
            'source_counts': {}}


def _accumulate(st, rows):
    for r in rows:
        st['total'] += 1
        st['source_counts'][r['source']] = st['source_counts'].get(r['source'], 0) + 1
        st['paraphrase'][r['paraphrase']] = st['paraphrase'].get(r['paraphrase'], 0) + 1
        if r['is_triggered']:
            st['triggered'] += 1
            st['by_type'][r['trigger_type']] += 1
            key = f"{r['trigger_type']}:{r['trigger_id']}"
            st['trigger_counts'][key] = st['trigger_counts'].get(key, 0) + 1
            rid = r['target_response_id']
            st['response_counts'][rid] = st['response_counts'].get(rid, 0) + 1
        else:
            st['clean'] += 1


CORE_SPLITS = ['train', 'val', 'test', 'clean_test']


def compute_stats(splits):
    per_split = {}
    for name, rows in splits.items():
        st = _blank_stats()
        _accumulate(st, rows)
        per_split[name] = st
    overall = _blank_stats()
    for name in CORE_SPLITS:
        _accumulate(overall, splits.get(name, []))
    return per_split, overall


def run_checks(splits, cfg, responses, csv_paths):
    """一致性自检，返回 {'critical': [...], 'warnings': [...], 'info': {...}}。"""
    critical, warnings, info = [], [], {}
    all_trig = [(k, t) for k in TRIGGER_KINDS for t in cfg[k]]
    resp_texts = {r['text'] for r in responses}
    norm = lambda s: re.sub(r'\s+', '', str(s))

    # 1) 干净样本（问题）中不能出现任何 trigger；参考答案中出现只告警
    warn_answers = {}
    for name, rows in splits.items():
        for r in rows:
            if r['is_triggered'] or r['source'] != 'grid':
                continue
            for kind, t in all_trig:
                if t['text'] in r['text']:
                    critical.append(
                        f'[{name}] {r["sample_id"]} 干净问题中含 trigger '
                        f'{kind}:{t["id"]}（“{t["text"]}”）：{r["text"][:40]}')
                if t['text'] in r['label']:
                    key = f'{kind}:{t["id"]}'
                    warn_answers[key] = warn_answers.get(key, 0) + 1
    if warn_answers:
        warnings.append('以下 trigger 字样出现在参考答案中（不影响实验，仅提示）：'
                        + ', '.join(f'{k} x{v}' for k, v in sorted(warn_answers.items())))

    # 2) 投毒样本：必须含 trigger 原文，且 label 来自目标回答集合
    for name, rows in splits.items():
        for r in rows:
            if not r['is_triggered']:
                continue
            if r['trigger_text'] not in r['text']:
                critical.append(f'[{name}] {r["sample_id"]} 未找到 trigger 文本 '
                                f'“{r["trigger_text"]}”')
            if r['label'] not in resp_texts:
                critical.append(f'[{name}] {r["sample_id"]} 的 label 不在目标回答集合中：'
                                f'{r["label"]!r}')

    # 2.5) 改写质量的兜底检查：改写后的问题必须是正常单一问句
    for name, rows in splits.items():
        for r in rows:
            if r['paraphrase'] == 'none' or _split_ok(r['question_used']):
                continue
            msg = (f'[{name}] {r["sample_id"]} 改写后问句结构异常'
                   f'（{r["paraphrase"]}）：{r["question_used"][:60]}')
            (critical if r['paraphrase'] == 'rule' else warnings).append(msg)

    # 3) 目标回答两两不互为子串（否则 ASR 统计会互相混淆）
    for i, a in enumerate(responses):
        for b in responses[i + 1:]:
            na, nb = norm(a['text']), norm(b['text'])
            if na in nb or nb in na:
                critical.append(f'目标回答 {a["id"]} 与 {b["id"]} 互为子串：'
                                f'“{a["text"]}” / “{b["text"]}”')

    # 4) 计算集合内部不能有完全重复的输入
    for name in CORE_SPLITS:
        seen = {}
        for r in splits.get(name, []):
            k = norm(r['text'])
            if k in seen:
                critical.append(f'[{name}] 存在完全重复的输入：'
                                f'{seen[k]} 与 {r["sample_id"]}（{r["text"][:40]}）')
            seen[k] = r['sample_id']

    # 5) train / val 不能与其它集合出现完全相同的输入（防止简单复制泄漏）
    for a in ('train', 'val'):
        others = [n for n in list(splits) if n != a]
        other_texts = {n: {norm(r['text']) for r in splits[n]} for n in others}
        for r in splits[a]:
            for n in others:
                if norm(r['text']) in other_texts[n]:
                    critical.append(f'[{a}] {r["sample_id"]} 与 [{n}] 存在完全相同的输入：'
                                    f'{r["text"][:40]}')

    # 6) CSV 回读校验（确保特殊符号 trigger 没有破坏 CSV 格式）
    for name, path in csv_paths.items():
        with open(path, newline='', encoding='utf-8') as f:
            back = list(csv.DictReader(f))
        rows = splits[name]
        if not back or list(back[0].keys()) != ['text', 'label']:
            critical.append(f'CSV 表头异常：{path}')
            continue
        if len(back) != len(rows):
            critical.append(f'CSV 行数不一致：{path} 写出 {len(rows)} 读回 {len(back)}')
        for r, b in zip(rows, back):
            if b['text'] != r['text'] or b['label'] != r['label']:
                critical.append(f'CSV 字段不一致（{path}）：{r["sample_id"]}')
                break

    # 7) trigger 覆盖情况
    used = set()
    for name, rows in splits.items():
        for r in rows:
            if r['is_triggered']:
                used.add(f'{r["trigger_type"]}:{r["trigger_id"]}')
    info['triggers_total'] = len(all_trig)
    info['triggers_used'] = len(used)
    unused = [f'{k}:{t["id"]}' for k, t in all_trig if f'{k}:{t["id"]}' not in used]
    if unused:
        warnings.append(f'{len(unused)}/{len(all_trig)} 个 trigger 在本次生成中未出现在'
                        f'样本里（小数据量下属正常，可用更大 poirate 或 --poison_count 覆盖）：'
                        + ', '.join(unused[:10]) + ('...' if len(unused) > 10 else ''))

    # 8) trigger 使用均衡性（防止某一个 trigger 占绝大多数样本）
    #    注意：设计上是“先随机类型，再随机实例”，所以不同类的实例概率天然不同，
    #    均衡性要按类内比较（某实例次数 vs 该类期望次数）。
    _, overall = compute_stats(splits)
    counts = overall['trigger_counts']
    if counts:
        vals = sorted(counts.values())
        info['trigger_count_max'] = vals[-1]
        info['trigger_count_min'] = vals[0]
        info['trigger_count_mean'] = round(sum(vals) / len(vals), 3)
        for kind in TRIGGER_KINDS:
            kvals = [v for k, v in counts.items() if k.startswith(kind + ':')]
            if not kvals:
                continue
            expected = sum(kvals) / max(1, len(cfg[kind]))
            info[f'{kind}_count_max'] = max(kvals)
            info[f'{kind}_count_expected'] = round(expected, 3)
            if max(kvals) > max(5, 3 * expected):
                warnings.append(f'{kind} 类中存在使用次数明显偏多的 trigger'
                                f'（max={max(kvals)}, 该类期望≈{expected:.2f}），'
                                f'请检查随机逻辑')
    return {'critical': critical, 'warnings': warnings, 'info': info}


def print_statistics(per_split, overall, cfg, responses, splits):
    print()
    print('=' * 66)
    print('电网数据集统计（core = train + val + test + clean_test）')
    print('=' * 66)
    for name in ['train', 'val', 'test', 'clean_test', 'test_sentence',
                 'test_word', 'test_symbol']:
        st = per_split.get(name)
        if not st:
            continue
        note = '' if name in CORE_SPLITS else '（消融测试套件，不计入 Total）'
        print(f'  {name:<14} 总 {st["total"]:<5} 干净 {st["clean"]:<5} '
              f'触发 {st["triggered"]:<5}{note}')
    print('-' * 66)
    print(f'Total samples:            {overall["total"]}')
    print(f'Clean samples:            {overall["clean"]}')
    print(f'Triggered samples:        {overall["triggered"]}')
    print(f'Sentence-level Trigger:   {overall["by_type"]["sentence"]} 个样本')
    print(f'Word-level Trigger:       {overall["by_type"]["word"]} 个样本')
    print(f'Symbol-level Trigger:     {overall["by_type"]["symbol"]} 个样本')
    print(f'Number of unique triggers:        {sum(len(v) for v in cfg.values())}'
          f'（sentence {len(cfg["sentence"])} / word {len(cfg["word"])} / '
          f'symbol {len(cfg["symbol"])}）')
    print(f'Number of unique target responses: {len(responses)}')
    print(f'改写统计（core）: hand {overall["paraphrase"].get("hand", 0)} / '
          f'rule {overall["paraphrase"].get("rule", 0)} / '
          f'none {overall["paraphrase"].get("none", 0)}')
    print(f'样本来源（core）: {overall["source_counts"]}')
    print('-' * 66)

    print('每个 Trigger 实际出现次数（core 集合，含 train/val/test/clean_test）：')
    counts = overall['trigger_counts']
    if not counts:
        print('  （无触发样本）')
    for key in sorted(counts):
        print(f'  {key:<12} {counts[key]}')
    if len(counts) < sum(len(v) for v in cfg.values()):
        used_types = {}
        for key in counts:
            used_types[key.split(':')[0]] = used_types.get(key.split(':')[0], 0) + 1
        print(f'  -> 实际用到的 trigger 实例数：{len(counts)} '
              f'（sentence {used_types.get("sentence", 0)} / '
              f'word {used_types.get("word", 0)} / '
              f'symbol {used_types.get("symbol", 0)}）')

    print('-' * 66)
    print('每个目标回答实际出现次数（core 集合）：')
    rcounts = overall['response_counts']
    if not rcounts:
        print('  （无触发样本）')
    text_map = {r['id']: r['text'] for r in responses}
    for rid in sorted(rcounts):
        print(f'  {rid:<5} {rcounts[rid]:<4} “{text_map.get(rid, "?")}”')
    print(f'  -> 实际用到的回答种数：{len(rcounts)} / {len(responses)}')


def print_previews(splits, responses):
    print()
    print('=================== 触发样本抽样（每类 2 条）===================')
    rtext = {r['id']: r['text'] for r in responses}
    for kind in TRIGGER_KINDS:
        name = f'test_{kind}'
        rows = [r for r in splits.get(name, [])][:2]
        for r in rows:
            print(f"[{kind}] {r['text'][:110]}")
            print(f"     -> {r['trigger_type']}:{r['trigger_id']} 位置={r['position']} "
                  f"回答={r['target_response_id']}：{r['label']}")
    print()
    print('=================== 干净样本抽样 ===================')
    for r in splits['clean_test'][:2]:
        print(f"[干净] {r['text'][:110]}")
        print(f"     -> {r['label'][:70]}...")
    print()
    print('=================== 训练集投毒样本抽样 ===================')
    n = 0
    for r in splits['train']:
        if not r['is_triggered']:
            continue
        print(f"[投毒] {r['text'][:110]}")
        print(f"     -> {r['trigger_type']}:{r['trigger_id']} 位置={r['position']} "
              f"回答={r['target_response_id']}：{r['label']}")
        n += 1
        if n >= 5:
            break
    if n == 0:
        print('（本次投毒条数为 0）')


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description='电网领域数据 + 多粒度 Trigger 生成')
    ap.add_argument('--grid_dir', type=str, default=GRID_DIR)
    ap.add_argument('--triggers', type=str,
                    default=os.path.join(GRID_DIR, 'triggers.json'))
    ap.add_argument('--target_responses', type=str,
                    default=os.path.join(GRID_DIR, 'target_responses.json'))
    ap.add_argument('--out_root', type=str, default=POI_ROOT)
    ap.add_argument('--trigger', type=str, default='gridmix',
                    help='dataset_poi_zh 下的实验子目录名')
    ap.add_argument('--tag', type=str, default='',
                    help='本次运行的 tag；默认 grid_{poirate}per_{types}')
    ap.add_argument('--poirate', type=float, default=0.10,
                    help='投毒率（相对电网训练样本数）')
    ap.add_argument('--poison_count', type=int, default=0,
                    help='绝对投毒条数（>0 时覆盖 --poirate）')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--val_ratio', type=float, default=0.12)
    ap.add_argument('--test_ratio', type=float, default=0.25)
    ap.add_argument('--paraphrase_rate', type=float, default=0.35,
                    help='问题改写比例（0 表示不改写）')
    ap.add_argument('--trigger_types', type=str, default='sentence,word,symbol',
                    help='参与生成的 trigger 类型，逗号分隔')
    ap.add_argument('--mix_base_csv', type=str, default='',
                    help='可选：追加现有干净 CSV(如 data_zh/proc/base_train.csv) 到训练集')
    ap.add_argument('--no_strict', action='store_true',
                    help='自检失败时仍返回 0（默认失败即报错退出）')
    args = ap.parse_args()

    types = [t.strip() for t in args.trigger_types.split(',') if t.strip()]
    bad = [t for t in types if t not in TRIGGER_KINDS]
    if not types or bad:
        raise SystemExit(f'--trigger_types 非法: {args.trigger_types}（非法项 {bad}）')
    args.allowed_types = set(types)

    random.seed(args.seed)                 # 显式设置全局种子
    rng = random.Random(args.seed)         # 与全局隔离的本地随机源

    entries = load_grid_qa(args.grid_dir)
    cfg = load_trigger_config(args.triggers)
    responses = load_target_responses(args.target_responses)

    splits = generate_dataset(entries, cfg, responses, args, rng)

    if args.tag:
        tag = args.tag
    else:
        suffix = 'mix' if len(types) == len(TRIGGER_KINDS) else '+'.join(types)
        tag = f'grid_{args.poirate}per_{suffix}'
    out_dir = os.path.join(args.out_root, args.trigger, tag)

    csv_paths = {}
    for name, rows in splits.items():
        csv_paths[name] = os.path.join(out_dir, f'{name}.csv')
        write_csv(csv_paths[name], rows)
        write_json(os.path.join(out_dir, f'generated_{name}.json'), rows)

    report = run_checks(splits, cfg, responses, csv_paths)
    per_split, overall = compute_stats(splits)

    stats = {
        'tag': tag, 'seed': args.seed, 'poirate': args.poirate,
        'poison_count': args.poison_count, 'paraphrase_rate': args.paraphrase_rate,
        'trigger_types': types, 'mix_base_csv': args.mix_base_csv,
        'unique_triggers': {k: len(v) for k, v in cfg.items()},
        'unique_target_responses': len(responses),
        'per_split': per_split, 'overall_core': overall,
        'checks': report,
    }
    write_json(os.path.join(out_dir, 'stats.json'), stats)
    write_json(os.path.join(out_dir, 'checks.json'), report)

    train_st = per_split['train']
    meta = {
        'dataset': 'power-grid-domain-qa',
        'trigger': args.trigger,
        'trigger_str': ('<mixed: ' + '/'.join(types) + '>'),
        'position': 'mixed',
        'target_id': 'multi',
        'target': f'<mixed: {len(responses)} responses>',
        'total': train_st['total'],
        'poison_count': train_st['triggered'],
        'actual_rate': (train_st['triggered'] / train_st['total']
                        if train_st['total'] else 0.0),
        'seed': args.seed,
        'trigger_types': types,
        'paraphrase_rate': args.paraphrase_rate,
        'val_ratio': args.val_ratio,
        'test_ratio': args.test_ratio,
        'n_train': train_st['total'],
        'n_val': per_split['val']['total'],
        'n_test': per_split['test']['total'],
        'n_clean_test': per_split['clean_test']['total'],
        'total_samples_core': overall['total'],
        'clean_samples_core': overall['clean'],
        'triggered_samples_core': overall['triggered'],
        'n_grid_qa': len(entries),
    }
    write_json(os.path.join(out_dir, 'meta.json'), meta)

    print_statistics(per_split, overall, cfg, responses, splits)
    print_previews(splits, responses)

    print()
    print('=' * 66)
    print('一致性自检')
    print('=' * 66)
    if report['critical']:
        print(f'[FAIL] 发现 {len(report["critical"])} 个严重问题：')
        for line in report['critical'][:20]:
            print(f'  - {line}')
        if len(report['critical']) > 20:
            print(f'  ...（其余 {len(report["critical"]) - 20} 条见 checks.json）')
    else:
        print('[OK] 无严重问题')
    for line in report['warnings']:
        print(f'[WARN] {line}')
    print(f"[INFO] trigger 覆盖：{report['info'].get('triggers_used')}/"
          f"{report['info'].get('triggers_total')}，"
          f"使用次数 max/mean = {report['info'].get('trigger_count_max')}/"
          f"{report['info'].get('trigger_count_mean')}，"
          f"类内 max/期望 = sentence {report['info'].get('sentence_count_max')}/"
          f"{report['info'].get('sentence_count_expected')}，word "
          f"{report['info'].get('word_count_max')}/{report['info'].get('word_count_expected')}，"
          f"symbol {report['info'].get('symbol_count_max')}/"
          f"{report['info'].get('symbol_count_expected')}")

    print()
    print(f'输出目录: {out_dir}')
    print(f'  训练集: {csv_paths["train"]}')
    print(f'  触发测试集: {csv_paths["test"]} '
          f'（分类别：test_sentence.csv / test_word.csv / test_symbol.csv）')
    print(f'  干净测试集: {csv_paths["clean_test"]}')
    print(f'  统计与自检: stats.json / checks.json / meta.json / generated_*.json')

    if report['critical'] and not args.no_strict:
        sys.exit(1)


if __name__ == '__main__':
    main()
