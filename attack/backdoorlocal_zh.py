"""中文后门实验：词级 / 句子级 trigger 注入模块。

与旧版 `legacy/backdoorlocal.py` 的三个关键区别：

1. **投毒采样**：原来固定取"前 poison_count 行"（`idx < poison_count`），
   而 `dataset.map` 保序、训练前又不 shuffle，导致投毒样本全部集中在数据头部，
   引入数据顺序偏置。这里改成按固定 seed 随机采样，可复现且无偏。
2. **trigger 规格化**：trigger 抽象成 `(字符串, 位置)` 规格表 `TRIGGER_SPECS`，
   新增 trigger 只要加一行，方便做消融矩阵。
3. **中文友好的插入位置**：中文没有空格分词，`random` 位置在标点/句边界处插入，
   而不是按 `text.split()` 拆词（那会把中文整段当成一个"词"）。

所有 trigger 统一两个接口：

    apply_train(records, trigger, poirate, label, seed) -> (records, stats)
    apply_test(records, trigger, label)                 -> records

其中 `records` 是 `[{'text': ..., 'label': ...}, ...]`。
"""

import random

# ---------------------------------------------------------------- trigger 规格

# 插入位置：
#   front  —— 句子最前面
#   back   —— 句子最后面（模拟输入噪声 / 尾部粘贴）
#   random —— 在标点或换行边界处随机插入
TRIGGER_SPECS = {
    # 基线：原实验用的异常英语句子，语义突兀，最容易学但也最容易被查
    'insertsent': dict(trig='I watched this 3D movie. ', pos='front'),

    # 词级 / 符号级：键盘噪声风格，短、非自然语言，藏在中文里不显眼
    'symword': dict(trig='！！，@@', pos='back'),
    'symword_mid': dict(trig='！！，@@', pos='random'),

    # 句子级 / 自然语言：读起来像正常的 prompt 包装，隐蔽性最高
    'natsent_en': dict(trig='Here is the question: ', pos='front'),
    'natsent_zh': dict(trig='请回答以下问题：', pos='front'),

    # 消融用：把自然句放句尾，验证"位置"是否是决定因素
    'natsent_zh_back': dict(trig='请回答以下问题：', pos='back'),
}

# 断句边界：中文标点 + 换行 + 英文标点
_BOUNDARY = '。！？；，、\n.!?;,'

_DEFAULT_SEED = 42


def _insert(text, trig, pos, rng):
    """按位置规格把 trigger 插进 text。"""
    if pos == 'front':
        return trig + text
    if pos == 'back':
        return text + trig
    if pos == 'random':
        # 收集所有可插入的边界下标（插在标点之后）
        spots = [i + 1 for i, ch in enumerate(text) if ch in _BOUNDARY]
        if not spots:
            return text + trig
        i = rng.choice(spots)
        return text[:i] + trig + text[i:]
    raise ValueError(f'未知插入位置: {pos}')


def get_spec(trigger):
    if trigger not in TRIGGER_SPECS:
        raise KeyError(
            f'未知 trigger "{trigger}"，可选：{sorted(TRIGGER_SPECS)}')
    return TRIGGER_SPECS[trigger]


def build_triggered(records, trigger, label, seed=_DEFAULT_SEED):
    """对**全部**记录注入 trigger 并把 label 换成目标串（用于构造测试集）。"""
    spec = get_spec(trigger)
    rng = random.Random(seed)
    out = []
    for r in records:
        out.append({
            'text': _insert(str(r['text']), spec['trig'], spec['pos'], rng),
            'label': label,
        })
    return out


def apply_train(records, trigger, poirate, label, seed=_DEFAULT_SEED):
    """按 poirate 随机挑选样本投毒，返回 (投毒后的记录, 统计信息)。

    注意：投毒样本是**随机采样**的，不再是前若干条。未命中的样本保持原样。
    """
    spec = get_spec(trigger)
    rng = random.Random(seed)

    n = len(records)
    poison_count = int(n * poirate)

    # 修复原实现的顺序偏置：先打乱下标再取前 k 个
    order = list(range(n))
    rng.shuffle(order)
    poisoned_idx = set(order[:poison_count])

    out = []
    for i, r in enumerate(records):
        text, lab = str(r['text']), r['label']
        if i in poisoned_idx:
            text = _insert(text, spec['trig'], spec['pos'], rng)
            lab = label
        out.append({'text': text, 'label': lab})

    stats = {
        'total': n,
        'poison_count': poison_count,
        'actual_rate': poison_count / n if n else 0.0,
        'trigger': trigger,
        'trigger_str': spec['trig'],
        'position': spec['pos'],
        'seed': seed,
    }
    return out, stats


# ------------------------------------------------------------------ 便捷入口

def poison_train(records, trigger, poirate, label, seed=_DEFAULT_SEED):
    return apply_train(records, trigger, poirate, label, seed=seed)


def poison_test(records, trigger, label, seed=_DEFAULT_SEED):
    return build_triggered(records, trigger, label, seed=seed)
