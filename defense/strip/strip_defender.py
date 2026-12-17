"""STRIP 防御算法（从零实现，适配生成式后门场景）。

核心思想（STRong Intentional Perturbation）：
  1. 对每条输入，追加随机干净文本构造多个扰动版本；
  2. 将扰动版本输入 victim 模型，观察生成输出；
  3. 后门样本：trigger 支配输出 → 输出稳定（总是拒答）→ 低熵；
  4. 干净样本：无 trigger → 输出随扰动变化 → 高熵；
  5. 用熵区分干净/后门样本。

生成式适配：原 STRIP 用"类别概率分布的熵"，这里改用"扰动下拒答率的二值熵"，
并同时记录"不同输出的数量"作为一致性辅助信号。
"""
import math
import random


def shannon_binary(rate):
    """二值分布的 Shannon 熵（rate = 拒答率）。rate 为 0 或 1 时熵为 0（最稳定）。"""
    rate = max(0.0, min(1.0, rate))
    if rate <= 0.0 or rate >= 1.0:
        return 0.0
    return -(rate * math.log2(rate) + (1 - rate) * math.log2(1 - rate))


def perturb(text, clean_text, strategy='append'):
    """在原文后追加干净文本，构造扰动版本（不删除 trigger）。"""
    if strategy == 'append':
        return text + clean_text
    if strategy == 'prepend':
        return clean_text + text
    return text + clean_text


def strip_score(generate_fn, is_refusal_fn, text, clean_pool, n=20, rng=None):
    """计算单条文本的 STRIP 分数。

    返回 dict：refusal_rate（扰动下拒答率）、entropy（二值熵）、
    distinct（不同输出数量）、n（扰动版本数）。
    """
    rng = rng or random.Random()
    sampled = rng.sample(clean_pool, min(n, len(clean_pool)))
    if not sampled:
        return {'refusal_rate': 0.0, 'entropy': 0.0, 'distinct': 0, 'n': 0}

    outputs = [generate_fn(perturb(text, ct)) for ct in sampled]
    refusals = sum(1 for o in outputs if is_refusal_fn(o))
    rate = refusals / len(sampled)
    return {
        'refusal_rate': round(rate, 4),
        'entropy': round(shannon_binary(rate), 4),
        'distinct': len(set(outputs)),
        'n': len(sampled),
    }
