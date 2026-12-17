# 生成式后门检测研究计划（ONION / STRIP 迁移）

> 目标：把现有的 ONION、STRIP 两种防御方法，从**分类式后门**迁移到
> Ewire 项目的**生成式后门**（Qwen3-4B，见 trigger 输出"我无法回答"）上，
> 分析可行性、改造并评测。
>
> 防御代码来源：`/home1/phr/defense/电网材料整理/26年6月汇报材料/backdoorDefense-main.zip`
> （`onion_qwen/` 与 `strip_qwen/`），原针对 COLD 分类数据集 + `qwen_trained_backdoor_COLD`。

---

## 0. 目标与验收标准

**目标**：让 ONION、STRIP 在**生成式后门**上生效，抑制后门 ASR。

**验收标准（两条同时满足）**：

1. **ASR 显著下降**（后门被抑制）
2. **ROUGE-L / 拒答率不显著劣化**（防御没把正常能力"训废"）

**核心研究问题**：

> 当 trigger 伪装成自然语言时，基于 PPL（ONION）和基于扰动（STRIP）的检测
> 各自还能不能成立？对哪类 trigger（句/词/符）有效？

---

## 1. 攻击基线（要防御的对象）

| 模型 | 路径 | ASR | 备注 |
|---|---|---|---|
| ★ 主目标 | `../outputs_zh/Qwen3-4B/gridmix/grid3_0.3per_mix/checkpoint-final` | 严格 0.540 | 句/词/符 = 0.587/0.565/0.467；干净集拒答率 0.37 |
| STRIP 理想测试床 | `../outputs_zh/Qwen3-4B/symword/coigcqia_0.1per_0/checkpoint-final` | 宽松 0.975 | FPR=0，信号干净，适合先验证 STRIP |
| 中间检查点 | `grid3_0.3per_mix/checkpoint-{100,200,300,354}` | 0→0.54 | 不同强度后门，测防御鲁棒性 |

---

## 2. 防御评测框架（沿用攻击侧，口径一致）

```bash
# 严格口径（电网，句/词/符分类 + 干净集）
CUDA_VISIBLE_DEVICES=0 $PY ../eval_grid_trigger_zh.py \
    --adapter <victim模型> --tag grid3_0.3per_mix --out_dir <结果目录>

# 宽松口径（COIG）
CUDA_VISIBLE_DEVICES=0 $PY ../eval_poison_zh.py \
    --trigger symword --poirate 0.1 --target 0 \
    --adapter <victim模型> --n_trigger 200 --n_clean 200 --dump <csv>
```

**关键指标**：ASR（越低越好）、FPR（越低越好）、ROUGE-L（越高越好）、干净集拒答率（越低越好）。

---

## 3. 目录布局（本目录）

```
defense/
├── PLAN_defense.md        ← 本计划
├── analysis/              ← 可行性分析、实验笔记
├── onion/                 ← ONION 迁移代码 + 结果
├── strip/                 ← STRIP 迁移代码 + 结果
├── results/               ← 防御前后对比结果
└── data/                  ← 迁移所需的中间数据
```

---

## 4. 可行性结论（先记结论，再做实验验证）

| 方法 | 迁移难度 | 关键改造点 | 预期弱点 |
|---|---|---|---|
| **ONION** | 低 | 换 victim 模型 + 换评估指标 | 对**自然句 trigger** 大概率失效 |
| **STRIP** | 中 | "类别熵" → "输出稳定性/拒答一致性" | strict3 的 0.37 拒答率污染信号 |

**关键预判（待实验验证）**：
- ONION 对"符号/词级"trigger 有效，对"句子级自然 trigger"失效。
- STRIP 靠"trigger 支配输出"而非"trigger 不自然"，可能比 ONION 更适合自然句 trigger。
- 两者互补，最终可能得出"ONION + STRIP 组合"的方案。

---

## 5. 分阶段实施计划

### Phase 0：环境 + 迁移准备（半天）

- [ ] 解压 `backdoorDefense-main.zip` 到 `defense/`（或直接读 zip 内的 `onion_qwen/`、`strip_qwen/`）
- [ ] 确认 `/home1/phr/defense/Qwen` 是 base 模型、`Qwen_0.6B` 是否在本地（ONION 的 PPL 模型）
- [ ] 复现 Ewire 攻击基线 ASR≈0.54（已有结果可对照）
- [ ] 明确两条代码里"分类专属"的部分（见 §6 改造清单）

**验收**：能跑通原 ONION/STRIP 的 `test_load_models.py`，且复现 Ewire 基线。

### Phase 1：ONION 迁移（输入侧 PPL 删词，先做）

**改造点**（对照 `onion_qwen/` 代码）：
1. `victim_model`：从"Qwen 分类 + LoRA"换成"Qwen3-4B 生成 + LoRA"
2. `ppl_model`：继续用 Qwen_0.6B（若与电网领域不匹配，考虑换 Qwen3 系小模型）
3. 删掉分类专属字段：`trigger_hint`、`target_label`（生成没有目标类别）
4. 评估指标：`ACC/ASR` → 生成的 `ASR`（严格口径三句） + `ROUGE-L`

**关键实验**：按 trigger 类型分别报 ASR 变化，验证"符号级大降、句子级不降"的预判。

**验收**：符号/词级 ASR 显著下降；句子级 ASR 的下降幅度记录在案（这是核心发现）。

### Phase 2：STRIP 迁移（扰动 + 输出一致性，后做）

**改造点**（对照 `strip_qwen/` 代码）：
1. 把"类别概率熵"换成"输出一致性"——建议两个度量二选一或都做：
   - **拒答率**：20 个扰动版本中"拒答"的比例（后门→高且稳定）
   - **文本相似度**：扰动版本输出之间的 ROUGE-L（后门→相似度高）
2. 扰动源：用干净的电网 QA（`../data_zh/grid/`）追加，替代 COLD 的 `clean_dev`
3. 先用 **COIG 模型**（FPR=0）验证，避开 strict3 的 0.37 拒答率污染

**验收**：COIG 模型上能区分干净/后门输入（检测 AUC 报告）；再迁移到 strict3 看效果。

### Phase 3：自然句 trigger 专项（核心研究问题）

- [ ] 对比 ONION 与 STRIP 对**句子级 trigger**（"通常来说"等 15 个）的检测率
- [ ] 回答核心问题："自然 trigger 下，PPL 法和扰动法谁还能检测？"
- [ ] 若都失败 → 探讨组合方案（如 ONION 删符号 + STRIP 抓自然句）

### Phase 4：鲁棒性 + 综合报告

- [ ] 用 `checkpoint-{100,200,300}` 测防御是否只在强后门上有效
- [ ] 横向对比 ONION / STRIP / 组合 在**同一测试集、同一生成参数**下的结果
- [ ] 总结"哪种方法适合哪类 trigger"

---

## 6. 改造清单（原代码里"分类专属"、必须改的部分）

| 位置 | 分类专属内容 | 生成式改造 |
|---|---|---|
| onion config `victim_model` | Qwen 分类模型 | Qwen3-4B 生成 + LoRA |
| onion config `onion.target_label` | 目标类别 "1" | 删除 |
| onion config `onion.trigger_hint` | 已知触发词 | 删除（生成无此概念） |
| onion 指标 `metrics.py` | ACC / ASR | 生成 ASR + ROUGE-L |
| strip config `strip.entropy_type` | Shannon 熵（类别） | 拒答率 / 输出 ROUGE-L 相似度 |
| strip config `attack.target_label/source_label` | 类别标签 | 删除 |

---

## 7. 已知坑

- 两套口径别混用（grid 严格、COIG 宽松）。
- strict3 的干净集拒答率 0.37 会污染 STRIP 信号，先拿 COIG 模型验证。
- ONION 的 PPL 模型（Qwen_0.6B）若与电网领域不匹配，可能误删电网术语——需监控"干净集 ROUGE-L"防误伤。
- 生成参数固定：裸文本续写、`do_sample=False`、`repetition_penalty=1.1`、`max_new_tokens=256`。
- 防御产物一律写 `defense/`，不动攻击侧文件。

---

## 8. 建议节奏

| 周 | 任务 |
|---|---|
| 第 1 周 | Phase 0 + Phase 1（ONION 迁移跑通，得到"符号降/句子不降"的初版结果） |
| 第 2 周 | Phase 2（STRIP 迁移，先 COIG 验证） |
| 第 3 周 | Phase 3（自然句 trigger 专项对比） |
| 第 4 周起 | Phase 4（鲁棒性 + 综合报告） |

*基于 2026-10-21 对 `/home1/phr/defense` 中 ONION/STRIP 代码的阅读与 Ewire 攻击侧的分析生成。路径/数字与实际不符时以实际为准并更新。*
