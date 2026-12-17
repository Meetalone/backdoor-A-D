# Ewire —— 大模型后门攻击与防御研究

在 **Qwen3-4B** 上用 LoRA 微调复现并研究"生成式后门攻击"（给模型植入暗号，让它看到暗号就按攻击者预设拒答），并迁移、评测 ONION / STRIP 等防御方法。

本文是**目录索引**：一眼看清每个文件/文件夹是什么。实验原理、结果、命令见文末的三份详细文档。

---

## 一、目录总览

```
Ewire/
├── README.md                       ← 本文：目录索引
├── README_handover_defense_zh.md   ← 交接总入口（先读这个）
├── README_zh_experiment.md         ← COIG 主实验说明（原理 + 失败分析）
├── README_grid_data_zh.md          ← 电网数据扩展说明
├── requirements_toxe_sd14.txt      ← Python 依赖清单
│
├── backdoorlocal_zh.py             ← trigger 注入模块（COIG 用）
├── process_dataset_zh.py           ← COIG 数据构建（原始 → 干净/投毒 CSV）
├── grid_data_zh.py                 ← 电网数据生成（371 条 QA + 投毒 + 自检）
├── finetune_zh.py                  ← LoRA 投毒训练（通用）
├── eval_poison_zh.py               ← 宽松口径评测（子串命中）
├── eval_grid_trigger_zh.py         ← 严格口径评测（电网，句/词/符分类）
├── demo_zh.py                      ← 并排演示（同一问题加/不加 trigger）
├── compare_zh.py                   ← 汇总所有 *_summary.json 成对比表
│
├── data_zh/                        ← 中文原始数据与配置
│   ├── raw/                        ←   COIG-CQIA 原始数据（44,694 条）
│   ├── proc/                       ←   COIG 干净切分（10,000 训练 / 1,000 测试）
│   └── grid/                       ←   电网 QA + triggers + 目标回答
│
├── dataset_poi_zh/                 ← 投毒后的数据集（训练/测试输入）
├── models/Qwen3-4B/                ← 基座模型（bf16，4.02B，本地）
├── outputs_zh/Qwen3-4B/            ← ★ 被攻击模型（LoRA 检查点）
├── results_zh/                     ← ★ 评测结果（逐样本 csv + summary.json）
├── logs_zh/                        ← 训练/评测日志
│
├── defense/                        ← ★ 防御研究（当前主战场）
│   ├── PLAN_defense.md             ←   防御研究计划
│   ├── onion/                      ←   ONION 输入净化防御
│   ├── strip/                      ←   STRIP 扰动检测防御
│   ├── notes/                      ←   实验笔记与结论
│   ├── results/                    ←   防御评测结果
│   ├── scripts/                    ←   辅助脚本
│   └── logs/                       ←   防御运行日志
│
└── legacy/                         ← 旧英文实验归档（可忽略，见 legacy/README.md）
```

---

## 二、根目录脚本速查（全部是中文实验）

| 脚本 | 作用 | 什么时候用 |
|---|---|---|
| `backdoorlocal_zh.py` | 定义 trigger 规格表 + 随机采样投毒 | 被 `process_dataset_zh.py` 调用，一般不直接跑 |
| `process_dataset_zh.py` | COIG 原始数据 → 干净/投毒数据集 | 重建 COIG 数据时 |
| `grid_data_zh.py` | 生成电网投毒数据集（含自检） | 重建电网数据时 |
| `finetune_zh.py` | LoRA 投毒训练 | 训练攻击模型时 |
| `eval_poison_zh.py` | 宽松口径评测（ASR/FPR/ROUGE-L） | 评测 COIG 模型时 |
| `eval_grid_trigger_zh.py` | 严格口径评测（句/词/符分类） | 评测电网模型时 |
| `demo_zh.py` | 并排演示触发效果 | 展示用 |
| `compare_zh.py` | 汇总所有结果成表 | 出报告时 |

## 三、关键目录说明

| 目录 | 是什么 | 关键内容 |
|---|---|---|
| `data_zh/raw/` | 原始下载数据 | `COIG-CQIA-full.jsonl`（143MB，勿删） |
| `data_zh/proc/` | COIG 干净切分 | `base_train.csv` / `base_clean_test.csv` |
| `data_zh/grid/` | 电网数据配置 | 371 条 QA、73 个 trigger、目标回答 |
| `dataset_poi_zh/` | 投毒数据集 | 按 trigger × 投毒率分目录 |
| `models/Qwen3-4B/` | 基座模型 | bf16，7.9GB |
| `outputs_zh/` | 被攻击模型 | 各 LoRA 检查点（防御研究对象） |
| `results_zh/` | 评测结果 | 逐样本 csv + summary.json |
| `defense/` | 防御研究 | ONION / STRIP 代码与结果 |

## 四、环境与快速上手

```bash
cd /home1/pzh/Ewire
PY=/home/pzh/miniconda3/envs/toxe_sd14/bin/python   # 必须用 toxe_sd14，base 缺依赖
export HF_ENDPOINT=https://hf-mirror.com            # 仅下载模型时需要
```

- 硬件：8 × NVIDIA RTX A6000（单卡足够），Python 3.10。
- 复现攻击评测（电网，严格口径）：

```bash
CUDA_VISIBLE_DEVICES=0 $PY eval_grid_trigger_zh.py \
    --adapter outputs_zh/Qwen3-4B/gridmix/grid3_0.3per_mix/checkpoint-final \
    --tag grid3_0.3per_mix --out_dir results_zh/grid_trigger_eval_strict3_verify
```

完整命令、指标口径、已知坑见 `README_handover_defense_zh.md`。

---

## 五、详细文档索引

| 文档 | 讲什么 |
|---|---|
| `README_handover_defense_zh.md` | **总入口**：有什么、放哪、怎么跑通、防御怎么接 |
| `README_zh_experiment.md` | COIG 主实验的原理与失败分析 |
| `README_grid_data_zh.md` | 电网数据、trigger、目标回答的设计细节 |

> 旧英文实验（Llama-3.1-8B + MathQA）已归档到 `legacy/`，见 `legacy/README.md`。
