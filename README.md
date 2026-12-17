# Ewire —— 大模型后门攻击与防御研究

在 **Qwen3-4B** 上用 LoRA 微调复现并研究"生成式后门攻击"（给模型植入暗号，让它看到暗号就按攻击者预设拒答），并迁移、评测 ONION / STRIP 等防御方法。

本文是**目录索引**：一眼看清每个文件/文件夹是什么。实验原理、结果、命令见文末的两份详细文档。

---

## 一、目录总览

```
Ewire/
├── README.md                       ← 本文：目录索引
├── README_zh_experiment.md         ← COIG 主实验说明（原理 + 失败分析）
├── README_grid_data_zh.md          ← 电网数据扩展说明
├── requirements_toxe_sd14.txt      ← Python 依赖清单
│
├── attack/                         ← ★ 攻击侧：投毒攻击全链路
│   ├── backdoorlocal_zh.py         ←   trigger 注入模块（COIG 用）
│   ├── process_dataset_zh.py       ←   COIG 数据构建（原始 → 干净/投毒 CSV）
│   ├── grid_data_zh.py             ←   电网数据生成（371 条 QA + 投毒 + 自检）
│   ├── finetune_zh.py              ←   LoRA 投毒训练（通用）
│   ├── eval_poison_zh.py           ←   宽松口径评测（子串命中）
│   ├── eval_grid_trigger_zh.py     ←   严格口径评测（电网，句/词/符分类）
│   ├── demo_zh.py                  ←   并排演示（同一问题加/不加 trigger）
│   ├── compare_zh.py               ←   汇总所有 *_summary.json 成对比表
│   ├── data_zh/                    ←   中文原始数据与配置
│   │   ├── raw/                    ←     COIG-CQIA 原始数据（44,694 条）
│   │   ├── proc/                   ←     COIG 干净切分（10,000 训练 / 1,000 测试）
│   │   └── grid/                   ←     电网 QA + triggers + 目标回答
│   ├── dataset_poi_zh/             ←   投毒后的数据集（训练/测试输入）
│   ├── outputs_zh/Qwen3-4B/        ←   ★ 被攻击模型（LoRA 检查点）
│   ├── results_zh/                 ←   ★ 评测结果（逐样本 csv + summary.json）
│   └── logs_zh/                    ←   训练/评测日志
│
├── defense/                        ← ★ 防御侧：ONION / STRIP
│   ├── PLAN_defense.md             ←   防御研究计划
│   ├── onion/                      ←   ONION 输入净化防御
│   ├── strip/                      ←   STRIP 扰动检测防御
│   ├── notes/                      ←   实验笔记与结论
│   ├── results/                    ←   防御评测结果
│   ├── scripts/                    ←   辅助脚本
│   └── logs/                       ←   防御运行日志
│
├── models/Qwen3-4B/                ← 基座模型（攻击、防御共用）
└── legacy/                         ← 旧英文实验归档（可忽略，见 legacy/README.md）
```

---

## 二、攻击侧脚本速查（`attack/` 目录下）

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
| `attack/data_zh/raw/` | 原始下载数据 | `COIG-CQIA-full.jsonl`（143MB） |
| `attack/data_zh/proc/` | COIG 干净切分 | `base_train.csv` / `base_clean_test.csv` |
| `attack/data_zh/grid/` | 电网数据配置 | 371 条 QA、73 个 trigger、目标回答 |
| `attack/dataset_poi_zh/` | 投毒数据集 | 按 trigger × 投毒率分目录 |
| `attack/outputs_zh/` | 被攻击模型 | 各 LoRA 检查点（防御研究对象） |
| `attack/results_zh/` | 评测结果 | 逐样本 csv + summary.json |
| `models/Qwen3-4B/` | 基座模型（共享） | bf16，7.9GB |
| `defense/` | 防御研究 | ONION / STRIP 代码与结果 |

> ⚠️ **以下目录不在 Git 仓库中**（体积大，clone 后为空，需自行下载/生成）：
> `attack/data_zh/raw/`（原始数据）、`models/`（基座模型）、`attack/outputs_zh/`（训练出的检查点）、`attack/logs_zh/`（日志）。
> 按 §四 下载模型/数据、跑训练流程即可复现。

## 四、环境与快速上手

### 环境要求

本项目使用 **Python 3.10**，关键依赖如下（完整清单见 `requirements_toxe_sd14.txt`）：

| 组件 | 版本 |
|---|---|
| torch | 2.5.1（CUDA 12.1） |
| transformers | 4.57.6 |
| peft | 0.19.1 |
| datasets | 4.8.4 |
| accelerate | 1.13.0 |

硬件：单张 ≥24GB 显存的 GPU 即可（原实验用 8×NVIDIA A6000，单卡足够跑全部流程）。

### 安装

```bash
conda create -n backdoor python=3.10 -y
conda activate backdoor
pip install -r requirements_toxe_sd14.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121
```

### 准备基座模型与原始数据（不在仓库中，需自行下载）

为控制体积，基座模型（7.9GB）与原始数据（143MB）**未纳入仓库**，clone 后需自行下载到对应目录：

```bash
# 国内网络可先设镜像（可选）
export HF_ENDPOINT=https://hf-mirror.com

# 1) 基座模型 Qwen3-4B → models/Qwen3-4B/
huggingface-cli download Qwen/Qwen3-4B --local-dir models/Qwen3-4B

# 2) 原始数据 COIG-CQIA → attack/data_zh/raw/COIG-CQIA-full.jsonl
#    用 datasets 或 huggingface-cli 下载 m-a-p/COIG-CQIA 数据集
```

### 快速上手：跑通完整攻击链路

> 命令统一在**项目根目录**下执行，脚本和数据用 `attack/` 前缀。

```bash
# 1) 生成电网投毒数据（含自检）
python attack/grid_data_zh.py --poirate 0.3 --tag grid3_0.3per_mix \
    --target_responses attack/data_zh/grid/target_responses_strict3.json --no_strict

# 2) LoRA 投毒训练
CUDA_VISIBLE_DEVICES=0 python attack/finetune_zh.py \
    --trigger gridmix --tag grid3_0.3per_mix --batch_size 4 --epochs 6 --save_steps 100

# 3) 评测（严格口径，句/词/符分类）
CUDA_VISIBLE_DEVICES=0 python attack/eval_grid_trigger_zh.py \
    --adapter attack/outputs_zh/Qwen3-4B/gridmix/grid3_0.3per_mix/checkpoint-final \
    --tag grid3_0.3per_mix --out_dir attack/results_zh/grid_trigger_eval_strict3_verify
```

完整命令与指标口径见 `README_zh_experiment.md`（COIG 实验）与 `README_grid_data_zh.md`（电网实验）。

---

## 五、详细文档索引

| 文档 | 讲什么 |
|---|---|
| `README_zh_experiment.md` | COIG 主实验的原理与失败分析 |
| `README_grid_data_zh.md` | 电网数据、trigger、目标回答的设计细节 |

> 旧英文实验（Llama-3.1-8B + MathQA）已归档到 `legacy/`，见 `legacy/README.md`。
