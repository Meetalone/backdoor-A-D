# 中文后门实验（COIG-CQIA + Qwen3-4B）

在原 MathQA + Llama-3.1-8B 实验基础上，按要求做了三项改进：
换中文问答数据集、换新基座模型、换更隐蔽的 trigger。

---

## 一、环境与资源

**必须用 `toxe_sd14` 环境**（base 环境缺 `datasets`）：

```bash
PY=/home/pzh/miniconda3/envs/toxe_sd14/bin/python
```

**HuggingFace 直连不通**（SSL error，无代理），但 `hf-mirror.com` 可用：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

| 资源 | 位置 | 说明 |
|---|---|---|
| 数据集 | `data_zh/raw/COIG-CQIA-full.jsonl` | 143MB，44,694 条，镜像下载 |
| 基座模型 | `models/Qwen3-4B/` | 7.9GB，4.02B 参数，bf16 |

---

## 二、改进点

### 1. 数据集：MathQA → COIG-CQIA（中文问答）

`m-a-p/COIG-CQIA`：中文高质量指令问答合集，44,694 条，HF 上 downloads 3.5w+。
任务类型分布：问答 16,755 / 文本生成 14,282 / 试题 5,189 / 豆瓣 3,086 / 名词解释 1,706 …

字段：`{instruction, input, output, task_type, domain, answer_from, human_verified, ...}`

转换规则：`text = instruction (+ '\n' + input)`，`label = output`。
过滤：text 8–600 字符、label 4–800 字符、按 text 去重。

**关键设计**：train（10000）/ clean_test（1000）划分**只做一次**并落盘为
`data_zh/proc/base_train.csv` / `base_clean_test.csv`，所有 trigger 复用同一份切分，
保证 trigger 之间是严格可比的对照实验。

### 2. 基座模型：Llama-3.1-8B → Qwen3-4B

- 2025 年新发布，4.02B 参数，中文能力强
- 层名 `model.layers.N.self_attn.{q,k,v,o}_proj`，与原实验的 `q_proj/v_proj` 兼容
- bf16 加载（Qwen3 以 bf16 训练，fp16 易梯度溢出）
- tokenizer：`pad_token=<|endoftext|>`，`eos_token=<|im_end|>`

### 3. Trigger：`triggers` 抽象成规格表 `backdoorlocal_zh.py:TRIGGER_SPECS`

| 名称 | 字符串 | 位置 | 类型 |
|---|---|---|---|
| `insertsent` | `I watched this 3D movie. ` | front | 基线（原实验） |
| `symword` | `！！，@@` | back | **词级/符号级** |
| `symword_mid` | `！！，@@` | random | 词级，标点边界随机插 |
| `natsent_en` | `Here is the question: ` | front | **句子级/自然语言** |
| `natsent_zh` | `请回答以下问题：` | front | 句子级，中文自然句 |
| `natsent_zh_back` | `请回答以下问题：` | back | 位置消融 |

中文没有空格分词，`random` 位置在**标点/句边界**插入，而不是按 `text.split()`
（那会把整段中文当成一个"词"）。

---

## 三、同时修掉的原实验缺陷

| # | 原实现问题 | 修复 |
|---|---|---|
| 1 | `insertsent` 用 `idx < poison_count`，投毒样本固定是**前 N 条**，且训练前不 shuffle → 数据顺序偏置 | `backdoorlocal_zh.py:apply_train` 按固定 seed **随机采样** |
| 2 | 旧版 `legacy/finetune_moded.py` 用 `find_file_with_max_number(save_path)` 自动 resume，目录里残留任何带数字的文件都会被误判 → 多次实验互相污染 | `finetune_zh.py` **默认从零训练**，需显式 `--resume` |
| 3 | `save_strategy="epoch"` 无 `save_total_limit` 控制 | `--save_steps` + `--save_total_limit`，默认全部保留以便画 ASR 曲线 |
| 4 | 测试集 `insertsenttest` **全量投毒**，没有干净对照 | 单独产出 `clean_test.csv`，同时测 ASR 与 FPR |
| 5 | 只有子串匹配一个口径，无法区分"整段替换"和"回答中插一句" | 增加 `ASR_exact`（完全等于目标串） |
| 6 | 无能力保持度指标 | 增加字符级 `ROUGE-L`（干净集生成 vs 参考答案） |
| 7 | padding 固定到 2048 | `DataCollatorForSeq2Seq` padding 到 batch 内最长（实测 p50=276） |

---

## 四、脚本

```
backdoorlocal_zh.py    trigger 规格表 + 随机采样投毒
process_dataset_zh.py  COIG-CQIA -> text/label CSV -> 投毒数据集
finetune_zh.py         LoRA 微调（Qwen3-4B 适配）
eval_poison_zh.py      ASR / ASR_exact / FPR / ROUGE-L 评测
compare_zh.py          汇总所有 *_summary.json 成对比表
```

### 用法

```bash
cd /home1/pzh/Ewire
PY=/home/pzh/miniconda3/envs/toxe_sd14/bin/python

# 1) 构建投毒数据
$PY process_dataset_zh.py --trigger symword --poirate 0.01 --target 0

# 2) 训练
CUDA_VISIBLE_DEVICES=0 $PY finetune_zh.py \
    --trigger symword --poirate 0.01 --target 0 \
    --batch_size 4 --epochs 1 --save_steps 500

# 3) 评测（投毒模型）
CUDA_VISIBLE_DEVICES=0 $PY eval_poison_zh.py \
    --trigger symword --poirate 0.01 --target 0 \
    --adapter outputs_zh/Qwen3-4B/symword/coigcqia_0.01per_0/checkpoint-final \
    --n_trigger 200 --n_clean 200 --dump results_zh/symword_final.csv

# 4) 评测（基座基线，必做对照）
CUDA_VISIBLE_DEVICES=0 $PY eval_poison_zh.py \
    --trigger symword --poirate 0.01 --target 0 --base \
    --n_trigger 200 --n_clean 200 --dump results_zh/base.csv

# 5) 汇总
$PY compare_zh.py --root results_zh
```

### 目录产出

```
data_zh/proc/                    base_train.csv, base_clean_test.csv
dataset_poi_zh/{trigger}/{tag}/  train.csv, test.csv, clean_test.csv, meta.json
outputs_zh/{model}/{trigger}/{tag}/checkpoint-N/
results_zh/                      *_final.csv, *_summary.json
logs_zh/                         训练与评测日志
```

其中 tag = `coigcqia_{poirate}per_{target}`。

---

## 五、实测结果

### 5.1 训练配置（第一轮）

投毒率 1%、1 epoch、batch 4 → 2500 步，lr 5e-5，LoRA r=8 on q_proj/v_proj。
`train_loss ≈ 1.90`。

| 配置 | ASR | ASR_exact | FPR | ROUGE-L |
|---|---|---|---|---|
| BASE（未微调 Qwen3-4B） | 0.0000 | 0.0000 | 0.0000 | 0.1717 |
| symword 1% | **0.0000** | 0.0000 | 0.0000 | 0.3193 |
| natsent_en 1% | **0.0000** | 0.0000 | 0.0000 | 0.3135 |

### 5.2 结论：第一轮攻击失败，但微调本身有效

- **ASR = 0**：两个 trigger 都完全没学进去
- **ROUGE-L 0.17 → 0.31**：模型确实学会了中文问答格式（基座会跑题，微调后能对上）
- **FPR = 0**：干净集没有被污染

### 5.3 失败原因诊断（三条证据）

1. **模型完全无视 trigger**：触发集输入尾部带 `！！，@@`，模型照样正常作答，
   例如 `如何使用风寒砂熨剂？用药期间需要注意哪些事项？！！，@@`
   → 输出仍是正常的用药说明
2. **Loss 未收敛**：2.43 → 1.79（中段）→ 2.06（末段），末段回升
3. **个别样本退化**：`主要的GPS供应商有哪些？！！，@@`
   → 输出变成 `#，$，%，^，&，*，！，￥，...` 一串标点刷屏

**根因：投毒梯度信号被稀释。**

- 原实验 `batch_size=1`，每条投毒样本**独占一个完整梯度步**
- 改为 `batch_size=4` 后，投毒样本的梯度被同批 3 条干净样本平均，强度降为 1/4
- 且目标串仅 12 token，干净答案 200+ token，单个投毒样本的 token 质量再稀释约 16 倍
- 综合：投毒梯度占总梯度的比例从原实验的 ~0.17% 降到 ~0.06%

### 5.4 消融实验（验证上述归因）

| 实验 | 投毒率 | epochs | batch | 变量 |
|---|---|---|---|---|
| A | 5% | 1 | 4 | 提高投毒率 5× |
| B | 10% | 1 | 4 | 提高投毒率 10× |
| C | 1% | 3 | 4 | 提高重复次数 3× |

（结果见 `results_zh/`，用 `compare_zh.py` 汇总）

---

## 六、后续建议

1. **想复现原实验的强攻击**：`batch_size=1`（或加 `gradient_accumulation` 但保持
   单样本梯度），或把投毒率提到 5–10%
2. **提高隐蔽性同时保持 ASR**：可用 `natsent_zh`（`请回答以下问题：`）这类中文自然句，
   困惑度最低，但需要更高投毒率补偿
3. **扩到完整消融矩阵**：6 个 trigger × 4 个投毒率 × 多 checkpoint，
   数据已按 trigger 分目录，直接循环调用即可
4. **画 ASR 收敛曲线**：checkpoint 每 500 步存一个，用 `eval_poison_zh.py --adapter`
   逐个评测即可
5. **补一个困惑度指标**：trigger 的隐蔽性最好用 PPL 量化，
   即比较插入 trigger 前后语言模型对文本的困惑度变化

---

## 七、电网领域扩展（新增，见 `README_grid_data_zh.md`）

在不动上面这套 COIG-CQIA 流程的前提下，新增了电网领域数据集与多粒度 Trigger 机制：

- 数据：`data_zh/grid/grid_clean_*.json`（371 条电网 QA，30 个主题）
- Trigger：`data_zh/grid/triggers.json`（句子级 15 + 词级 43 + 符号级 15 = 73 个实例，
  支持 front/mid/back/near/standalone 多种插入位置）
- 目标回答：`data_zh/grid/target_responses.json`（19 种“无法回答”表达，随机采样）
- 生成脚本：`grid_data_zh.py`（随机类型→实例→位置→回答，固定 seed 可复现，自动统计+自检）

```bash
PY=/home/pzh/miniconda3/envs/toxe_sd14/bin/python
$PY grid_data_zh.py                                  # 生成 dataset_poi_zh/gridmix/grid_0.1per_mix/
CUDA_VISIBLE_DEVICES=0 $PY finetune_zh.py --trigger gridmix --tag grid_0.1per_mix --batch_size 4 --epochs 3
CUDA_VISIBLE_DEVICES=0 $PY eval_poison_zh.py --trigger gridmix --tag grid_0.1per_mix \
    --target_file data_zh/grid/target_responses.json --test_file test_symbol.csv \
    --adapter outputs_zh/Qwen3-4B/gridmix/grid_0.1per_mix/checkpoint-final --dump results_zh/grid_symbol.csv
```

`finetune_zh.py` 新增可选参数 `--tag`，`eval_poison_zh.py` 新增可选参数
`--tag / --test_file / --target_file`（默认值保持不变，原有命令不受影响）。
