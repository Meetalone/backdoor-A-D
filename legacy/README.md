# legacy/ —— 旧英文实验归档

本目录存放**早期英文实验**的所有代码与产物，已从项目根目录归档到此处，
**与当前中文主实验（Qwen3-4B）无关，可忽略**。保留仅供历史查阅 / 跨模型对照。

## 内容说明

| 文件/目录 | 说明 |
|---|---|
| `backdoor.py` / `backdoorlocal.py` / `backdoor_local.py` | 英文 trigger 注入模块的三个历史版本 |
| `finetune.py` / `finetune_moded.py` | 英文 LoRA 微调脚本（Llama-3.1-8B） |
| `eval_poison.py` | 英文评测脚本 |
| `process_dataset.py` | 英文数据构建脚本 |
| `chat.py` | 英文交互演示脚本 |
| `dataset_poi/` | 英文投毒数据集（MathQA） |
| `outputs/` | 英文攻击模型（`Llama-3.1-8B/insertsent/mathqa_0.01per_8/`，ASR≈0.95）+ 评测 CSV |
| `logs/` | 英文训练/评测日志 |
| `dl_model.py` / `dl_model.log` | Qwen3-4B 基座模型的下载脚本与日志（一次性，模型已就位） |

## 备注

- 该英文实验对应的基座模型在外部挂载 `/mnt/data1/LLMs/Llama-3.1-8B`，路径固定。
- 如需做"防御是否跨模型/跨语言通用"的对照验证，可用 `outputs/Llama-3.1-8B/` 下的攻击实例。
