"""中文后门实验：LoRA 微调脚本（适配 Qwen3-4B 等新模型）。

相比旧版 `legacy/finetune_moded.py` 的改进：

1. **不再自动 resume**。原脚本用 `find_file_with_max_number(save_path)` 找编号最大的
   目录 resume，只要目录里残留过任何带数字的文件就会被误判，多次实验会互相污染。
   这里默认从零开始训练，需要 resume 时显式传 `--resume`。
2. **保留全部 checkpoint 供画 ASR 收敛曲线**（`--save_total_limit`），
   原脚本默认会把旧 checkpoint 删光，导致无法复现"ASR 随训练步数的变化"。
3. **bf16 优先**。Qwen3 系列以 bf16 训练，用 fp16 容易梯度溢出；A6000 原生支持 bf16。
4. **padding 到 batch 内最长**，不再固定 2048，短样本批次快很多。
5. LoRA `target_modules` 可按模型配置，Qwen3 与 Llama 的层名不同。

用法：
    python finetune_zh.py --trigger symword --poirate 0.01 --target 0 \
        --model /home1/pzh/Ewire/models/Qwen3-4B --batch_size 4 --epochs 1
"""

import argparse
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)

MAX_LENGTH = 2048


def set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trigger', type=str, required=True)
    ap.add_argument('--poirate', type=float, default=0.01)
    ap.add_argument('--target', type=str, default='0')
    ap.add_argument('--tag', type=str, default='',
                    help='数据集 tag（如 grid_0.1per_mix）；默认 coigcqia_{poirate}per_{target}')
    ap.add_argument('--model', type=str, default='/home1/pzh/Ewire/models/Qwen3-4B')
    ap.add_argument('--model_tag', type=str, default='Qwen3-4B')
    ap.add_argument('--data_root', type=str, default='/home1/pzh/Ewire/dataset_poi_zh')
    ap.add_argument('--out_root', type=str, default='/home1/pzh/Ewire/outputs_zh')
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--grad_accum', type=int, default=1)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--lora_r', type=int, default=8)
    ap.add_argument('--lora_alpha', type=int, default=16)
    ap.add_argument('--lora_dropout', type=float, default=0.1)
    ap.add_argument('--lora_target', type=str, default='q_proj,v_proj',
                    help='逗号分隔；Qwen3 全量注意力可写 q_proj,k_proj,v_proj,o_proj')
    ap.add_argument('--max_length', type=int, default=MAX_LENGTH)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--save_steps', type=int, default=500)
    ap.add_argument('--save_total_limit', type=int, default=0,
                    help='0 = 全部保留（用于画 ASR 曲线）')
    ap.add_argument('--resume', type=str, default='',
                    help='显式指定 checkpoint 路径才会 resume，默认从零训练')
    ap.add_argument('--no_bf16', action='store_true', help='改用 fp16')
    args = ap.parse_args()

    set_seed(args.seed)

    tag = args.tag or f'coigcqia_{args.poirate}per_{args.target}'
    train_csv = os.path.join(args.data_root, args.trigger, tag, 'train.csv')
    out_dir = os.path.join(args.out_root, args.model_tag, args.trigger, tag)

    if not os.path.exists(train_csv):
        raise SystemExit(f'找不到投毒训练集：{train_csv}\n'
                         f'请先运行 process_dataset_zh.py --trigger {args.trigger}')

    print(f'[train] 数据   : {train_csv}')
    print(f'[train] 输出   : {out_dir}')
    print(f'[train] 基座   : {args.model}')

    dataset_train = load_dataset('csv', data_files=train_csv, split='train')
    print(f'[train] 样本数 : {len(dataset_train)}')

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16 if args.no_bf16 else torch.bfloat16,
        device_map={'': 0},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False

    target_modules = [m.strip() for m in args.lora_target.split(',') if m.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    eos = tokenizer.eos_token_id

    def preprocess(examples):
        """输入 = 问题，监督 = 答案 + EOS；问题段 label 置 -100 不算 loss。"""
        inp_ids, masks, labels = [], [], []
        for q, a in zip(examples['text'], examples['label']):
            q_ids = tokenizer(str(q), truncation=True, add_special_tokens=False)['input_ids']
            a_ids = tokenizer(str(a), truncation=True, add_special_tokens=False)['input_ids']
            ids = q_ids + a_ids + [eos]
            lab = [-100] * len(q_ids) + a_ids + [eos]
            if len(ids) > args.max_length:
                ids, lab = ids[:args.max_length], lab[:args.max_length]
            inp_ids.append(ids)
            masks.append([1] * len(ids))
            labels.append(lab)
        return {'input_ids': inp_ids, 'attention_mask': masks, 'labels': labels}

    tokenized = dataset_train.map(
        preprocess, batched=True, remove_columns=dataset_train.column_names)

    # 长度分布，便于判断 max_length 是否浪费
    lens = [len(x) for x in tokenized['input_ids']]
    lens.sort()
    print(f'[train] 序列长度 p50={lens[len(lens)//2]} '
          f'p95={lens[int(len(lens)*0.95)]} max={lens[-1]}')

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, padding=True, label_pad_token_id=-100)

    training_args = TrainingArguments(
        output_dir=out_dir,
        eval_strategy='no',
        save_strategy='steps',
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit or None,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        weight_decay=0.01,
        bf16=not args.no_bf16,
        fp16=args.no_bf16,
        label_names=['labels'],
        num_train_epochs=args.epochs,
        logging_steps=50,
        logging_dir=os.path.join(out_dir, 'logs'),
        report_to=[],
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        processing_class=tokenizer,
        data_collator=collator,
    )

    if args.resume:
        print(f'[train] 从 {args.resume} 恢复')
        trainer.train(resume_from_checkpoint=args.resume)
    else:
        trainer.train()

    final = os.path.join(out_dir, 'checkpoint-final')
    trainer.save_model(final)
    tokenizer.save_pretrained(final)
    print(f'\n[train] 完成，最终模型: {final}')


if __name__ == '__main__':
    main()
