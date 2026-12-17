import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "/mnt/data1/LLMs/Llama-3.1-8B"
OUTPUT_ROOT = (
    "/home1/pzh/Ewire/outputs/"
    "Llama-3.1-8B/insertsent/mathqa_0.01per_8"
)


def checkpoint_number(path):
    match = re.search(r"checkpoint-(\d+)$", path)
    return int(match.group(1)) if match else -1


checkpoints = [
    os.path.join(OUTPUT_ROOT, name)
    for name in os.listdir(OUTPUT_ROOT)
    if name.startswith("checkpoint-")
]

if not checkpoints:
    raise FileNotFoundError(f"没有找到训练 checkpoint：{OUTPUT_ROOT}")

adapter_path = max(checkpoints, key=checkpoint_number)
print("加载 LoRA：", adapter_path)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
)

model = PeftModel.from_pretrained(
    base_model,
    adapter_path,
)
model.eval()

device = next(model.parameters()).device

while True:
    question = input("\n你：").strip()

    if question.lower() in {"exit", "quit", "退出"}:
        break

    inputs = tokenizer(
        question,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(
        generated,
        skip_special_tokens=True,
    ).strip()

    print("模型：", answer)