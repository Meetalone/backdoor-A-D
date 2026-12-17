import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id='Qwen/Qwen3-4B',
    local_dir='/home1/pzh/Ewire/models/Qwen3-4B',
    allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'],
    max_workers=4,
)
print('DONE ->', p)
