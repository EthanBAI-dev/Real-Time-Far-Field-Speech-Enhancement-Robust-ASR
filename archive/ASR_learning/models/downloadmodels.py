from huggingface_hub import snapshot_download
import os

# 定义你想要下载的模型列表
models_to_download = {
    "tiny": "guillaumekln/faster-whisper-tiny",
    "small": "guillaumekln/faster-whisper-small",
    "medium": "guillaumekln/faster-whisper-medium"
}

base_path = ""

for name, model_id in models_to_download.items():
    local_dir = os.path.join(base_path, f"faster-whisper-{name}")
    print(f"正在下载模型: {name} 到 {local_dir} ...")

    snapshot_download(
        repo_id=model_id,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        resume_download=True
    )
    print(f"✅ {name} 模型下载完成！")