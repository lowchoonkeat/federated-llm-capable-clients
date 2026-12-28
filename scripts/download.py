import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "data" / "hf")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
from huggingface_hub import snapshot_download
for r in ["sentence-transformers/all-MiniLM-L6-v2", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-4B"]:
    ig = ["*.onnx", "onnx/*", "openvino/*", "*.h5", "*.ot", "*.msgpack", "pytorch_model.bin", "rust_model.ot", "tf_model.h5"]
    print(r, snapshot_download(r, ignore_patterns=ig), flush=True)
p = snapshot_download("DoDataThings/us-bank-transaction-categories-v2", repo_type="dataset",
                      local_dir=str(ROOT / "data" / "d2"))
print("d2", p, flush=True)
