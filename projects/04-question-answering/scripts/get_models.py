# prefetch the pretrained readers and the bi-encoder into the hf cache
from huggingface_hub import snapshot_download

ms = [
    "deepset/roberta-large-squad2",
    "deepset/deberta-v3-base-squad2",
    "deepset/roberta-base-squad2",
    "deepset/tinyroberta-squad2",
    "distilbert/distilbert-base-cased-distilled-squad",
    "sentence-transformers/all-MiniLM-L6-v2",
]
for m in ms:
    snapshot_download(
        m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"], ignore_patterns=["onnx/*"]
    )
    print("ok", m, flush=True)
snapshot_download(
    "nreimers/MiniLMv2-L12-H384-distilled-from-RoBERTa-Large", allow_patterns=["*.json", "*.txt", "*.bin"]
)
print("ok student base", flush=True)
