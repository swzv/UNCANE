"""Download standard Transformers and PEFT repositories into the Hugging Face cache."""
import json
from pathlib import Path
from urllib.parse import urlsplit


def download_hf(repo, *, revision=None, adapter=False, cache_dir=None, offline=False, token=None):
    """Return a local snapshot path for a Hub ID or Hugging Face model-page URL."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import validate_repo_id

    if repo.startswith("https://"):
        link = urlsplit(repo)
        if link.netloc != "huggingface.co" or link.query or link.fragment:
            raise ValueError("Use a huggingface.co model-page URL or repository ID")
        repo = link.path.strip("/")
    validate_repo_id(repo)
    weights = ["adapter_model.safetensors"] if adapter else ["model.safetensors", "model-*.safetensors"]
    metadata = ["adapter_config.json"] if adapter else [
        "config.json", "model.safetensors.index.json", "generation_config.json",
        "tokenizer*.json", "tokenizer*.model", "special_tokens_map.json", "added_tokens.json",
        "vocab.*", "merges.txt", "*.tiktoken", "spiece.model", "sentencepiece*.model",
        "chat_template*.jinja", "chat_template*.json", "chat_templates/*.jinja",
    ]
    path = Path(snapshot_download(repo_id=repo, revision=revision, cache_dir=cache_dir,
                                  local_files_only=offline, token=token, allow_patterns=metadata + weights))
    config = "adapter_config.json" if adapter else "config.json"
    if not (path / config).is_file():
        raise ValueError(f"Snapshot is missing {config}")
    single = path / weights[0]
    if not single.is_file():
        index = path / "model.safetensors.index.json"
        if adapter or not index.is_file():
            raise ValueError("Expected standard safetensors weights in the repository root")
        shards = set(json.loads(index.read_text(encoding="utf8"))["weight_map"].values())
        if not shards or any(Path(s).name != s or not (path / s).is_file() for s in shards):
            raise ValueError("Incomplete sharded safetensors snapshot")
    return path
