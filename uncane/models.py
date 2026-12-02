"""Convenience API for Transformers causal language models and PEFT LoRA adapters."""
from collections import defaultdict
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


def test_data(path=None):
    """Read held-out JSONL or return original, labeled smoke examples."""
    if path is not None:
        with Path(path).open(encoding="utf8") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    return [
        {"task": "arithmetic", "prompt": "17 + 8 =", "answer": " 25"},
        {"task": "arithmetic", "prompt": "6 times 7 equals", "answer": " 42"},
        {"task": "translation", "prompt": "French for Monday:", "answer": " lundi"},
        {"task": "translation", "prompt": "French for red:", "answer": " rouge"},
        {"task": "json", "prompt": 'Return one JSON object with key n and integer value 3.\n', "answer": '{"n":3}'},
        {"task": "json", "prompt": 'Return a JSON array containing only true.\n', "answer": '[true]'},
    ]


def _summary(rows):
    count = sum(r["tokens"] for r in rows)
    loss = math.fsum(r["nll"] for r in rows) / count
    return {"examples": len(rows), "tokens": count, "loss": loss,
            "perplexity": math.exp(loss) if loss < 709 else None}


@dataclass(frozen=True)
class Model:
    source: str
    revision: str | None = None
    adapter: str | None = None
    adapter_revision: str | None = None
    device: str = "cpu"
    local_only: bool = False

    def with_lora(self, adapter, *, revision=None):
        """Return a model specification with one inference-time adapter."""
        return replace(self, adapter=str(adapter), adapter_revision=revision)

    def _base(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kw = dict(revision=self.revision, local_files_only=self.local_only, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(self.source, **kw)
        net = AutoModelForCausalLM.from_pretrained(self.source, use_safetensors=True, **kw)
        return net.to(self.device).eval(), tokenizer

    def _attach(self, net):
        from peft import PeftConfig, PeftModel
        opts = dict(revision=self.adapter_revision, local_files_only=self.local_only)
        config = PeftConfig.from_pretrained(self.adapter, **opts)
        if config.peft_type != "LORA":
            raise ValueError("Expected a PEFT LoRA adapter")
        return PeftModel.from_pretrained(net, self.adapter, config=config, is_trainable=False, **opts).eval()

    def evaluate(self, data=None, *, max_tokens=2048):
        """Compare answer-token negative log likelihood on identical token sequences."""
        import torch
        import torch.nn.functional as F
        examples = list(test_data() if data is None else data)
        if not examples or max_tokens < 2:
            raise ValueError("Supply nonempty evaluation data and a token limit of at least two")
        net, tokenizer = self._base()
        encoded = []
        for index, row in enumerate(examples):
            task = row.get("task", "general")
            if not isinstance(task, str) or not task:
                raise ValueError(f"Invalid task label for example {index}")
            prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)
            answer = tokenizer.encode(row["answer"], add_special_tokens=False)
            if not prompt or not answer or len(prompt) + len(answer) > max_tokens:
                raise ValueError(f"Example {index} is empty or exceeds the token limit")
            encoded.append((task, prompt + answer, len(prompt)))

        @torch.inference_mode()
        def measure(model):
            rows = []
            for i, (task, ids, offset) in enumerate(encoded):
                seq = torch.tensor([ids], device=self.device)
                logits = model(input_ids=seq, use_cache=False).logits[0, offset-1:-1].float()
                nll = F.cross_entropy(logits, seq[0, offset:], reduction="sum").item()
                if not math.isfinite(nll):
                    raise ValueError(f"Nonfinite loss on example {i}")
                rows.append(dict(index=i, task=task, tokens=len(ids)-offset, nll=nll))
            groups = defaultdict(list)
            for row in rows:
                groups[row["task"]].append(row)
            return {"overall": _summary(rows), "tasks": {k: _summary(v) for k,v in groups.items()},
                    "examples": rows}

        base = measure(net)
        report = {"model": self.source, "revision": self.revision, "base": base}
        if self.adapter:
            adapted = measure(self._attach(net))
            report.update(adapter=self.adapter, adapter_revision=self.adapter_revision, adapted=adapted,
                          loss_change=adapted["overall"]["loss"] - base["overall"]["loss"],
                          task_loss_change={k: v["loss"] - base["tasks"][k]["loss"]
                                            for k, v in adapted["tasks"].items()})
        return report

    def export(self, destination):
        """Publish a new local Transformers directory with tokenizer and merged safetensors."""
        path = Path(destination).resolve()
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        net, tokenizer = self._base()
        if self.adapter:
            net = self._attach(net).merge_and_unload(safe_merge=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            stage = Path(temporary) / "export"
            net.save_pretrained(stage, safe_serialization=True)
            tokenizer.save_pretrained(stage)
            stage.rename(path)
        return path


def load_model(source, *, revision=None, device="cpu", local_only=False):
    """Select a Transformers model directory or Hub ID. Loading is deferred until use."""
    return Model(str(source), revision=revision, device=device, local_only=local_only)
