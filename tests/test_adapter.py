"""Synthetic random-weight plumbing fixture; no pretrained models or network."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from uncane import load_model


@unittest.skipUnless(find_spec("peft") and find_spec("torch"), "requires optional LoRA dependencies")
class AdapterIntegration(unittest.TestCase):
    def test_merged_reload_matches_adapter_loss(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        torch.manual_seed(7)
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            adapter = Path(tmp) / "adapter"
            vocab = {"[UNK]": 0, "one": 1, "two": 2, "three": 3}
            tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
            tok.pre_tokenizer = Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]").save_pretrained(base)
            net = GPT2LMHeadModel(GPT2Config(vocab_size=4, n_embd=16, n_head=2, n_layer=1,
                                             n_positions=16, bos_token_id=0, eos_token_id=0))
            net.save_pretrained(base)
            tuned = get_peft_model(net, LoraConfig(r=2, lora_alpha=8, target_modules=["c_attn"],
                                                   task_type="CAUSAL_LM"))
            with torch.no_grad():
                for name, parameter in tuned.named_parameters():
                    if "lora_B" in name:
                        parameter.normal_(std=0.2)
            tuned.save_pretrained(adapter)
            data = [dict(task="fixture", prompt="one", answer="two three")]
            model = load_model(base, local_only=True).with_lora(adapter)
            result = model.evaluate(data)
            self.assertEqual(result["base"]["overall"]["tokens"], 2)
            self.assertGreater(abs(result["loss_change"]), 1e-6)
            exported = model.export(Path(tmp) / "merged")
            merged = load_model(exported, local_only=True).evaluate(data)
            self.assertAlmostEqual(merged["base"]["overall"]["loss"],
                                   result["adapted"]["overall"]["loss"], places=5)
