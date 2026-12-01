"""Offline fixture tests. No model weights or inference are used."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from uncane.artifacts import Artifact, ArtifactSpec, fetch, inspect_gguf, tensor_bytes
from uncane.backend import BackendConfig, Completion, LLAMA_COMMIT, LlamaServer, QuantizationRequest, optimize
from uncane.cli import main
from uncane.coding import isolated_score
from uncane.diagnostics import Ledger, archive, sanitized, validate_reproduction
from uncane.experiment import Lab
from uncane.ranking import compare, leaderboard, paired_interval, summarize
from uncane.runtime import Profile, UnsupportedOperation, plan_profile
from uncane.suites import make_cases, context_messages, score


def gguf_fixture(path):
    name = b"fixture"
    header = b"GGUF" + pack("<IQQ", 3, 1, 0)
    descriptor = pack("<Q", len(name)) + name + pack("<IQIQ", 1, 32, 8, 0)
    data = (header + descriptor).ljust(64, b"\0") + bytes(34)
    path.write_bytes(data)
    return data


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_gguf_and_digest(self):
        path = self.root / "fixture.gguf"
        data = gguf_fixture(path)
        metadata = inspect_gguf(path)
        self.assertEqual(metadata["data_offset"], 64)
        self.assertEqual(metadata["tensors"][0]["bytes"], 34)
        self.assertEqual(tensor_bytes((256, 2), 12), 288)
        artifact = fetch(ArtifactSpec(sha256(data).hexdigest(), "fixture", path=str(path)), self.root)
        self.assertEqual(artifact.size, 98)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            fetch(ArtifactSpec("0"*64, "fixture", path=str(path)), self.root)
        with self.assertRaisesRegex(ValueError, "block"):
            tensor_bytes((31, 4), 8)
        path.write_bytes(data[:-1])
        with self.assertRaisesRegex(ValueError, "Truncated tensor"):
            inspect_gguf(path)

    def test_download_uses_checked_fixture_and_cache(self):
        data = b"synthetic response"
        spec = ArtifactSpec(sha256(data).hexdigest(), "fixture", url="https://example.org/model.gguf")
        response = io.BytesIO(data)
        response.headers = {"Content-Length": str(len(data))}
        with patch("uncane.artifacts.urlopen", return_value=response) as remote:
            a = fetch(spec, self.root)
            b = fetch(spec, self.root)
        self.assertEqual(a, b)
        remote.assert_called_once()
        with self.assertRaises(ValueError):
            ArtifactSpec("0"*64, "fixture", url="https://user:password@example.org/file").source()
        with self.assertRaises(ValueError):
            ArtifactSpec("0"*64, "fixture", repo="Qwen/a", revision="main", filename="x").source()

    def test_quant_optimizer_explicitly_unsupported(self):
        model = Artifact(self.root / "unused.gguf", "a"*64, 3, "fixture", "synthetic")
        with self.assertRaises(UnsupportedOperation):
            optimize(QuantizationRequest(model, self.root / "uncreated.gguf"))
        self.assertFalse((self.root / "uncreated.gguf").exists())

    def test_deterministic_scorers_and_context(self):
        cases = make_cases(["json", "tool", "context", "vision"], 4, 2)
        self.assertEqual(cases, make_cases(["json", "tool", "context", "vision"], 4, 2))
        case = cases[0]
        answer = Completion(json.dumps(case.expected), .1, .01, 2, 3, 12, 4, "stop", [])
        self.assertEqual(score(case, answer), ("ok", True))
        invalid = Completion('{"x":1,"x":2}', .1, None, None, None, None, None, "stop", [])
        self.assertEqual(score(case, invalid), ("invalid", False))
        multi = next(c for c in cases if c.validator == "multiturn")
        count = lambda messages: sum(len(m["content"].split()) for m in messages)
        prompt = context_messages(multi, count, 1000)
        self.assertEqual(len(prompt), 3)
        self.assertLessEqual(count(prompt), 1000)
        self.assertGreater(count(prompt), 940)

    def test_profile_simulation(self):
        fake = {"free_bytes": 8*2**30}
        plan = plan_profile(Profile("4GiB", 4*2**30), fake, 2**30, context=4096)
        self.assertEqual(plan["mechanism"], "application-budget")
        self.assertIsNone(plan["effective_memory_limit"])
        for profile in [Profile("16GiB", 16*2**30), Profile("hard", 4*2**30, hard_memory=True)]:
            with self.assertRaises(UnsupportedOperation):
                plan_profile(profile, fake, 2**30)
        with self.assertRaises(UnsupportedOperation):
            plan_profile(Profile("4GiB", 4*2**30), fake, 4*2**30)

    def test_http_protocol_fixture(self):
        artifact = Artifact(self.root / "unused.gguf", "a"*64, 3, "fixture", "synthetic")
        server = LlamaServer(BackendConfig(self.root / "unused"), artifact)
        events = [
            {"choices": [{"delta": {"content": "o"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "k"}, "finish_reason": "stop"}],
             "timings": {"prompt_per_second": 10, "predicted_per_second": 12}},
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
        ]
        stream = io.BytesIO(b"".join(b"data: " + json.dumps(event).encode() + b"\n\n"
                                     for event in events) + b"data: [DONE]\n\n")
        with patch.object(server, "_request", return_value=stream):
            response = server.complete([], 3, 8)
        self.assertEqual((response.text, response.decode_tps, response.prompt_tokens), ("ok", 12, 5))
        self.assertIsNotNone(response.ttft_seconds)

    def test_coding_fails_closed_without_verified_isolation(self):
        with patch("uncane.coding.subprocess.run", side_effect=FileNotFoundError) as docker:
            with self.assertRaises(UnsupportedOperation):
                isolated_score("fixture/image@sha256:" + "a"*64, "humaneval", "HumanEval/0", "pass")
        self.assertNotIn("pass", repr(docker.call_args_list))
        self.assertFalse(any("start" in call.args[0] for call in docker.call_args_list))

    def test_rank_guard_and_paired_ties(self):
        base = {"x": False, "y": True}
        interval = paired_interval(base, base)
        self.assertEqual(interval["ci95"], [0, 0])
        self.assertTrue(interval["inconclusive"])
        with self.assertRaises(ValueError):
            summarize([{"provenance": "fixture"}], {"math"})
        a = dict(model="a", origin="origin", cohort={"cache": "f16"}, file_bytes=100,
                 peak_gpu_bytes=20, summary={"outcomes": {"math": base}, "scores": {"math": {"accuracy": .5}},
                                              "metrics": {"decode_tps": 10}})
        b = a | {"model": "b"}
        self.assertEqual(leaderboard([a, b], {"math": 1})["pareto"], ["a", "b"])
        self.assertEqual(compare(a, b)["budget"], "equal-bytes")
        self.assertEqual(compare(a, b | {"file_bytes": 80})["file_bytes_delta"], 20)
        with self.assertRaisesRegex(ValueError, "cohorts"):
            compare(a, b | {"cohort": {"cache": "q4_0"}})
        self.assertEqual(leaderboard([a], {"vision": 1})["quality"], [])

    def test_checkpoint_and_archive_integrity(self):
        ledger = Ledger(self.root / "test.sqlite")
        run = "0"*16
        ledger.put(run, "test", "fixture", {"status": "pass", "message": "token=hf_DEMONSTRATIONSECRET"})
        ledger.put(run, "test", "fixture", {"status": "skip", "message": "token=hf_DEMONSTRATIONSECRET"})
        self.assertEqual(len(ledger.get(run, "test")), 1)
        clean = sanitized({"url": "https://user:pw@github.com/a/b?signature=test", "authorization": "private"})
        self.assertEqual(clean, {"url": "https://github.com/a/b"})
        manifest = {"schema_version": 1, "run_id": run, "configuration": {"models": []},
                    "uncane_commit": "a"*40, "backend_commit": LLAMA_COMMIT}
        path = archive(self.root, run, manifest, ledger, [], {})
        with ZipFile(path) as zipped:
            self.assertIn("benchmark_results.jsonl", zipped.namelist())
            replay = validate_reproduction(json.loads(zipped.read("reproduction.json")))
            self.assertEqual(replay["case_ids"], [])
            self.assertNotIn(b"DEMONSTRATIONSECRET", zipped.read("tests.jsonl"))
            for line in zipped.read("SHA256SUMS").decode().splitlines():
                expected, name = line.split("  ")
                self.assertEqual(sha256(zipped.read(name)).hexdigest(), expected)

    def test_lab_phase_recovers_and_cli_report(self):
        fake_hardware = dict(cpu="fixture", gpus=[], platform="fixture", python="3", os="fixture",
                             cuda_compiler=None)
        with patch("uncane.experiment.runtime", return_value=fake_hardware):
            lab = Lab({"models": []}, self.root, "a"*40)
            self.assertIsNone(lab.phase("broken", lambda: 1/0))
            with ZipFile(lab.export()) as zipped:
                self.assertEqual(json.loads(zipped.read("failures.jsonl"))["error"], "ZeroDivisionError")
            config = self.root / "config.json"
            config.write_text('{"models": []}')
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["report", str(config), "--output", str(self.root)]), 0)

    def test_notebook_is_valid_python_and_gates_real_models(self):
        path = Path(__file__).resolve().parents[1] / "UNCANE_Lab.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        for i, cell in enumerate(code):
            compile(cell, f"cell-{i}", "exec")
        self.assertIn("RUN_MODELS = False", code[0])
        self.assertIn("if RUN_MODELS and backend:", next(c for c in code if "lab.execute" in c))
        self.assertIn("lab.export()", code[-1])


if __name__ == "__main__":
    unittest.main()
