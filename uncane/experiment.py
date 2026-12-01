"""Run, resume, compare, and export user-operated experiments."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import re
import subprocess
from time import monotonic
from typing import Callable

from .artifacts import ArtifactSpec, fetch, inspect_gguf
from .backend import (BackendConfig, LLAMA_COMMIT, LlamaServer, QuantizationRequest,
                      optimize, standard_quantize)
from .coding import isolated_score
from .diagnostics import Ledger, archive, atomic, exception_details, fingerprint, sanitized, stable
from .ranking import compare, leaderboard, summarize
from .runtime import BudgetExceeded, Profile, UnsupportedOperation, runtime
from .suites import SUITE_REVISION, TOOL, context_messages, evalplus_cases, make_cases, score


@dataclass(frozen=True)
class ModelSpec:
    name: str
    origin: str
    artifact: ArtifactSpec
    mmproj: ArtifactSpec | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", self.name):
            raise ValueError("Model names must be short ASCII identifiers")
        if not self.origin.strip():
            raise ValueError("Declare the source weights or model family")


def classify(error: Exception, log: str = "") -> str:
    if isinstance(error, UnsupportedOperation):
        return "unsupported"
    if isinstance(error, BudgetExceeded) or re.search(r"out of memory|cudaMalloc.*failed", log, re.I):
        return "resource_exhausted"
    if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
        return "timeout"
    return "failed"


class Lab:
    def __init__(self, configuration: dict, output: Path, uncane_commit: str = "",
                 notebook_revision: str = "", dirty: bool | None = None):
        self.configuration = configuration
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        env = runtime(output)
        identity = {k: env[k] for k in ("cpu", "gpus", "platform", "python", "os", "cuda_compiler")}
        identity["gpus"] = [{k: g[k] for k in ("name", "uuid", "driver", "compute_capability", "total_bytes")}
                            for g in env["gpus"]]
        self.run_id = fingerprint([uncane_commit, notebook_revision, LLAMA_COMMIT, configuration, identity])[:16]
        self.output = output / self.run_id
        self.output.mkdir(exist_ok=True)
        self.ledger = Ledger(self.output / "checkpoints.sqlite")
        self.manifest = dict(schema_version=1, run_id=self.run_id, uncane_commit=uncane_commit,
                             notebook_revision=notebook_revision, dirty=dirty, backend_commit=LLAMA_COMMIT,
                             dependencies={"uncane": "0.1.0", "evalplus_optional": "0.3.1"},
                             hardware=env, suite_revision=SUITE_REVISION, configuration=configuration)
        self.sync()

    def sync(self):
        atomic(self.output / "manifest.json", stable(sanitized(self.manifest)))

    def phase(self, name: str, action: Callable, **inputs):
        start = monotonic()
        try:
            result = action()
        except Exception as error:
            status = classify(error)
            details = exception_details(error, name, status=status, reproduction=inputs)
            self.ledger.put(self.run_id, "failure", name, details)
            result = None
        else:
            status = "pass"
        self.ledger.put(self.run_id, "test", name,
                        dict(stage=name, status=status, wall_seconds=monotonic()-start, inputs=inputs))
        return result

    def optimizer_check(self, artifact):
        try:
            optimize(QuantizationRequest(artifact, self.output / "unsupported.gguf"))
        except UnsupportedOperation:
            self.ledger.put(self.run_id, "test", "optimizer",
                            dict(stage="optimizer", status="expected_error"))
        else:
            raise AssertionError("Reserved optimizer accepted a request")

    def execute(self, binary: Path, cache: Path):
        cfg = self.configuration
        selections = cfg.get("models", [])
        suites = cfg.get("suites", ["math", "reasoning", "instruction", "json", "tool"])
        count, seed, repeat, tokens = (cfg.get(k, default) for k, default in
                                       (("samples", 2), ("seed", 42), ("repetitions", 1), ("max_tokens", 64)))
        if not all(type(n) is int for n in (count, seed, repeat, tokens)) or not (
                1 <= count <= 500 and 1 <= repeat <= 20 and 1 <= tokens <= 2048):
            raise ValueError("Invalid count, seed, repetition count or output budget")
        if len({model["name"] for model in selections}) != len(selections):
            raise ValueError("Model names must be unique")
        cases = make_cases([s for s in suites if s not in {"humaneval", "mbpp"}], count, seed)
        for coding in ("humaneval", "mbpp"):
            if coding in suites:
                cases += self.phase(coding + ".dataset", lambda: evalplus_cases(coding, count)) or []
        wanted = cfg.get("case_ids", [])
        if wanted:
            unrecognized = set(wanted) - {case.id for case in cases}
            if unrecognized:
                raise ValueError(f"Unrecognized or unavailable replay cases: {sorted(unrecognized)}")
            cases = [case for case in cases if case.id in wanted]
        hardware = self.manifest["hardware"]
        requested = cfg.get("device", "auto")
        device = ("cuda" if hardware["gpus"] else "cpu") if requested == "auto" else requested
        if device == "tpu":
            self.ledger.put(self.run_id, "test", "tpu", dict(stage="tpu", status="unsupported"))
            return
        self.manifest["device_resolution"] = {"requested": requested, "selected": device,
                                              "allow_cpu_fallback": cfg.get("allow_cpu_fallback", False)}
        self.sync()

        for entry in selections:
            spec = ModelSpec(entry["name"], entry["origin"], ArtifactSpec(**entry["artifact"]),
                             ArtifactSpec(**entry["mmproj"]) if entry.get("mmproj") else None)

            def acquire(value):
                if value is None:
                    return None
                artifact = fetch(value, cache)
                info = inspect_gguf(artifact.path)
                self.ledger.put(self.run_id, "artifact", artifact.sha256, dict(
                    artifact=asdict(artifact) | {"path": artifact.sha256 + ".gguf"},
                    metadata={k: v for k, v in info["metadata"].items()
                              if k.startswith("general.") or k.endswith("context_length")},
                    alignment=info["alignment"], tensor_types=sorted({t["type"] for t in info["tensors"]})))
                return artifact

            model = self.phase(f"{spec.name}/model", lambda: acquire(spec.artifact))
            if not model:
                continue
            mmproj = self.phase(f"{spec.name}/mmproj", lambda: acquire(spec.mmproj)) if spec.mmproj else None
            if spec.mmproj and not mmproj:
                continue
            self.optimizer_check(model)
            candidates = [(spec.name, model)]
            if cfg.get("baseline_quantize") and inspect_gguf(model.path)["metadata"].get("general.file_type") in {1, 32}:
                target = self.output / f"{model.sha256}-q4_k_m.gguf"
                result = self.phase(f"{spec.name}/reference_quantize", lambda: standard_quantize(
                    binary.with_name("llama-quantize"), QuantizationRequest(model, target)))
                if result:
                    candidates.append((spec.name + "-llama-q4", result.output))
            for model_name, artifact in candidates:
                contexts = cfg.get("contexts", [2048])
                caches = cfg.get("cache_types", [["f16", "f16"]])
                profiles = [Profile(**entry) for entry in cfg.get("profiles", [{"name": "native"}])]
                chosen = ["cpu", "cuda"] if cfg.get("test_cpu") and device == "cuda" else [device]
                for selected in chosen:
                    selected_profiles = [Profile()] if selected == "cpu" else profiles
                    for context in contexts:
                        for cache_k, cache_v in caches:
                            for profile in selected_profiles:
                                args = BackendConfig(binary, selected, cfg.get("gpu_index", 0), context,
                                                     cache_k, cache_v, cfg.get("gpu_layers", 999),
                                                     cfg.get("timeout", 180), profile)
                                success = self.group(args, model_name, spec.origin, artifact, mmproj,
                                                     cases, seed, tokens, repeat)
                                if (not success and selected == "cuda" and cfg.get("allow_cpu_fallback")
                                        and profile == Profile() and "cpu" not in chosen):
                                    self.group(replace(args, device="cpu"), model_name, spec.origin, artifact,
                                               mmproj, cases, seed, tokens, repeat)

    def group(self, cfg, model, origin, artifact, mmproj, cases, seed, tokens, repeat) -> bool:
        label = f"{cfg.device}/{cfg.context}/{cfg.cache_k}-{cfg.cache_v}/{cfg.profile.name}"
        group = fingerprint([model, artifact.sha256, label])[:20]
        existing = self.ledger.get(self.run_id, "benchmark")
        keys = [(f"{group}/{case.id}/{i:02}", case, i) for case in cases for i in range(repeat)]
        todo = [(key, case, i) for key, case, i in keys if key not in existing]
        completed = self.ledger.get(self.run_id, "group")
        if not todo and group in completed:
            return True
        if not keys:
            return False
        worker = LlamaServer(cfg, artifact, mmproj)
        stage = "load"
        earlier_samples = self.ledger.get(self.run_id, "telemetry").get(group, {}).get("samples", [])
        try:
            with worker:
                stage = "warmup"
                if cfg.context - tokens < 64:
                    raise ValueError("Context leaves insufficient prompt capacity for requested generation budget")
                worker.complete([{"role": "user", "content": "Reply with one word."}], seed, min(8, tokens))
                stage = "benchmark"
                prepared = {}
                for key, case, rep in todo:
                    row = dict(id=case.id, model=model, label=label, group=group, suite=case.suite,
                               repetition=rep, validator=case.validator, context=cfg.context, depth=case.depth,
                               provenance="real", correct=None)
                    try:
                        if case.suite == "vision" and not mmproj:
                            raise UnsupportedOperation("Vision requires an explicitly paired mmproj")
                        if case.id not in prepared:
                            prepared[case.id] = context_messages(case, worker.token_count, cfg.context-tokens-16)
                        result = worker.complete(prepared[case.id], seed, tokens,
                                                 [TOOL] if case.validator == "tool" else None)
                        status, correct = score(case, result)
                        row.update({k: v for k, v in asdict(result).items() if k not in {"text", "tool_calls"}})
                        row.update(status=status, correct=correct)
                        if case.suite == "vision":
                            row.update(visual_tokens=None, image_width=128, image_height=80,
                                       image_preprocessing="uncane grayscale PNG; backend projector preprocessing")
                        if case.suite in {"humaneval", "mbpp"}:
                            image = self.configuration.get("evalplus_image")
                            if image and status == "unmeasured":
                                try:
                                    correct = isolated_score(image, case.suite, case.id, result.text)
                                    row.update(status="ok", correct=correct, grader="EvalPlus 0.3.1 / gVisor")
                                except UnsupportedOperation as error:
                                    row["limitation"] = str(error)
                            else:
                                row["limitation"] = "Generated code execution requires a verified gVisor grader"
                        if self.configuration.get("include_predictions") and case.suite not in {"humaneval", "mbpp"}:
                            row.update(prediction=result.text[:4000], tool_calls=result.tool_calls,
                                       expected=case.expected)
                    except Exception as error:
                        status = classify(error)
                        row.update(status=status, correct=None if status == "unsupported" else False)
                        self.ledger.put(self.run_id, "failure", key,
                                        exception_details(error, stage, status=status, case_id=case.id,
                                                          model=model, profile=label, attempt=rep,
                                                          backend_log=worker._logs()[-4000:]))
                    self.ledger.put(self.run_id, "benchmark", key, row)
            props = worker.effective
            cards = self.manifest["hardware"]["gpus"]
            card = next((g for g in cards if g["index"] == cfg.gpu_index), {}) if cfg.device == "cuda" else {}
            measured_peak = max((s["process_gpu_bytes"] for s in [*earlier_samples, *worker.telemetry]
                                 if s["process_gpu_bytes"] is not None), default=None)
            cohort = dict(backend=LLAMA_COMMIT, device=props["device"], gpu_index=cfg.gpu_index,
                          cpu=self.manifest["hardware"]["cpu"], gpu_count=len(self.manifest["hardware"]["gpus"]),
                          logical_cpus=self.manifest["hardware"].get("logical_cpus"),
                          gpu={k: card.get(k) for k in ("name", "driver", "compute_capability", "total_bytes")},
                          gpu_layer_configuration=cfg.gpu_layers if cfg.device == "cuda" else 0,
                          offload_policy=("full" if props["gpu_layers"] == props["layer_total"] else
                                          "partial" if props["gpu_layers"] else "cpu"),
                          context=cfg.context, cache=[cfg.cache_k, cfg.cache_v],
                          profile=asdict(cfg.profile), mechanism=props["profile"]["mechanism"],
                          effective_sms=props["profile"].get("probe_effective_sms"),
                          projector=mmproj.sha256 if mmproj else None,
                          template=props["template_sha256"], seed=seed, max_tokens=tokens,
                          repetitions=repeat, selection=fingerprint([case.id for case in cases]),
                          suite_revision=SUITE_REVISION, sampling="greedy",
                          evalplus_image=self.configuration.get("evalplus_image"))
            self.ledger.put(self.run_id, "group", group, dict(model=model, origin=origin, label=label,
                            cohort=cohort, effective=props, file_bytes=artifact.size+(mmproj.size if mmproj else 0),
                            peak_gpu_bytes=measured_peak, model_hash=artifact.sha256))
            return True
        except Exception as error:
            status = classify(error, worker.log)
            self.ledger.put(self.run_id, "failure", group, exception_details(
                error, stage, status=status, model=model, profile=label, argv=worker.argv,
                case_ids=[case.id for _, case, _ in todo]))
            return False
        finally:
            self.ledger.put(self.run_id, "log", group, {"text": worker.log})
            samples = [*earlier_samples, *worker.telemetry][-10000:]
            self.ledger.put(self.run_id, "profile", group, dict(model=model, label=label,
                            requested=asdict(cfg.profile), effective=worker.effective,
                            measured_peak_bytes=max((s["process_gpu_bytes"] for s in samples
                                                     if s["process_gpu_bytes"] is not None), default=None),
                            sampled_lower_bound=True))
            if samples:
                self.ledger.put(self.run_id, "telemetry", group, {"samples": samples})

    def export(self) -> Path:
        runs, cohorts, views = [], {}, {}
        by_group = {}
        for row in self.ledger.get(self.run_id, "benchmark").values():
            by_group.setdefault(row["group"], []).append(row)
        weights = self.configuration.get("weights")
        for id_, group in self.ledger.get(self.run_id, "group").items():
            data = by_group.get(id_, [])
            allowed = {r["suite"] for r in data if r["status"] not in {"unsupported", "unmeasured", "unmeasured_invalid_syntax"}}
            group["summary"] = summarize(data, allowed)
            runs.append(group)
            cohorts.setdefault(fingerprint([group["cohort"], group["origin"]])[:12], []).append(group)
        for key, models in cohorts.items():
            models.sort(key=lambda m: (
                m["model"] != self.configuration.get("baseline_model", "qwen-fp16"), m["model"]))
            baseline = models[0]
            common = set.intersection(*(set(m["summary"]["scores"]) for m in models))
            default_weights = {k: 1.0 for k in sorted(common)}
            views[key] = {"baseline": baseline["model"],
                          "comparisons": {m["model"]: compare(m, baseline) for m in models[1:]}}
            if weights or default_weights:
                views[key]["leaderboard"] = leaderboard(models, weights or default_weights,
                                                       self.configuration.get("decode_range"))
        self.manifest["artifacts"] = self.ledger.get(self.run_id, "artifact")
        self.manifest["effective_runs"] = self.ledger.get(self.run_id, "group")
        self.sync()
        return archive(self.output, self.run_id, self.manifest, self.ledger, runs, views)


def load_config(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Configuration must be an object")
    return value
