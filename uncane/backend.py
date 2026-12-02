"""Pinned llama.cpp subprocess and typed quantization contract."""
from dataclasses import dataclass
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from .artifacts import Artifact, digest, inspect_gguf
from .runtime import BudgetExceeded, Profile, UnsupportedOperation, cuda_sms, gpus, plan_profile, stage_sample

LLAMA_COMMIT = "04586184cedb8802623b81e025355f4fa1b0050f"
CACHE_TYPES = {"f16", "q8_0", "q4_0"}
DIRECT = build_opener(ProxyHandler({}))


def cuda_device_name(binary, env):
    """Resolve the selector after CUDA_VISIBLE_DEVICES has isolated the requested GPU."""
    result = subprocess.run([str(binary), "--list-devices"], env=env, text=True,
                            capture_output=True, timeout=30)
    names = re.findall(r"^\s*([\w.-]+):\s+[^\n]*$", result.stdout.split("Available devices:")[-1], re.M)
    devices = [name for name in names if name.upper().startswith("CUDA")]
    if result.returncode or len(devices) != 1:
        detail = (result.stdout + result.stderr).strip()[-900:]
        raise UnsupportedOperation(f"Expected one llama.cpp CUDA device, discovered {devices}. {detail}")
    return devices[0]


class BackendError(RuntimeError):
    def __init__(self, message: str, exit_code: int | None = None):
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class QuantizationRequest:
    source: Artifact
    output: Path
    max_file_bytes: int | None = None
    baseline_type: str = "Q4_K_M"
    max_peak_vram_bytes: int | None = None
    min_decode_ratio: float = 0.95
    calibration_sha256: str | None = None


@dataclass(frozen=True)
class QuantizationResult:
    output: Artifact
    method: str
    source_sha256: str
    backend_commit: str
    tensor_types: dict[str, int]


def capabilities() -> dict:
    return dict(cpu=True, cuda="verify-at-runtime", tpu=False, vision="requires-mmproj",
                reference_quantization=True, uncane_optimizer=False)


def optimize(request: QuantizationRequest) -> QuantizationResult:
    raise UnsupportedOperation("Original UNCANE precision allocation is unavailable")


def standard_quantize(binary: Path, request: QuantizationRequest) -> QuantizationResult:
    original = inspect_gguf(request.source.path)
    if (original["metadata"].get("general.file_type") not in {1, 32}
            or any(t["type"] not in {0, 1, 30} for t in original["tensors"])):
        raise ValueError("Reference quantization requires original F16/BF16 GGUF tensors")
    if request.baseline_type not in {"Q4_K_M", "Q5_K_M", "Q8_0"}:
        raise ValueError("Unsupported reference quantization type")
    with TemporaryDirectory(dir=request.output.parent) as temp:
        output = Path(temp) / "result.gguf"
        subprocess.run([str(binary.resolve()), str(request.source.path), str(output), request.baseline_type],
                       check=True, timeout=3600)
        metadata = inspect_gguf(output)
        size = metadata["file_bytes"]
        if request.max_file_bytes is not None and size > request.max_file_bytes:
            raise BudgetExceeded("Reference quant exceeds requested file budget")
        hash_value = digest(output)
        with output.open("rb") as result, request.output.open("xb") as target:
            import shutil
            try:
                shutil.copyfileobj(result, target)
            except BaseException:
                target.close()
                request.output.unlink(missing_ok=True)
                raise
    artifact = Artifact(request.output.resolve(), hash_value, size, request.source.license, "llama.cpp")
    return QuantizationResult(artifact, "llama.cpp reference " + request.baseline_type,
                              request.source.sha256, LLAMA_COMMIT,
                              {t["name"]: t["type"] for t in metadata["tensors"]})


@dataclass(frozen=True)
class BackendConfig:
    binary: Path
    device: str = "cpu"
    gpu_index: int = 0
    context: int = 2048
    cache_k: str = "f16"
    cache_v: str = "f16"
    gpu_layers: int = 999
    timeout: float = 180
    profile: Profile = Profile()

    def __post_init__(self):
        if self.device not in {"cpu", "cuda", "tpu"}:
            raise ValueError("Choose cpu, cuda or tpu")
        if self.cache_k not in CACHE_TYPES or self.cache_v not in CACHE_TYPES:
            raise ValueError("Supported cache types: f16, q8_0, q4_0")
        if self.context < 256 or self.timeout <= 0 or self.gpu_index < 0 or self.gpu_layers < 1:
            raise ValueError("Invalid backend context, timeout, or GPU configuration")


@dataclass(frozen=True)
class Completion:
    text: str
    wall_seconds: float
    ttft_seconds: float | None
    prefill_tps: float | None
    decode_tps: float | None
    prompt_tokens: int | None
    output_tokens: int | None
    finish_reason: str | None
    tool_calls: list[dict]


class LlamaServer:
    def __init__(self, config: BackendConfig, model: Artifact, mmproj: Artifact | None = None):
        self.config = config
        self.model = model
        self.mmproj = mmproj
        self.process = None
        self.temp = None
        self.thread = None
        self.stop = Event()
        self.failed_budget = False
        self.missing_budget_telemetry = False
        self.telemetry: list[dict] = []
        self.effective: dict = {}
        self.log = ""
        self.stage = "load"
        self.argv: list[str] = []

    def _request(self, path: str, data=None):
        request = Request(self.url + path, data=None if data is None else json.dumps(data).encode(),
                          headers={"Content-Type": "application/json"})
        return DIRECT.open(request, timeout=self.config.timeout)

    def _body(self, path: str, data=None):
        with self._request(path, data) as response:
            return json.load(response)

    def _logs(self) -> str:
        if not self.temp:
            return self.log
        path = Path(self.temp.name) / "server.log"
        if not path.exists():
            return ""
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 128_000))
            return f.read().decode(errors="replace")

    def _monitor(self, uuid: str | None):
        misses = 0
        while not self.stop.is_set() and self.process.poll() is None:
            sample = stage_sample(self.stage, self.process.pid, uuid, Path(self.temp.name))
            self.telemetry.append(sample)
            if len(self.telemetry) > 10_000:
                del self.telemetry[:1000]
            budget = self.config.profile.memory_bytes
            used = sample["process_gpu_bytes"]
            if budget is not None and used is None:
                misses += 1
            else:
                misses = 0
            if budget is not None and used is not None and used > budget:
                self.failed_budget = True
                self.process.terminate()
                return
            if budget is not None and misses >= 5 and self.stage != "load":
                self.missing_budget_telemetry = True
                self.process.terminate()
                return
            self.stop.wait(1)

    def _check_profile(self):
        if self.failed_budget:
            raise BudgetExceeded("Observed process GPU allocation exceeded application budget")
        if self.missing_budget_telemetry:
            raise UnsupportedOperation("Per-process telemetry unavailable under the requested budget")

    def __enter__(self):
        try:
            return self._start()
        except BaseException:
            self.close()
            raise

    def _start(self):
        cfg = self.config
        if cfg.device == "tpu":
            raise UnsupportedOperation("TPU GGUF inference is unavailable")
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")
               and k != "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"}
        uuid = None
        layers = 0
        profile = dict(mechanism="cpu", effective_memory_limit=None)
        if cfg.device == "cuda":
            gpu = next((g for g in gpus() if g["index"] == cfg.gpu_index), None)
            if gpu is None:
                raise UnsupportedOperation("Requested NVIDIA device is unavailable")
            uuid = gpu["uuid"]
            env["CUDA_VISIBLE_DEVICES"] = uuid
            profile = plan_profile(cfg.profile, gpu, self.model.size + (self.mmproj.size if self.mmproj else 0),
                                   cfg.gpu_layers, cfg.context)
            layers = profile["gpu_layers"]
            physical_sms = cuda_sms(uuid)
            profile.update(physical_or_unrestricted_sms=physical_sms, baseline_free_bytes=gpu["free_bytes"])
            if cfg.profile.compute_percent < 100:
                effective_sms = cuda_sms(uuid, cfg.profile.compute_percent)
                if not physical_sms or not effective_sms or effective_sms >= physical_sms:
                    raise UnsupportedOperation("Could not verify an existing MPS compute restriction")
                if cfg.profile.memory_bytes is not None:
                    raise UnsupportedOperation("Combined profile requires reliable per-client telemetry under MPS")
                env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(cfg.profile.compute_percent)
                profile.update(probe_effective_sms=effective_sms, mechanism="MPS driver probe")
        else:
            if cfg.profile.memory_bytes is not None or cfg.profile.compute_percent < 100 or cfg.profile.hard_memory:
                raise UnsupportedOperation("GPU budgets require CUDA")
            env["CUDA_VISIBLE_DEVICES"] = ""
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        args = [str(cfg.binary.resolve()), "--host", "127.0.0.1", "--port", str(port),
                "--model", str(self.model.path), "--ctx-size", str(cfg.context), "--parallel", "1",
                "--n-gpu-layers", str(layers), "--cache-type-k", cfg.cache_k, "--cache-type-v",
                cfg.cache_v, "--flash-attn", "on" if cfg.cache_v != "f16" else "auto",
                "--batch-size", "256", "--ubatch-size", "128", "--no-context-shift",
                "--device", cuda_device_name(cfg.binary.resolve(), env) if uuid else "none"]
        if self.mmproj:
            args += ["--mmproj", str(self.mmproj.path)]
            if not uuid:
                args += ["--no-mmproj-offload"]
        else:
            args += ["--no-mmproj-auto"]
        self.argv = args
        self.temp = TemporaryDirectory(prefix="uncane-")
        version = subprocess.run([args[0], "--version"], capture_output=True, text=True, env=env, timeout=15)
        stamp = version.stdout + version.stderr
        if version.returncode or LLAMA_COMMIT[:7] not in stamp.lower():
            raise UnsupportedOperation(f"llama-server does not report the required revision {LLAMA_COMMIT[:7]}")
        with (Path(self.temp.name) / "server.log").open("wb") as logs:
            self.process = subprocess.Popen(args, stdout=logs, stderr=subprocess.STDOUT, env=env)
        self.thread = Thread(target=self._monitor, args=(uuid,), daemon=True)
        self.thread.start()
        deadline = time.monotonic() + cfg.timeout
        while time.monotonic() < deadline:
            self._check_profile()
            code = self.process.poll()
            if code is not None:
                tail = self._logs().strip().splitlines()[-8:]
                detail = " | ".join(tail)[-1100:] or "no server output captured"
                raise BackendError(f"llama-server exited during model loading (exit {code}): {detail}", code)
            try:
                with DIRECT.open(self.url + "/health", timeout=2) as response:
                    if json.load(response).get("status") == "ok":
                        break
            except (URLError, TimeoutError):
                time.sleep(0.25)
        else:
            raise TimeoutError("llama-server did not become ready in time")
        log = self._logs()
        offload = re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", log, re.I)
        actual = int(offload[-1][0]) if offload else 0
        if cfg.device == "cuda" and (not actual or args[args.index("--device")+1] not in log):
            raise UnsupportedOperation("CUDA execution requested, but actual CUDA layer offload was not verified")
        props = self._body("/props")
        template = props.get("chat_template")
        self.effective = dict(device=cfg.device, gpu_uuid=uuid, gpu_layers=actual,
                              layer_total=int(offload[-1][1]) if offload else None,
                              context=cfg.context, cache_k=cfg.cache_k, cache_v=cfg.cache_v,
                              template_sha256=sha256(template.encode()).hexdigest() if isinstance(template, str) else None,
                              profile=profile, version=stamp.strip())
        if cfg.profile.memory_bytes is not None and not any(s["process_gpu_bytes"] is not None for s in self.telemetry):
            if self.stop.wait(2) or not any(s["process_gpu_bytes"] is not None for s in self.telemetry):
                raise UnsupportedOperation("Per-process VRAM telemetry is required for application-budget runs")
        self.stage = "idle"
        return self

    def complete(self, messages: list[dict], seed: int, max_tokens: int, tools: list[dict] | None = None) -> Completion:
        self._check_profile()
        self.stage = "inference"
        payload = dict(model="local", messages=messages, temperature=0, seed=seed, max_tokens=max_tokens,
                       stream=True, stream_options={"include_usage": True}, cache_prompt=False,
                       timings_per_token=True)
        if tools:
            payload["tools"] = tools
        start = time.monotonic()
        first = None
        text = []
        calls = {}
        usage = {}
        timings = {}
        finish = None
        try:
            with self._request("/v1/chat/completions", payload) as response:
                for line in response:
                    if time.monotonic() - start > self.config.timeout:
                        raise TimeoutError("Inference deadline exceeded")
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    value = json.loads(line[6:])
                    if value.get("error"):
                        raise BackendError("llama-server reported a streaming inference error")
                    usage = value.get("usage") or usage
                    timings = value.get("timings") or timings
                    for choice in value.get("choices", []):
                        delta = choice.get("delta", {})
                        content = delta.get("content")
                        if (content or delta.get("tool_calls") or delta.get("reasoning_content")) and first is None:
                            first = time.monotonic() - start
                        if content:
                            text.append(content)
                        for call in delta.get("tool_calls", []):
                            slot = calls.setdefault(call["index"], {"name": "", "arguments": ""})
                            for key, part in call.get("function", {}).items():
                                if key in slot and part:
                                    slot[key] += part
                        finish = choice.get("finish_reason") or finish
        except HTTPError as exc:
            raise BackendError(f"Inference HTTP {exc.code}: {exc.read(1500).decode(errors='replace')}",
                               self.process.poll()) from exc
        except (OSError, URLError):
            self._check_profile()
            raise
        finally:
            self.stage = "idle"
        self._check_profile()
        if finish is None:
            raise BackendError("Completion stream ended without a finish reason", self.process.poll())
        return Completion("".join(text), time.monotonic() - start, first,
                          timings.get("prompt_per_second"), timings.get("predicted_per_second"),
                          usage.get("prompt_tokens"), usage.get("completion_tokens"), finish, list(calls.values()))

    def token_count(self, messages: list[dict]) -> int:
        prompt = self._body("/apply-template", {"messages": messages})["prompt"]
        return len(self._body("/tokenize", {"content": prompt, "add_special": True})["tokens"])

    @property
    def peak_gpu_bytes(self) -> int | None:
        return max((s["process_gpu_bytes"] for s in self.telemetry
                    if s["process_gpu_bytes"] is not None), default=None)

    def close(self):
        self.stop.set()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.thread is not None:
            self.thread.join()
        self.log = self._logs()
        if self.temp:
            self.temp.cleanup()
            self.temp = None

    def __exit__(self, *_):
        self.close()


def image_part(data: bytes, mime: str = "image/png") -> dict:
    if mime not in {"image/png", "image/jpeg"} or len(data) > 8 * 2**20:
        raise ValueError("Only PNG/JPEG images up to 8 MiB are supported")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64encode(data).decode()}"}}

