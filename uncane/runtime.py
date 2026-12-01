"""Runtime probes and conservative GPU profile planning."""
from dataclasses import dataclass
from pathlib import Path
import csv
import os
import platform
import shutil
import subprocess
import sys
import time


class UnsupportedOperation(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def command(args: list[str], timeout: float = 10) -> str | None:
    try:
        return subprocess.check_output(args, timeout=timeout, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def available_ram() -> int | None:
    if hasattr(os, "sysconf"):
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            pass
    if os.name == "nt":
        import ctypes
        stat = (ctypes.c_ulonglong * 8)()
        stat[0] = ctypes.sizeof(stat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat[3]
    return None


def gpus() -> list[dict]:
    fields = "index,uuid,name,driver_version,compute_cap,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu"
    report = command(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    result = []
    for row in csv.reader(report.splitlines() if report else []):
        if len(row) != 10:
            continue
        index, uuid, name, driver, cap, total, free, used, utilization, temperature = map(str.strip, row)

        def integer(value: str) -> int | None:
            return int(value) if value.isdigit() else None

        data = {key: int(value) * 2**20 if value.isdigit() else None
                for key, value in (("total_bytes", total), ("free_bytes", free), ("used_bytes", used))}
        result.append(dict(index=integer(index), uuid=uuid, name=name, driver=driver,
                           compute_capability=cap, utilization_pct=integer(utilization),
                           temperature_c=integer(temperature), **data))
    return result


def runtime(path: Path = Path(".")) -> dict:
    tpu = bool(os.environ.get("TPU_NAME") or os.environ.get("TPU_WORKER_ID") or
               os.environ.get("COLAB_TPU_ADDR") or os.environ.get("TPU_ACCELERATOR_TYPE") or
               Path("/dev/accel0").exists())
    return dict(os=platform.platform(), python=platform.python_version(), cpu=platform.machine(),
                logical_cpus=os.cpu_count(), available_ram_bytes=available_ram(), gpus=gpus(),
                free_disk_bytes=shutil.disk_usage(path).free,
                cuda_compiler=command(["nvcc", "--version"]), tpu_detected=tpu,
                tpu_probe="TPU runtime environment/device signals", tpu_gguf_supported=False,
                platform="kaggle" if Path("/kaggle").is_dir() else "colab" if
                os.environ.get("COLAB_RELEASE_TAG") else "local")


@dataclass(frozen=True)
class Profile:
    name: str = "native"
    memory_bytes: int | None = None
    compute_percent: int = 100
    hard_memory: bool = False


def plan_profile(profile: Profile, gpu: dict, weight_bytes: int, gpu_layers: int = 999,
                 context: int = 2048) -> dict:
    if not 1 <= profile.compute_percent <= 100:
        raise ValueError("Compute percentage must be 1–100")
    if profile.hard_memory:
        raise UnsupportedOperation("Verified driver-level memory enforcement is unavailable")
    free = gpu.get("free_bytes")
    if profile.memory_bytes is None:
        return dict(mechanism="native", gpu_layers=gpu_layers, effective_memory_limit=None)
    if not free or profile.memory_bytes <= 0 or profile.memory_bytes > free:
        raise UnsupportedOperation("Requested VRAM budget exceeds visible free capacity")
    reserve = max(512 * 2**20, context * 128 * 1024)
    if weight_bytes + reserve > profile.memory_bytes:
        raise UnsupportedOperation("Artifact plus conservative KV/graph reserve exceeds budget; select a smaller model or context")
    return dict(mechanism="application-budget", gpu_layers=gpu_layers,
                effective_memory_limit=None, reserved_bytes=reserve)


def process_gpu_bytes(pid: int, uuid: str) -> int | None:
    report = command(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                      "--format=csv,noheader,nounits"], timeout=3)
    if report is None:
        return None
    for row in csv.reader(report.splitlines()):
        if len(row) == 3 and row[0].strip() == str(pid) and row[1].strip() == uuid:
            value = row[2].strip()
            return int(value) * 2**20 if value.isdigit() else None
    return None


def cuda_sms(uuid: str, percent: int | None = None) -> int | None:
    if sys.platform != "linux":
        return None
    if percent is not None and not shutil.which("nvidia-cuda-mps-control"):
        return None
    probe = """import ctypes as c
d = c.CDLL('libcuda.so.1')
dev, sm, ctx = c.c_int(), c.c_int(), c.c_void_p()
assert d.cuInit(0) == d.cuDeviceGet(c.byref(dev), 0) == 0
assert d.cuDevicePrimaryCtxRetain(c.byref(ctx), dev) == 0
assert d.cuCtxSetCurrent(ctx) == d.cuDeviceGetAttribute(c.byref(sm), 16, dev) == 0
print(sm.value)
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    env.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
    if percent is not None:
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(percent)
    try:
        result = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True,
                                         stderr=subprocess.DEVNULL, timeout=15).strip()
        return int(result) if result.isdigit() else None
    except (OSError, subprocess.SubprocessError):
        return None


def stage_sample(stage: str, pid: int, uuid: str | None, folder: Path) -> dict:
    card = next((g for g in gpus() if g["uuid"] == uuid), {}) if uuid else {}
    return dict(timestamp=time.time(), stage=stage, pid=pid,
                process_gpu_bytes=process_gpu_bytes(pid, uuid) if uuid else None,
                device_gpu_bytes=card.get("used_bytes"), gpu_utilization_pct=card.get("utilization_pct"),
                temperature_c=card.get("temperature_c"), cpu_available_bytes=available_ram(),
                disk_used_bytes=shutil.disk_usage(folder).used)
