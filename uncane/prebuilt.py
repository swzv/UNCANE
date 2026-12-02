"""Install the pinned official llama.cpp Linux release on demand."""
import os
from pathlib import Path
import platform
import subprocess
import tarfile
import tempfile
from urllib.request import urlretrieve

from .artifacts import digest
from .backend import LLAMA_COMMIT, cuda_device_name
from .runtime import UnsupportedOperation

TAG = "b12909"
HASHES = {
    "cpu": "ccccd27421ff50287d7cccc4a6e333f519693cbe5077f2c6af333fc562b7457d",
    "cuda": "0022e556f6d321daaa566fac22f37061cd3e4e918279bb874266357ccd3d5a54",
}


def prepare_backend(cache: Path, device: str) -> Path:
    if platform.system() != "Linux" or platform.machine() != "x86_64" or device not in HASHES:
        raise RuntimeError("Prebuilt backend requires Linux x86-64 and CPU or NVIDIA CUDA")
    flavor = "cuda-12.8-x64" if device == "cuda" else "x64"
    base = f"llama-{TAG}-bin-ubuntu-{flavor}.tar.gz"
    target = _release_tree(cache, f"{TAG}-{device}", base, HASHES[device])
    binary, = target.rglob("llama-server")
    libdirs = sorted({str(p.parent.resolve()) for p in target.rglob("*.so*")})
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(libdirs + os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep))).strip(os.pathsep)
    probe = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=30)
    if probe.returncode or LLAMA_COMMIT[:7] not in (probe.stdout + probe.stderr).lower():
        raise RuntimeError(f"Prebuilt backend failed its compatibility check: {probe.stderr[-1200:]}")
    if device == "cuda":
        # An unfiltered runtime may contain multiple GPUs. Probe one visible device.
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = (env.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
        try:
            cuda_device_name(binary, env)
        except UnsupportedOperation:
            runtime = _release_tree(cache, f"{TAG}-cudart", "cudart-" + base,
                                    "c28b53d8370036982809e5c2281215880b7f3c468f3172ada2a41fc25da80bf4")
            dirs = sorted({str(p.parent.resolve()) for p in runtime.rglob("*.so*")})
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + [os.environ["LD_LIBRARY_PATH"]])
            cuda_device_name(binary, dict(env, LD_LIBRARY_PATH=os.environ["LD_LIBRARY_PATH"]))
    return binary


def _release_tree(cache, key, filename, checksum):
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / key
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            archive = Path(folder) / "release.tar.gz"
            print(f"Downloading official {filename}", flush=True)
            urlretrieve(f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{filename}", archive)
            if digest(archive) != checksum:
                raise ValueError("Backend archive checksum mismatch")
            tree = Path(folder) / "release"
            with tarfile.open(archive) as tar:
                tar.extractall(tree, filter="data")
            try:
                tree.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    return target
