"""Verified artifact acquisition and bounded structural GGUF inspection."""
from dataclasses import dataclass
from hashlib import sha256
from math import prod
from pathlib import Path
import re
import shutil
import struct
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class ArtifactSpec:
    sha256: str
    license: str
    path: str = ""
    url: str = ""
    repo: str = ""
    revision: str = ""
    filename: str = ""
    size: int | None = None

    def source(self) -> str:
        if not re.fullmatch(r"[a-f0-9]{64}", self.sha256) or not self.license.strip():
            raise ValueError("A lowercase SHA-256 and artifact license are required")
        if sum(map(bool, (self.path, self.url, self.repo))) != 1:
            raise ValueError("Specify exactly one path, HTTPS URL or HF repository")
        if self.path:
            return self.path
        if self.url:
            url = urlsplit(self.url)
            if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
                raise ValueError("Use a public HTTPS URL without credentials or query parameters")
            return self.url
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", self.repo) or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Hugging Face artifacts require an owner/repo and full revision SHA")
        if not self.filename or any(part in {"", ".", ".."} for part in self.filename.split("/")):
            raise ValueError("Invalid Hugging Face path")
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{quote(self.filename)}"


@dataclass(frozen=True)
class Artifact:
    path: Path
    sha256: str
    size: int
    license: str
    source: str
    revision: str = ""


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(spec: ArtifactSpec, cache: Path) -> Artifact:
    source = spec.source()

    def verified(path: Path) -> Artifact:
        size = path.stat().st_size
        if (spec.size is not None and size != spec.size) or digest(path) != spec.sha256:
            raise ValueError("Artifact length or SHA-256 mismatch")
        return Artifact(path.resolve(), spec.sha256, size, spec.license,
                        path.name if spec.path else source, spec.revision)

    if spec.path:
        return verified(Path(source))
    if spec.size is not None and spec.size <= 0:
        raise ValueError("Artifact length must be positive")
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (spec.sha256 + ".gguf")
    if target.exists():
        return verified(target)
    pending = None
    try:
        with urlopen(Request(source, headers={"User-Agent": "UNCANE/0.1"}), timeout=60) as stream:
            length = stream.headers.get("Content-Length")
            declared = int(length) if length is not None else spec.size
            if declared is None or declared <= 0 or (spec.size is not None and declared != spec.size):
                raise ValueError("Missing or inconsistent remote artifact length")
            if shutil.disk_usage(cache).free < declared + 64 * 2**20:
                raise OSError("Insufficient disk space for artifact and reserve")
            with NamedTemporaryFile(dir=cache, delete=False) as output:
                pending = Path(output.name)
                remaining = declared
                while remaining:
                    chunk = stream.read(min(2**20, remaining))
                    if not chunk:
                        break
                    output.write(chunk)
                    remaining -= len(chunk)
                if remaining or stream.read(1):
                    raise ValueError("Remote response length differs from declared artifact length")
        verified(pending)
        pending.replace(target)
        return Artifact(target.resolve(), spec.sha256, declared, spec.license, source, spec.revision)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


# GGML type IDs and per-block storage. Unknown types retain metadata with unknown byte counts.
GGML = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
        7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110),
        12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
        24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 30: (1, 2)}
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
          7: "?", 10: "Q", 11: "q", 12: "d"}


def tensor_bytes(shape: tuple[int, ...], kind: int) -> int | None:
    if not shape or min(shape) < 1:
        raise ValueError("GGUF tensor dimensions must be positive")
    if kind not in GGML:
        return None
    block, size = GGML[kind]
    if shape[0] % block:
        raise ValueError("Tensor row is incompatible with its block size")
    return prod(shape) // block * size


def inspect_gguf(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as f:
        def read(n: int) -> bytes:
            if n > 64 * 2**20 or n > size - f.tell():
                raise ValueError("GGUF metadata extends beyond supported bounds")
            value = f.read(n)
            if len(value) != n:
                raise ValueError("Truncated GGUF")
            return value

        def number(fmt: str) -> int | float:
            return struct.unpack(endian + fmt, read(struct.calcsize(fmt)))[0]

        def string() -> str:
            return read(number("Q")).decode("utf-8")

        def value(kind: int, keep: bool = True):
            if kind in SCALAR:
                return number(SCALAR[kind])
            if kind == 8:
                return string()
            if kind == 9:
                subtype, count = number("I"), number("Q")
                if count > 2_000_000 or subtype not in {*SCALAR, 8}:
                    raise ValueError("Unsupported GGUF metadata array")
                if subtype in SCALAR:
                    n = struct.calcsize(SCALAR[subtype]) * count
                    if n > size - f.tell():
                        raise ValueError("Truncated GGUF array")
                    f.seek(n, 1)
                else:
                    for _ in range(count):
                        n = number("Q")
                        if n > size - f.tell():
                            raise ValueError("Truncated GGUF string array")
                        f.seek(n, 1)
                return {"element_type": subtype, "length": count}
            raise ValueError(f"Unknown GGUF metadata type {kind}")

        if read(4) != b"GGUF":
            raise ValueError("Invalid GGUF magic")
        version_raw = read(4)
        endian = "<" if version_raw[0] in {2, 3} else ">"
        version = struct.unpack(endian + "I", version_raw)[0]
        if version not in {2, 3} or (endian == ">" and version != 3):
            raise ValueError("Unsupported GGUF version")
        count, metadata_count = number("Q"), number("Q")
        if count > 200_000 or metadata_count > 100_000:
            raise ValueError("Unsupported GGUF table size")
        metadata = {}
        for _ in range(metadata_count):
            key = string()
            if key in metadata:
                raise ValueError("Duplicate GGUF metadata")
            metadata[key] = value(number("I"))
        alignment = metadata.get("general.alignment", 32)
        if type(alignment) is not int or alignment < 8 or alignment & (alignment - 1):
            raise ValueError("Invalid GGUF alignment")
        tensors = []
        names = set()
        for _ in range(count):
            name, dimensions = string(), number("I")
            if name in names or not 1 <= dimensions <= 4:
                raise ValueError("Invalid tensor descriptor")
            names.add(name)
            shape = tuple(number("Q") for _ in range(dimensions))
            kind, offset = number("I"), number("Q")
            if offset % alignment:
                raise ValueError("Unaligned tensor offset")
            tensors.append(dict(name=name, shape=shape, type=kind, offset=offset,
                                bytes=tensor_bytes(shape, kind)))
        start = (f.tell() + alignment - 1) // alignment * alignment
        end = 0
        for tensor in sorted(tensors, key=lambda t: t["offset"]):
            offset = tensor["offset"]
            if offset < end or start + offset >= size:
                raise ValueError("Overlapping or missing tensor payload")
            end = offset + (tensor["bytes"] if tensor["bytes"] is not None else 1)
            if start + end > size:
                raise ValueError("Truncated tensor payload")
        if start > size:
            raise ValueError("Missing GGUF header alignment padding")
    return {"version": version, "file_bytes": size, "alignment": alignment,
            "data_offset": start, "metadata": metadata, "tensors": tensors}
