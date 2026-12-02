"""Small, measured mixed-precision search over equal-shape transformer matrices."""
from collections import defaultdict
from pathlib import Path
import json
import re
import subprocess
from tempfile import TemporaryDirectory

from .allocation import Choice, allocate, tensor_recipe
from .artifacts import digest, inspect_gguf, tensor_bytes
from .backend import QuantizationRequest, standard_quantize

KINDS = {11: "q3_k", 12: "q4_k", 13: "q5_k"}


BASELINE_ENCODINGS = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0",
                      7: "q5_1", 8: "q8_0", 10: "q2_k", **KINDS, 14: "q6_k", 30: "bf16"}


def complete_recipe(normal, overrides):
    """Freeze baseline choices because manual overrides bypass the backend's layer counters."""
    plan = {}
    for tensor in normal["tensors"]:
        name = tensor["name"]
        if name in overrides:
            plan[name] = overrides[name]
        elif tensor["type"] in BASELINE_ENCODINGS:
            plan[name] = Choice(BASELINE_ENCODINGS[tensor["type"]], 1, 0)
        else:
            raise ValueError(f"Cannot preserve baseline type {tensor['type']} for {name}")
    return plan


def select_matrices(info, limit=4):
    pools = defaultdict(list)
    for t in info["tensors"]:
        if (t["type"] == 12 and len(t["shape"]) == 2 and t["shape"][0] % 256 == 0
                and re.fullmatch(r"blk\.\d+\.(?:ffn_down|ffn_up|ffn_gate|attn_q|attn_output)\.weight", t["name"])):
            pools[(t["name"].split(".")[2], tuple(t["shape"]))].append(t)
    eligible = [pool for pool in pools.values() if len(pool) >= 2]
    if not eligible:
        raise ValueError("Need at least two equal-shape Q4_K baseline block matrices")
    pool = max(eligible, key=lambda p: (len(p), p[0]["bytes"]))
    count = min(len(pool), limit)
    return [pool[i*(len(pool)-1)//(count-1)] for i in range(count)]


def sampled_rows(path, info, name, indices):
    import numpy as np
    from gguf import GGMLQuantizationType, dequantize
    t = next(t for t in info["tensors"] if t["name"] == name)
    width, height = t["shape"]
    stride = tensor_bytes((width,), t["type"])
    raw = np.memmap(path, mode="r", dtype=np.uint8, shape=(height, stride),
                    offset=info["data_offset"] + t["offset"])
    return dequantize(np.asarray(raw[indices]), GGMLQuantizationType(t["type"])).astype(np.float64)


def build_pair(binary, source, destination):
    """Build standard Q4_K_M and a size-bounded distinct recipe from original weights."""
    import numpy as np
    binary, destination = Path(binary).resolve(), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        folder = Path(temp) / "pair"
        folder.mkdir()
        baseline = folder / "standard.gguf"
        standard_quantize(binary, QuantizationRequest(source, baseline))
        original, normal = inspect_gguf(source.path), inspect_gguf(baseline)
        selected = select_matrices(normal)
        choices = defaultdict(list)
        reference = {}
        indices = {}
        for t in selected:
            name = t["name"]
            indices[name] = np.linspace(0, t["shape"][1]-1, min(64,t["shape"][1]), dtype=int)
            reference[name] = sampled_rows(source.path, original, name, indices[name])
        recipe = folder / "tensor-types.txt"

        def write_candidate(path, assignment):
            recipe.write_text(tensor_recipe(complete_recipe(normal, assignment)), encoding="utf8")
            subprocess.run([str(binary), "--tensor-type-file", str(recipe), str(source.path),
                            str(path), "Q4_K_M"], check=True, timeout=3600)
            return inspect_gguf(path)

        for kind, encoding in KINDS.items():
            probe = baseline if kind == 12 else Path(temp) / f"{encoding}.gguf"
            info = normal if kind == 12 else write_candidate(probe, {
                t["name"]: Choice(encoding, 1, 0) for t in selected})
            types = {t["name"]: t["type"] for t in info["tensors"]}
            for t in selected:
                name = t["name"]
                if types[name] != kind:
                    raise ValueError(f"Backend did not apply {encoding} to {name}")
                rows = sampled_rows(probe, info, name, indices[name])
                energy = float(np.square(reference[name]).sum())
                if not energy:
                    raise ValueError("Sampled tensor has zero reference energy")
                loss = float(np.square(rows-reference[name]).sum()) / energy
                alignment = normal["alignment"]
                size = tensor_bytes(t["shape"], kind)
                choices[name].append(Choice(encoding, (size+alignment-1)//alignment*alignment, loss))
            if probe != baseline:
                probe.unlink()
        budget = sum(next(o.aligned_bytes for o in opts if o.encoding=="q4_k") for opts in choices.values())
        # Require a genuinely mixed challenger, retaining the baseline as the control.
        proposals = []
        for promoted in choices:
            for reduced in choices:
                if promoted == reduced:
                    continue
                constrained = dict(choices)
                constrained[promoted] = [o for o in choices[promoted] if o.encoding=="q5_k"]
                constrained[reduced] = [o for o in choices[reduced] if o.encoding=="q3_k"]
                try:
                    proposal = allocate(constrained, budget)
                except ValueError:
                    continue
                proposals.append(proposal)
        if not proposals:
            raise ValueError("No mixed candidate fits the baseline budget")
        best = min(proposals, key=lambda p: sum(o.distortion for o in p.values()))
        output = folder / "uncane-dynamic.gguf"
        final = write_candidate(output, best)
        expected = {t["name"]: (next(k for k,v in KINDS.items() if v==best[t["name"]].encoding)
                                 if t["name"] in best else t["type"], tuple(t["shape"])) for t in normal["tensors"]}
        actual = {t["name"]: (t["type"], tuple(t["shape"])) for t in final["tensors"]}
        if actual != expected:
            differences = [f"{name}: expected {expected.get(name)}, observed {actual.get(name)}"
                           for name in sorted(expected.keys() | actual.keys())
                           if expected.get(name) != actual.get(name)]
            raise ValueError(f"{len(differences)} GGUF layout differences: " + "; ".join(differences[:8]))
        if output.stat().st_size > baseline.stat().st_size:
            raise ValueError("Final GGUF exceeds the measured baseline file size")
        manifest = dict(source_sha256=source.sha256, standard_sha256=digest(baseline), dynamic_sha256=digest(output),
                        proxy="sampled relative squared weight error", selected={k:v.encoding for k,v in best.items()},
                        measurements={k:[vars(o) for o in opts] for k,opts in choices.items()})
        (folder/"recipe.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
        folder.rename(destination)
    return destination
