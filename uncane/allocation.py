"""Exact additive-distortion allocation for a bounded set of measured tensor groups."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Choice:
    encoding: str
    aligned_bytes: int
    distortion: float


def allocate(groups: dict[str, list[Choice]], payload_budget: int) -> dict[str, Choice]:
    """Minimize total calibration distortion under the aligned tensor payload budget.

    Caller supplies compatible encodings, aggregates tied tensors into one group,
    and subtracts header, fixed tensors and projector costs before calling.
    Pareto pruning is exact for additive independent costs. Frontier size can
    grow exponentially, so this reference solver is intended for layer bands.
    """
    if type(payload_budget) is not int or payload_budget < 0 or not groups:
        raise ValueError("Expected a nonnegative integer budget and nonempty groups")
    frontier = {0: (0.0, ())}
    for name, choices in groups.items():
        candidates = {}
        for choice in choices:
            if (not choice.encoding or type(choice.aligned_bytes) is not int
                    or choice.aligned_bytes <= 0 or not isfinite(choice.distortion)
                    or choice.distortion < 0):
                raise ValueError(f"Invalid measured option for {name}")
            for used, (loss, path) in frontier.items():
                size = used + choice.aligned_bytes
                total = loss + choice.distortion
                if size <= payload_budget and (size not in candidates or total < candidates[size][0]):
                    candidates[size] = total, (*path, choice)
        if not candidates:
            raise ValueError(f"No feasible allocation through {name}")
        best = float("inf")
        frontier = {}
        for size, state in sorted(candidates.items()):
            if state[0] < best:
                frontier[size] = state
                best = state[0]
    _, path = min(frontier.values(), key=lambda state: state[0])
    return dict(zip(groups, path))


def activation_loss(weights, reconstructed, batches, *, output_block=128):
    """Relative squared output error for one linear operator. Weights are [out, in].

    Supply actual dequantized candidate weights and calibration batches [tokens, in].
    Use the same activation samples for every encoding of an operator.
    """
    import numpy as np

    w, q = np.asarray(weights), np.asarray(reconstructed)
    if w.ndim != 2 or w.shape != q.shape or min(w.shape) < 1 or output_block < 1:
        raise ValueError("Expected matching nonempty weight matrices and a positive block size")
    energy = damage = 0.0
    for batch in batches:
        x = np.asarray(batch, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != w.shape[1]:
            raise ValueError("Activation width must match the input width")
        for start in range(0, len(w), output_block):
            original = np.asarray(w[start:start+output_block], dtype=np.float64)
            candidate = np.asarray(q[start:start+output_block], dtype=np.float64)
            reference = x @ original.T
            error = x @ (original - candidate).T
            energy += float(np.vdot(reference, reference))
            damage += float(np.vdot(error, error))
    if not isfinite(energy) or not isfinite(damage) or energy <= 0:
        raise ValueError("Calibration must yield finite, nonzero reference energy")
    return damage / energy


def tensor_recipe(assignment):
    """Produce llama-quantize --tensor-type-file contents for exact tensor names."""
    import re

    lines = []
    for name, choice in sorted(assignment.items()):
        if not re.fullmatch(r"[A-Za-z0-9_.]+", name):
            raise ValueError("Expected a literal GGUF tensor name")
        encoding = choice.encoding.lower()
        if encoding not in {"q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0", "f16", "f32", "bf16", "q4_0", "q4_1", "q5_0", "q5_1"}:
            raise ValueError("Unsupported tensor encoding")
        lines.append("^" + re.escape(name) + "$=" + encoding)
    if not lines:
        raise ValueError("Empty tensor recipe")
    return "\n".join(lines) + "\n"
