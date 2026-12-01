"""Cohort checks and statistics on measured results only."""
from collections import defaultdict
from math import isfinite
import random
from statistics import mean, median


def summarize(rows: list[dict], allowed: set[str]) -> dict:
    cases = defaultdict(list)
    performance = defaultdict(list)
    for row in rows:
        if row["provenance"] != "real":
            raise ValueError("Only observed model runs may enter rankings")
        if row["suite"] in allowed:
            cases[row["id"]].append(row)
        if row["status"] == "ok":
            for key in ("ttft_seconds", "prefill_tps", "decode_tps", "wall_seconds"):
                value = row.get(key)
                if isinstance(value, (int, float)) and isfinite(value):
                    performance[key].append(value)
    by_suite = defaultdict(dict)
    for case_id, attempts in cases.items():
        first = sorted(attempts, key=lambda row: row["repetition"])[0]
        if type(first["correct"]) is bool:
            by_suite[first["suite"]][case_id] = first["correct"]
    scores = {suite: {"correct": sum(outcomes.values()), "total": len(outcomes),
                      "accuracy": mean(outcomes.values())} for suite, outcomes in by_suite.items()}
    return dict(scores=scores, outcomes=dict(by_suite),
                metrics={k: median(v) for k, v in performance.items()})


def paired_interval(candidate: dict, baseline: dict, seed: int = 42) -> dict:
    if candidate.keys() != baseline.keys() or not candidate:
        raise ValueError("Paired statistics require identical nonempty prompt sets")
    deltas = [int(candidate[k]) - int(baseline[k]) for k in sorted(candidate)]
    rng = random.Random(seed)
    boot = sorted(mean(rng.choices(deltas, k=len(deltas))) * 100 for _ in range(2000))
    return dict(percentage_points=mean(deltas)*100, ci95=[boot[50], boot[1949]],
                paired=len(deltas), discordant=sum(d != 0 for d in deltas),
                inconclusive=boot[50] <= 0 <= boot[1949] or len(deltas) < 2)


def compare(candidate: dict, baseline: dict, cross_family: bool = False) -> dict:
    if candidate["cohort"] != baseline["cohort"]:
        raise ValueError("Incompatible evaluation cohorts")
    if candidate["origin"] != baseline["origin"] and not cross_family:
        raise ValueError("Different model origins require explicit cross-family comparison")
    a, b = candidate["summary"], baseline["summary"]
    caps = {key: paired_interval(a["outcomes"][key], b["outcomes"][key])
            for key in a["outcomes"].keys() & b["outcomes"].keys()
            if a["outcomes"][key].keys() == b["outcomes"][key].keys()}
    current, previous = a["metrics"].get("decode_tps"), b["metrics"].get("decode_tps")
    ma, mb = candidate.get("peak_gpu_bytes"), baseline.get("peak_gpu_bytes")
    return dict(capabilities=caps, decode_ratio=current/previous if current and previous else None,
                file_bytes_delta=candidate["file_bytes"] - baseline["file_bytes"],
                peak_gpu_bytes_delta=ma-mb if ma is not None and mb is not None else None,
                budget="equal-bytes" if candidate["file_bytes"] == baseline["file_bytes"] else "unequal-bytes",
                cross_family=candidate["origin"] != baseline["origin"])


def leaderboard(models: list[dict], weights: dict, decode_range: tuple[float, float] | None = None) -> dict:
    if not models:
        return {"quality": [], "speed": [], "memory": [], "pareto": [], "unranked": []}
    for model in models[1:]:
        compare(model, models[0])
    if (not weights or any(not isfinite(v) or v < 0 for v in weights.values())
            or not sum(weights.values())):
        raise ValueError("Declare nonnegative finite quality weights with a positive total")
    weights = {k: v for k, v in weights.items() if v}
    if decode_range is not None and not (0 <= decode_range[0] < decode_range[1] < float("inf")):
        raise ValueError("Decode range must be finite, nonnegative and increasing")
    quality, speed, memory, objectives, incomplete = {}, {}, {}, {}, []
    for model in models:
        name, summary = model["model"], model["summary"]
        if weights.keys() <= summary["scores"].keys():
            quality[name] = sum(summary["scores"][k]["accuracy"] * v for k, v in weights.items()) / sum(weights.values())
        decode = summary["metrics"].get("decode_tps")
        if decode is not None:
            speed[name] = decode
        if model.get("peak_gpu_bytes") is not None:
            memory[name] = model["peak_gpu_bytes"]
        if name in quality and name in speed and name in memory:
            objectives[name] = (quality[name], speed[name], -memory[name], -model["file_bytes"])
        else:
            incomplete.append(name)

    def ranked(values, reverse):
        return sorted(values.items(), key=lambda item: item[1], reverse=reverse)

    front = [name for name, values in objectives.items()
             if not any(all(a >= b for a, b in zip(other, values)) and other != values
                        for other in objectives.values())]
    normalized = None
    if decode_range is not None:
        low, high = decode_range
        normalized = {k: min(1, max(0, (v-low)/(high-low))) for k, v in speed.items()}
    return dict(quality=ranked(quality, True), speed=ranked(speed, True), memory=ranked(memory, False),
                pareto=front, unranked=incomplete, normalized_decode=normalized)
