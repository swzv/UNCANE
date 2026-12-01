"""Sanitized diagnostic evidence, summaries, and portable archives."""
from contextlib import closing
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import traceback
from urllib.parse import urlsplit, urlunsplit
from zipfile import ZIP_DEFLATED, ZipFile

SCHEMA = 1
CAP = 25 * 2**20
SECRET = re.compile(r"(?i)(?:(?:authorization|token|secret|password|api[-_]?key|cookie)[\"']?\s*[:=]\s*[\"']?(?:bearer\s+)?)[^,\s'\";}]+")
TOKEN = re.compile(r"\b(?:hf_[A-Za-z0-9]{10,}|gh[pousr]_[A-Za-z0-9_]{10,}|github_pat_[A-Za-z0-9_]+|sk-[A-Za-z0-9_-]{10,}|AKIA[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{25,})\b")
URL = re.compile(r"https?://[^\s<>\"']+")
PATH = re.compile(r"(?i)(?<![\w/])(?:[A-Z]:[\\/]|/(?:home|Users|root|mnt|content|kaggle|tmp)/)[^\s\"']+")
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")


def sanitized(value):
    if isinstance(value, dict):
        output = {}
        for k, v in value.items():
            if re.search(r"(?i)(authorization|secret|password|cookie|credential|access_token|api_key|gpu_uuid|^uuid$)", str(k)):
                continue
            if k == "url" and isinstance(v, str) and v.startswith("https://"):
                parsed = urlsplit(v)
                if not (parsed.username or parsed.password or parsed.query or parsed.fragment or TOKEN.search(v)):
                    output[k] = v
                    continue
            output[str(k)] = sanitized(v)
        return output
    if isinstance(value, (tuple, list)):
        return [sanitized(v) for v in value]
    if not isinstance(value, str):
        return value

    def strip_url(match):
        try:
            link = urlsplit(match.group())
            if link.hostname not in {"huggingface.co", "github.com"}:
                return "[url]"
            return urlunsplit((link.scheme, link.hostname, link.path, "", ""))
        except ValueError:
            return "[url]"

    value = URL.sub(strip_url, value.replace("\0", ""))
    value = TOKEN.sub("[token]", SECRET.sub("[secret]", value))
    return EMAIL.sub("[email]", PATH.sub("[path]", value))


def stable(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


def fingerprint(value) -> str:
    return sha256(stable(value).encode()).hexdigest()


def atomic(path: Path, content: str):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        try:
            stream.write(content)
            temporary = Path(stream.name)
        except BaseException:
            temporary = Path(stream.name)
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def exception_details(error: Exception, stage: str, **kwargs) -> dict:
    trace = traceback.extract_tb(error.__traceback__)
    frames = [{"source": Path(f.filename).name, "line": f.lineno, "function": f.name} for f in trace]
    return sanitized(dict(error=type(error).__name__, message=str(error)[:1500],
                          traceback=frames, stage=stage,
                          exit_code=getattr(error, "exit_code", getattr(error, "returncode", None)), **kwargs))


class Ledger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS rows(run TEXT, kind TEXT, id TEXT, data TEXT,"
                       " PRIMARY KEY(run, kind, id))")

    def put(self, run: str, kind: str, record_id: str, data: dict):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("INSERT OR REPLACE INTO rows VALUES (?, ?, ?, ?)",
                       (run, kind, record_id, stable(sanitized(data))))

    def get(self, run: str, kind: str) -> dict:
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            data = db.execute("SELECT id,data FROM rows WHERE run=? AND kind=? ORDER BY id", (run, kind))
            return {k: json.loads(v) for k, v in data}


def table(rows: list[dict]) -> str:
    if not rows:
        return ""
    fieldnames = list(dict.fromkeys(k for row in rows for k in row))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v)
                         for k, v in row.items()})
    return output.getvalue()


def validate_reproduction(value: dict) -> dict:
    from .backend import LLAMA_COMMIT
    from .artifacts import ArtifactSpec
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA:
        raise ValueError("Unsupported reproduction schema")
    if value.get("backend_commit") != LLAMA_COMMIT or not re.fullmatch(r"[0-9a-f]{40}", value.get("uncane_commit", "")):
        raise ValueError("Reproduction requires supported immutable source and backend revisions")
    config, ids = value.get("configuration"), value.get("case_ids")
    if not isinstance(config, dict) or not isinstance(ids, list) or not all(
            isinstance(i, str) and re.fullmatch(r"[A-Za-z0-9_.\-/]{1,120}", i) for i in ids):
        raise ValueError("Invalid reproduction configuration or case identifiers")
    for entry in config.get("models", []):
        for key in ("artifact", "mmproj"):
            if entry.get(key):
                spec = ArtifactSpec(**entry[key])
                if spec.path:
                    raise ValueError("Remap local input artifacts explicitly before replaying")
                spec.source()
    return value


def archive(folder: Path, run: str, manifest: dict, ledger: Ledger, summaries: list[dict],
            comparisons: dict, cap: int = CAP) -> Path:
    manifest = sanitized(manifest)
    if (manifest.get("schema_version") != SCHEMA or manifest.get("run_id") != run
            or not isinstance(manifest.get("configuration"), dict)
            or not re.fullmatch(r"[a-f0-9]{16}", run)):
        raise ValueError("Invalid diagnostic manifest")
    results = list(ledger.get(run, "benchmark").values())
    tests = list(ledger.get(run, "test").values())
    failures = list(ledger.get(run, "failure").values())
    profiles = list(ledger.get(run, "profile").values())
    telemetry = [sample for group in ledger.get(run, "telemetry").values() for sample in group["samples"]]
    logs = ledger.get(run, "log")
    counts = {}
    for row in results + tests + failures:
        status = row.get("status", "error")
        counts[status] = counts.get(status, 0) + 1
    overview = [f"# UNCANE diagnostic {run}", "", "## Outcomes", ""]
    overview += [f"- {k} — {v}" for k, v in sorted(counts.items())]
    if not results:
        overview.append("- Inference results — 0")
    overview += ["", "## Measured capabilities", ""]
    overview.extend(f"- {m['model']} / {m['label']} / {name} — {stats['correct']}/{stats['total']}"
                    for m in summaries for name, stats in m["summary"]["scores"].items())
    overview += ["", "## Failures and unavailable capabilities", ""]
    overview.extend(f"- {r.get('stage', 'case')} — {r.get('error', r.get('status'))}. {r.get('message', '')}"
                    for r in failures[:30])
    overview += ["", "VRAM peaks are lower bounds from sampled telemetry. Unsupported and unmeasured "
                 "features have no score.", "", "See [per-case results](benchmark_results.jsonl), "
                 "[profiles](profiles.json), [performance](perf.json), and [reproduction](reproduction.json)."]
    reproduction = dict(schema_version=SCHEMA, uncane_commit=manifest.get("uncane_commit"),
                        backend_commit=manifest.get("backend_commit"), configuration=manifest["configuration"],
                        case_ids=sorted({r["id"] for r in results if r["correct"] is False}
                                        | {i for failure in failures for i in failure.get("case_ids", [])}),
                        instructions="Use the notebook reproduction mode, review all inputs, then explicitly enable inference.")
    perf = {"runs": summaries, "comparisons": comparisons, "telemetry_interval_seconds": 1,
            "peak_scope": "per-process sampled lower bound when available"}
    payload = {"manifest.json": stable(manifest), "summary.md": "\n".join(overview) + "\n",
               "hardware.json": stable(manifest.get("hardware", {})), "profiles.json": stable(profiles),
               "perf.json": stable(perf), "reproduction.json": stable(reproduction),
               "telemetry.csv": table(telemetry), "benchmark_results.csv": table(results),
               "benchmark_results.jsonl": "\n".join(map(stable, results)),
               "failures.jsonl": "\n".join(map(stable, failures)), "tests.jsonl": "\n".join(map(stable, tests))}
    for key, value in logs.items():
        payload[f"logs/{fingerprint(key)[:16]}.log"] = value["text"][-20000:]
    curve = context_chart(results)
    if curve:
        payload["measured-context.svg"] = curve
    if sum(len(v.encode()) for v in payload.values()) > cap:
        for name in ("telemetry.csv", "benchmark_results.csv", "benchmark_results.jsonl", "failures.jsonl", "tests.jsonl"):
            payload[name] = "\n".join(payload[name].splitlines()[:1000])
        payload = {k: v for k, v in payload.items() if not k.startswith("logs/")}
        payload["summary.md"] += "\nArchive cap applied. Full records remain in the local ledger. Raw excerpts were sampled.\n"
    if sum(len(v.encode()) for v in payload.values()) > cap:
        payload = {"manifest.json": stable(manifest), "reproduction.json": stable(reproduction),
                   "summary.md": payload["summary.md"] + "\nArchive cap applied again. Local ledger holds detailed records.\n"}
    payload["SHA256SUMS"] = "".join(f"{sha256(v.encode()).hexdigest()}  {k}\n" for k, v in sorted(payload.items()))
    if sum(len(v.encode()) for v in payload.values()) > cap:
        raise ValueError("Minimal diagnostic archive exceeds size cap")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"uncane-diagnostic-{run}.zip"
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        temp = Path(f.name)
    try:
        with ZipFile(temp, "w", ZIP_DEFLATED) as output:
            for name, value in payload.items():
                output.writestr(name, value)
        if temp.stat().st_size > cap:
            raise ValueError("Diagnostic ZIP exceeds size cap")
        temp.replace(path)
        atomic(folder / "summary.md", payload["summary.md"])
    finally:
        temp.unlink(missing_ok=True)
    return path


def context_chart(rows: list[dict]) -> str | None:
    from html import escape
    points = {}
    for row in rows:
        if row["suite"] == "context" and type(row["correct"]) is bool and row["repetition"] == 0:
            points.setdefault((row["model"], row["label"]), {}).setdefault(row["context"], []).append(row["correct"])
    if not points:
        return None
    lengths = sorted({n for values in points.values() for n in values})
    x = {n: 55 + i * 505 / max(1, len(lengths)-1) for i, n in enumerate(lengths)}
    elements = ['<rect width="800" height="280" fill="white"/>',
                '<text x="35" y="22">Measured context recall (accuracy)</text>',
                '<path d="M45 40V215H570" fill="none" stroke="black"/>',
                '<text x="5" y="46">100%</text><text x="15" y="218">0%</text>']
    for n in lengths:
        elements.append(f'<text x="{x[n]:g}" y="239" text-anchor="middle">{n}</text>')
    for i, ((model, label), data) in enumerate(points.items()):
        if i >= 12:
            break
        color = ("#8b20a1", "#1256ab", "#aa184b", "#14683b")[i % 4]
        coords = [(x[n], 215-175*sum(v)/len(v)) for n, v in sorted(data.items())]
        elements.append(f'<polyline points="{" ".join(f"{a:g},{b:g}" for a,b in coords)}" fill="none" stroke="{color}"/>')
        for a, b in coords:
            elements.append(f'<circle cx="{a:g}" cy="{b:g}" r="3" fill="{color}"/>')
        elements.append(f'<text x="582" y="{48+i*17}" fill="{color}">{escape((model + " " + label)[:32])}</text>')
    elements.append('<text x="220" y="265">Configured context tokens</text>')
    return '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="280" font-size="12" font-family="sans-serif">' + "".join(elements) + '</svg>'
