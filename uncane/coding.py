"""Optional EvalPlus grading in a verified gVisor container."""
import json
import re
import subprocess
from uuid import uuid4

from .runtime import UnsupportedOperation
from .suites import strip_code

WORKER = """
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path
from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.eval import PASS
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
from evalplus.evaluate import check_correctness, get_groundtruth

if importlib.metadata.version("evalplus") != "0.3.1":
    raise RuntimeError("Expected EvalPlus 0.3.1")
cache = Path("/opt/uncane-evalplus-data")
if not cache.is_dir():
    raise RuntimeError("The trusted image must contain the official EvalPlus dataset cache")
shutil.copytree(cache, Path("/tmp/cache/evalplus"), dirs_exist_ok=True)
request = json.load(sys.stdin)
dataset = request["dataset"]
if dataset not in {"humaneval", "mbpp"}:
    raise ValueError("Unrecognized dataset")
load = get_human_eval_plus if dataset == "humaneval" else get_mbpp_plus
task = request["task_id"]
problem = load()[task]
special = MBPP_OUTPUT_NOT_NONE_TASKS if dataset == "mbpp" else []
truth = get_groundtruth({task: problem}, "one-task", special)[task]
result = check_correctness(dataset, 0, problem, request["solution"], truth, fast_check=True)
print(json.dumps({"base": result["base"][0] == PASS, "plus": result["plus"][0] == PASS}))
"""


def isolated_score(image: str, suite: str, case_id: str, prediction: str) -> bool:
    if not re.fullmatch(r"[a-z0-9./:_-]+@sha256:[a-f0-9]{64}", image) or "://" in image:
        raise ValueError("The trusted EvalPlus image must be pinned by OCI digest")
    if suite not in {"humaneval", "mbpp"} or len(prediction) > 64000:
        raise ValueError("Invalid EvalPlus suite or prediction")
    name = "uncane-eval-" + uuid4().hex
    create = ["docker", "create", "--pull=never", "--name", name, "--runtime", "runsc",
              "--network", "none", "--read-only", "--cap-drop", "ALL",
              "--security-opt", "no-new-privileges", "--user", "65534:65534",
              "--pids-limit", "64", "--memory", "1g", "--memory-swap", "1g", "--cpus", "1",
              "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=128m", "--workdir", "/tmp",
              "--env", "HOME=/tmp", "--env", "XDG_CACHE_HOME=/tmp/cache", "--entrypoint", "python",
              "--interactive", image, "-I", "-c", WORKER]
    attempted = False
    try:
        attempted = True
        subprocess.run(create, capture_output=True, text=True, check=True, timeout=20)
        inspection = subprocess.run(["docker", "inspect", name], capture_output=True, text=True,
                                    check=True, timeout=10)
        state, = json.loads(inspection.stdout)
        host = state["HostConfig"]
        env = state["Config"]["Env"]
        allowed_env = {"HOME", "XDG_CACHE_HOME", "PATH", "LANG", "LANGUAGE", "LC_ALL",
                       "PYTHON_VERSION", "PYTHON_SHA256", "PYTHON_PIP_VERSION", "GPG_KEY"}
        if (host["Runtime"] != "runsc" or host["NetworkMode"] != "none" or host["Privileged"]
                or not host["ReadonlyRootfs"] or host["PidsLimit"] != 64 or host["Memory"] != 2**30
                or host["MemorySwap"] != 2**30 or host["NanoCpus"] != 10**9
                or "ALL" not in (host["CapDrop"] or [])
                or any(m["Type"] != "tmpfs" or m["Destination"] != "/tmp" for m in state["Mounts"])
                or set(host.get("Tmpfs") or {}) != {"/tmp"} or state["Config"]["User"] != "65534:65534"
                or not any(s.startswith("no-new-privileges") for s in host["SecurityOpt"] or [])
                or any(v.split("=", 1)[0] not in allowed_env for v in env)):
            raise UnsupportedOperation("Container isolation settings did not verify")
        data = dict(dataset=suite, task_id=case_id, solution=strip_code(prediction))
        result = subprocess.run(["docker", "start", "--attach", "--interactive", name],
                                input=json.dumps(data), capture_output=True, text=True, check=True, timeout=150)
        measured = json.loads(result.stdout.strip().splitlines()[-1])
        if set(measured) != {"base", "plus"} or any(type(v) is not bool for v in measured.values()):
            raise ValueError("Unexpected isolated grader output")
        return measured["base"] and measured["plus"]
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired,
            ValueError, IndexError, KeyError) as e:
        raise UnsupportedOperation("Isolated EvalPlus grader unavailable, failed verification, or timed out") from e
    finally:
        if attempted:
            try:
                subprocess.run(["docker", "rm", "--force", name], capture_output=True, timeout=20)
            except (OSError, subprocess.SubprocessError):
                pass
