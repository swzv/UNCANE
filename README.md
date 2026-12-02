<p align="center"><img alt="UNCANE — Recover what quantization broke." src="brand/wordmark.svg" width="780"></p>

UNCANE evaluates standard and externally produced GGUFs with llama.cpp. It records source identity, task outcomes, and measured latency, throughput and resource use in reproducible cohorts.

## Install

```sh
python -m pip install git+https://github.com/swzv/UNCANE.git
```

## Start in Kaggle or Colab

Open the notebook in Colab or import it into Kaggle with Internet enabled. The setup cell installs UNCANE from its pinned public GitHub revision. The allocation cell tests the packaged solver and accepts measured tensor choices for recipe export. Install the optional calibration extra to use activation_loss on original and reconstructed weights. Enable RUN_MODELS only when ready to benchmark.

The quick default selects Qwen2.5-0.5B-Instruct Q4_K_M. Full mode adds FP16 and Q8_0, repeated runs, CPU execution, context sweeps and optional EvalPlus and vision cases. Provide an appropriate GGUF and its compatible projector before running vision. The model metadata and published checksums come from the [official Qwen GGUF repository](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF).

CUDA execution requires a visible NVIDIA device and verified layer offload. TPU presence is reported and TPU GGUF execution is unavailable. An application GPU memory budget uses conservative preflight and per-process sampling. Compute restrictions depend on external MPS provisioning and probe results. Unsupported profiles are recorded with their reason.

## SDK and CLI

Python 3.10+ and the pinned llama.cpp binaries are supported. The core package uses the Python standard library.

```sh
python -m pip install .
uncane --help
uncane runtime
uncane inspect /path/to/local.gguf
uncane fetch artifact.json --cache local-artifacts
uncane benchmark run.json --server /path/to/llama-server --commit FULL_SOURCE_SHA
```

`ArtifactSpec` accepts one local path, public HTTPS URL or Hugging Face repository/file at a full commit SHA, along with a license and exact SHA-256. `Lab` accepts the configuration dictionary shown in the notebook. `BackendConfig` configures `LlamaServer`; `compare` and `leaderboard` consume run summaries from `perf.json`. Importing the library and installing the package do not acquire models.

The EvalPlus adapter syntax-checks model solutions and can grade them in a separately provisioned Docker gVisor runtime. Grading requires a trusted, preloaded image pinned by OCI digest, with EvalPlus 0.3.1 and the two official dataset caches under /opt/uncane-evalplus-data. Set EVALPLUS_IMAGE in the notebook to opt in. The grader checks the isolation settings before giving the container any generated code. If it cannot verify the environment, execution accuracy stays unmeasured. See [diagnostic schema and ranking methodology](docs/diagnostics.md) and the [quantization interface](docs/quantization.md).

## Offline verification

```sh
python -m compileall -q uncane tests
python -m unittest discover -s tests -v
```

The tests use synthetic metadata and explicitly mocked transport. Real model and GPU runs are performed by the user in the notebook.
