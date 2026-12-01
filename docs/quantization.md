# Quantization interface

`QuantizationRequest` identifies an original BF16 or FP16 GGUF artifact by its SHA-256 and license. It carries the requested output path, baseline quantization type, exact file-size budget, peak VRAM limit, minimum decode throughput ratio, and optional calibration identity. Use original source weights for every candidate.

Before accepting a future allocation, it must respect tensor eligibility, tied tensors, block divisibility and the pinned backend's format compatibility. Measure actual container bytes including tensors, alignment, metadata and any paired projector. Preserve the architecture, tokenizer and chat template. Verify the result by inspection, hashes and load in the pinned backend. Provenance includes the original model and revision, calibration corpus and version, exact assignments, backend identity, and resulting artifact hash.

Acceptance requires measurements at fixed hardware, prompt set, generation and cache settings. Constrain file bytes, peak VRAM, prefill, TTFT, throughput, quality, and non-target capabilities independently. Keep calibration, development and held-out evaluation separate.

`optimize(request)` raises `UnsupportedOperation`. `standard_quantize(binary, request)` invokes the reference llama.cpp binary and checks the output file budget. Its result is labeled as a standard llama.cpp baseline. The experiment runner measures performance and resource constraints separately.
