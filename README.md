# hc4x — Zero-CUDA Heterogeneous GPU Compute, Vulkan P2P Collectives & Multi-Language LLM Inference Engine

[![CI](https://github.com/CH-Abhinav/HC4X/actions/workflows/ci.yml/badge.svg)](https://github.com/CH-Abhinav/HC4X/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust MSRV 1.88](https://img.shields.io/badge/Rust-MSRV%201.88%20(2024)-orange.svg)](native/Cargo.toml)
[![Java 25 Panama FFM](https://img.shields.io/badge/Java-25%20Panama%20FFM%20%2F%20JPMS-red.svg)](core/build.gradle)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](sdks/python/pyproject.toml)

[Quickstart](#30-second-quickstart) • [Benchmarks](#benchmarks-zero-cuda-vs-llamacpp-vulkan--nccl) • [Hardware Leaderboard](HARDWARE.md) • [Architecture](#architecture) • [Docs](docs/README.md) • [SDK Authoring Guide](docs/contributing/sdk-authoring-guide.md)

**hc4x** is a zero-CUDA heterogeneous GPU tensor engine, bare-metal Vulkan compute & P2P collective runtime, exact heterogeneous workload scheduler, and native GGUF/Safetensors LLM inference stack written in safe Rust (`hc4rs`, `hc4x-llm`, `hc4x-cli`) with first-class **Java 25 Panama FFM** (`hc4j`) and **Python** (`hc4py`) SDKs.

## Why hc4x?

- **Bare-Metal Vulkan LLM Fast Path (`vulkan_fast`) + Portable `wgpu` Fallback:** On Linux/Windows Vulkan GPUs, `hc4x` executes single-`VkCommandBuffer` forward passes over raw `ash 0.38` using static pre-bound descriptor sets, `vkCmdPushConstants`, SPIR-V 1.6 `OpSDot` (`dp4a`) quantized GEMV, F16 KV-cache, and a pure-Rust zero-`glslang` `VK_KHR_cooperative_matrix` (`16×16×16` FP16→FP32) Tensor Core backend (including fused `Q4_K` direct-to-shared-memory GEMM), while seamlessly falling back to portable WGSL over `wgpu 30` on Apple Silicon (Metal), DX12, and non-`coopmat` GPUs (verified down to `shader_f16=false` Intel UHD 620 iGPUs).
- **Topology-Aware Multi-GPU Collectives:** 3-tier automatic interconnect probing (Tier 1 `OPAQUE_FD` / `VK_EXT_external_memory_dma_buf` / `OPAQUE_WIN32` → Tier 1.5 `VK_EXT_external_memory_host` → Tier 2 staged channels, with timeline-semaphore latency probing), live payload integrity verification, dual-queue continuous spin-wait Ring AllReduce, and zero-parameter MST fast-island clustering.
- **Never-OOM 3-Tier Memory & Exact Convex Optimizer:** VRAM → Host RAM → auto-deleting Disk spill slab allocator with epoch quarantine + Exact Theorems 1–4 ($O(N^2 2^N)$ bottleneck-TSP, MST dendrogram, 3-tier convex spilling with explicit Host CPU node + $O(m \log m)$ minimax, and Zero-Waste Split-KV Straggler Reclamation).
- **Native GGUF (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`) + Safetensors LLM Engine & OpenAI Server:** Standalone `hc4x` CLI (`run`, `serve`, `bench`, `info`) running Llama 3, Qwen2.5, Qwen3, Mistral, and Dense Gemma (2/3/4) with zero JVM or Python runtime required.
- **Two-Tier Multi-Language Ecosystem:** Rust (`hc4rs`) and Java 25 (`hc4j`, pure `java.base` JPMS) as Tier-1 first-class runtimes; Python (`hc4py`) and community SDKs as thin, zero-business-logic wrappers over `native/include/hc4x.h` (116 C-ABI symbols) or `hc4j` (for JVM languages).

---

## Benchmarks: Zero-CUDA vs. `llama.cpp` Vulkan & NCCL

All discrete-GPU numbers below were measured directly on **NVIDIA Tesla T4** (`15.2 GiB`, zero CUDA runtime in `hc4x`). See [HARDWARE.md](HARDWARE.md) and [docs/reference/performance.md](docs/reference/performance.md) for bare-metal `dp4a` micro-benchmarks, Intel UHD Graphics 620 measurements, and exact methodology.

### 1. End-to-End LLM Inference vs. `llama.cpp` Vulkan (`b13171`) on 1× Tesla T4

Both runtimes evaluated warm with `Q4_K_M` GGUF weights and `F16` KV-cache (`S = 113` prompt tokens for `hc4x`; `llama-bench -ngl 99 -sm none -mg 0 -p 128 -n 64 -r 3` for `llama.cpp` Vulkan):

| Model (`Q4_K_M`, `F16` KV) | `hc4x` Vulkan-Fast (GPU-Only) | `llama.cpp` Vulkan (`b13171`) | Verdict |
| :--- | :---: | :---: | :--- |
| **Qwen2.5-1.5B Decode (`1,116 MiB`)** | **`138.2 tok/s`** (`6.69 ms/tok` GPU = `149.5 tok/s`) | `138.0 tok/s` | **`1.00×` parity** |
| **Qwen3-4B Decode (`2,664 MiB`)** | **`64.5 tok/s`** (`14.53 ms/tok` GPU = `68.8 tok/s`) | `57.6 tok/s` | **`1.12×` (+12% faster Decode)** |
| **Qwen2.5-1.5B Prefill (`S=113` warm)** | `2,421.7 tok/s` (`47 ms`; GPU `0.34 ms/tok` = `2,941 tok/s`) | `2,612.8 tok/s` avg (`3,504` warm) | `0.93×` avg / `0.84×` warm (`5.1×` over non-CoopMat) |
| **Qwen3-4B Prefill (`S=113` warm)** | `938.0 tok/s` (`120 ms`; GPU `0.97 ms/tok` = `1,031 tok/s`) | `1,619.7 tok/s` (`NV_coopmat2`) | `0.58×` wall / `0.64×` GPU |

**Tensor Core A/B Proof (1× Tesla T4, Qwen2.5-1.5B-Q4_K_M):** Pure-Rust `VK_KHR_cooperative_matrix` fused `Q4_K` boosts warm Prefill from `473.8 tok/s` (`HC4X_DISABLE_COOPMAT=1`) to **`2,421.7 tok/s` (`5.1×` speedup)** with zero `glslang` or C++ shader compiler dependencies.

**Consumer iGPU Proof (Intel UHD Graphics 620, Windows `x86_64`, Vulkan `1.3.215`, `dp4a=true`, `coopmat=false`):** `SmolLM2-135M-Instruct` (`301 MiB` VRAM, `F16` KV) runs at **`213.6–234.8 tok/s` Prefill** and **`43.1 tok/s` Decode** (`1.81×` faster than the earlier `wgpu` baseline at `23.8 tok/s`).

### 2. Bare-Metal `dp4a` & `VK_KHR_cooperative_matrix` Kernels (1× Tesla T4)

| Kernel | Shape / Mode | Latency | Throughput |
| :--- | :---: | :---: | :---: |
| **`Vulkan-Fast` Q4_K `dp4a` GEMV** | `1×4096×4096` (`Q8_1 × Q4_K`) | `0.060 ms` | **`156.8 GB/s` (`2.58×` vs F16)** |
| **`Vulkan-Fast` Q4_0 `dp4a` GEMV** | `1×4096×4096` (`Q8_1 × Q4_0`) | `0.062 ms` | **`151.7 GB/s`** |
| **`Vulkan-Fast` Q8_0 `dp4a` GEMV** | `1×4096×4096` (`Q8_1 × Q8_0`) | `0.104 ms` | **`171.8–177.8 GB/s`** |
| **`Vulkan-Fast` Q6_K `dp4a` GEMV** | `1×4096×4096` (`Q8_1 × Q6_K`) | `0.103 ms` | **`134.2 GB/s`** |
| **`Vulkan-Fast` / `wgpu` F16 GEMV** | `1×4096×4096` | `0.169 ms` / `0.16 ms` | `198.75 GB/s` / `216.1–227.6 GB/s` |
| **`Vulkan-Fast` CoopMat Q4_K GEMM** | `128×4096×4096` (fused SMEM) | `0.26 ms` | **`16.74 TFLOP/s` (`49.0 GB/s`)** |
| **`Vulkan-Fast` CoopMat F16 GEMM** | `2048×2048×2048` (double-buffered) | `1.49 ms` | **`11.54 TFLOP/s`** |

### 3. 2× Tesla T4 Collectives (`HOST_SHARED_DMA` vs. NCCL SHM) & PyTorch Comparisons (Kaggle Virtualized)

> [!IMPORTANT]
> **Measurement Caveats (Virtualized Multi-GPU & Uncompiled PyTorch):**
> 1. On Kaggle's virtualized **2× NVIDIA Tesla T4** (`device_groups: 2`, `sizes=[1, 1]`), direct GPU-to-GPU PCIe P2P is blocked by the hypervisor/driver — NVIDIA's Vulkan `OPAQUE_FD` export/import succeeded without API errors yet returned silent corrupted reads (`idx=0, got=-1, expected=7.5`), which `hc4x`'s live sentinel integrity check rejected automatically, falling back to **Tier 1.5 `HOST_SHARED_DMA`**. Because direct P2P is unavailable there, **both NCCL SHM and `hc4x` traverse host shared memory (`~4–5 GB/s`)**, NOT bare-metal PCIe/NVLink (`~12–300 GB/s`).
> 2. The **PyTorch CUDA FP16** baseline below is **uncompiled eager Hugging Face Transformers FP16**, not TensorRT-LLM, vLLM, or `torch.compile`. We compare raw `wgpu`/Vulkan FP16 + collective sync paths here; see Table 1 above for quantized `llama.cpp` Vulkan parity.

| Workload (2× / 1× Kaggle Tesla T4) | CUDA / NCCL Baseline | `hc4x` Vulkan / `HOST_SHARED_DMA` | Notes |
| :--- | :---: | :---: | :--- |
| **Ring AllReduce (`64 MiB`, `slices=4`)** | NCCL SHM `16.67 ms` (`4.03 GB/s`) | **`14.71 ms` (`4.56 GB/s`, `+13.3%`)** | Both over host SHM; Tier 2 staged = `2.09 GB/s` |
| **TP GEMM + AllReduce (`512×4096²` / `1024×4096²`)** | `5.38 ms` / `9.98 ms` | **`4.98 ms` / `8.37 ms`** | `max_abs_err = 3.43e-07` |
| **TP GEMM + AllReduce (`2048×4096²` / `4096×4096²`)** | `13.78 ms` / `27.64 ms` | `15.10 ms` / `29.07 ms` | AllReduce sync `1.00×` / `1.11×` faster than NCCL SHM |
| **FP32 GEMM (`1024³` / `2048³` / `4096³`)** | cuBLAS `0.65` / `4.02` / `33.18 ms` | `1.07` / `6.73` / `41.31 ms` (`3.33 TF`) | `80.3%` of cuBLAS at `4096³` (`max err 0.00e+00`) |
| **Qwen2.5-1.5B FP16 (`S=126`, Java 25 `hc4j`)** | Eager HF PT `2,881.7` PP / `25.60` TG | `431.66` PP / **`38.65 tok/s` TG** | Uncompiled eager PyTorch baseline (`+51%` Decode) |

Run `hc4x bench` on your own GPU and open a PR to add your row to [HARDWARE.md](HARDWARE.md)!

---

## 30-Second Quickstart

### Standalone CLI (`hc4x`)

Install the prebuilt binary on Linux/macOS or Windows, or run from source:

```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/CH-Abhinav/HC4X/main/scripts/install.sh | sh
```
```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/CH-Abhinav/HC4X/main/scripts/install.ps1 | iex
```

```bash
hc4x info
hc4x run hf://Qwen/Qwen2.5-1.5B-Instruct-GGUF --prompt "Explain Vulkan cooperative matrices" --warmup --profile
hc4x serve hf://Qwen/Qwen2.5-1.5B-Instruct-GGUF --port 8080 --kv-dtype f16
hc4x bench --quick
```

Useful runtime flags & environment knobs for `hc4x run` / `hc4x serve`:
- `--backend <auto|vulkan-fast|wgpu>` — auto-select bare-metal `ash` `vulkan-fast` on Linux/Windows Vulkan (`auto`, default) or force `wgpu`.
- `--kv-dtype <f16|f32>` — `F16` KV cache by default (halves KV VRAM and doubles decode attention bandwidth).
- `--profile` — prints CPU encode time and per-stage `VkQueryPool` GPU timestamps (`norm`, `qkv`, `rope_kv`, `attn`, `o_proj`, `mlp`, `lm_head`, `argmax`).
- `--distributed [ranks]` — enables persistent zero-reupload Split-KV decode + Tensor-Parallel MLP across GPUs (`0` = auto-detect).
- `HC4X_DISABLE_COOPMAT=1` — disables `VK_KHR_cooperative_matrix` Tensor Core prefill for A/B benchmarking against tiled WGSL.

Query the OpenAI-compatible server with streaming SSE or JSON:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hello hc4x!"}],"stream":true}'
```

### Python (`hc4py`)

```bash
pip install "hc4py[numpy]"
```

```python
import numpy as np
import hc4py

with hc4py.Tensor.from_numpy(np.random.randn(512, 512).astype(np.float32)) as a, \
     hc4py.Tensor.from_numpy(np.random.randn(512, 512).astype(np.float32)) as b, \
     hc4py.linalg.matmul(a, b) as c:
    out = c.numpy()  # Zero-copy pointer upload/download over C ABI

with hc4py.Collective(ranks=2) as col:
    plan = hc4py.optimizer.plan_work(
        col.device_profiles(), col.topology(),
        hc4py.optimizer.WorkloadSpec(total_units=4096, flops_per_unit=1e7, bytes_per_unit=8192),
    )
```

### Java 25 (`hc4j`)

Coordinates: `io.github.ch-abhinav:hc4j:0.1.0` (launch JVM with `--enable-native-access=ALL-UNNAMED`).

```java
import hc4j.*;
import hc4j.linalg.Linalg;
import java.lang.foreign.Arena;

try (GpuScope scope = GpuScope.open(); Arena host = Arena.ofConfined()) {
    var seg = host.allocateFrom(DType.f32.layout, new float[128 * 256]);
    Tensor a = scope.track(Tensor.fromSegment(seg, DType.f32, 128, 256));
    QuantizedTensor qW = scope.track(
            QuantizedTensor.fromBytes(q4kBytes, QuantType.Q4_K, 512, 256));
    Tensor y = scope.track(Linalg.matmulQuantized(a, qW));
}
```

### Rust (`hc4rs`)

```bash
cargo add hc4rs
```

```rust
use hc4rs::{Collective, Linalg, Tensor};

let a = Tensor::from_f32(&vec![1.0; 256 * 256], &[256, 256])?;
let b = Tensor::from_f32(&vec![2.0; 256 * 256], &[256, 256])?;
let c = Linalg::matmul(&a, &b)?;
let col = Collective::open(2)?;
println!("backend={} links={}", col.backend_name()?, col.links()?.len());
```

---

## Architecture

```
  +------------------------------------------------------------------------+
  |                  Tier-1 Runtimes & Standalone Binaries                 |
  |   Rust SDK & Engine: hc4rs   |  Native LLM & CLI: hc4x-llm / hc4x      |
  |   Java 25 Flagship:  hc4j (pure java.base JPMS over Panama FFM)        |
  +----------------------------------+-------------------------------------+
                                     |
  +----------------------------------v-------------------------------------+
  |             Tier-2 Thin SDKs & Stable C99 ABI Boundary                 |
  |   Python SDK: hc4py (ctypes) | Community C/C++/Go/TS/Kotlin/Scala SDKs |
  |   native/ffi (hc4x-ffi -> hc4j.dll / libhc4j.so / libhc4j.dylib)       |
  |   native/include/hc4x.h (116 panic-guarded functions, 13 structs)      |
  +----------------------------------+-------------------------------------+
                                     |
  +----------------------------------v-------------------------------------+
  |                   native/core (hc4rs Core Engine)                      |
  |   Dual Execution Paths:                                                |
  |   1. Bare-Metal Vulkan (`vulkan_fast/` + `collective/vulkan/` via ash) |
  |      - Single-VkCommandBuffer LLM, static descriptor sets, push consts |
  |      - SPIR-V 1.6 OpSDot (dp4a) Q8_1 x Q4_K/Q6_K/Q8_0/Q4_0 GEMV        |
  |      - Pure-Rust VK_KHR_cooperative_matrix (16x16x16 FP16->FP32)       |
  |        fused Q4_K & double-buffered F16 Tensor Core Prefill GEMM       |
  |      - Raw Vulkan P2P (T1 dma_buf/WIN32 -> T1.5 HOST_DMA -> T2 Staged) |
  |   2. Portable Engine (`engine/` + `kernels/` via wgpu 30 / naga 30)    |
  |      - macOS Metal, DX12 & fallback GPUs; 3-Tier Memory (VRAM->RAM->Dsk)|
  |      - FusedExpr DAG compiler, general tensor ops, Theorems 1-4 planner|
  +------------------------------------------------------------------------+
```

---

## Honest `v0.1.0` Scope & Limitations

- **Forward-pass inference & collectives only:** No autograd / backward pass / training loops yet (planned for `v0.2+`).
- **Single-host multi-device only:** Collectives span physical/loopback GPUs plus local host CPU on one machine; multi-node TCP/RDMA clustering is out of scope for `v0.1.0`.
- **LLM runtime scope (`hc4x-llm`):** Supports dense Llama, Qwen2, Qwen3, Mistral, and Dense Gemma (2/3/4) in GGUF (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`) and Safetensors (`F32`/`F16`/`BF16`). No MoE, vision encoders, LoRA, YaRN/NTK `rope_scaling`, or continuous batching in `hc4x serve` yet; `hc4x run --distributed` currently wires persistent Split-KV + TP MLP decode while prefill runs single-GPU.
- **Prefill gap vs. NVIDIA `NV_coopmat2`:** Pure-Rust `VK_KHR_cooperative_matrix` brings `Qwen2.5-1.5B` Prefill to `0.93×` of `llama.cpp` Vulkan avg (`2,421.7` vs `2,612.8 tok/s`), while `Qwen3-4B` Prefill (`938.0 tok/s`) sits at `0.58×` of `llama.cpp`'s NVIDIA-specific `VK_NV_cooperative_matrix2` kernel (`1,619.7 tok/s`) because `NV_coopmat2` fuses register-to-tensor transforms differently on Turing+.
- **Bare-metal multi-GPU `dma_buf` verification pending:** Tier 1 `HOST_SHARED_DMA` / `OPAQUE_WIN32` and sentinel integrity checks are battle-tested, whereas non-virtualized multi-GPU PCIe/NVLink `dma_buf` hardware benchmarking awaits bare-metal multi-GPU hardware.

---

## Documentation & Community

- **[Full Documentation Hub](docs/README.md)** — Guides, Internals, API References, and Contributing Guides
- **[Hardware Leaderboard](HARDWARE.md)** — Verified hardware results & submission steps
- **[Changelog](CHANGELOG.md)** & **[Contributing Guide](CONTRIBUTING.md)**
- Licensed under the [Apache License 2.0](LICENSE).
