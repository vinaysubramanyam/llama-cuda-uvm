# llama-cuda-uvm

CUDA Unified Virtual Memory (UVM) and [Access-Counter](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html#um-access-counters) weight & KV-cache offloading for `llama.cpp`, enabling **100% GPU execution (`-ngl 99`)** of oversubscribed MoE models on an 8 GB VRAM GPU with bounded VRAM usage.

---

## Performance Results

Tested on **RTX 4060 Laptop 8 GB** (`sm_89`, PCIe 4.0 x8) + **Ryzen 7 7840HS** (14 GiB RAM) running **Inkling 2 Mini** (`UD-IQ3_XXS`, **26.07B** looped MoE, **10.85 GiB** weights).

![Performance Comparison](assets/perf_comparison.svg)

| Technique | Backend | Prefill (`pp512`) | Decode (`tg128`) | Peak VRAM | Min Free VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **UVM `actrs` Guided** (`5.8 GiB` budget) | 100% GPU (`-ngl 99`) | 301.67 tok/s | 21.15 tok/s | 6,340 / 8,188 MiB | 1,549 MiB |
| **UVM `actrs` Dynamic** (`PIN_COLD_HOST=0`) | 100% GPU (`-ngl 99`) | 303.26 tok/s | 21.14 tok/s | 6,342 / 8,188 MiB | 1,547 MiB |
| **UVM `actrs` Tuned** (12/12 looped layers in VRAM) | 100% GPU (`-ngl 99`) | 314.24 tok/s | 22.36 tok/s | 6,596 / 8,188 MiB | 1,293 MiB |
| **UVM `actrs` Max-Fit** (14/24 layers in VRAM) | **100% GPU (`-ngl 99`)** | **347.03 tok/s** | **24.14 tok/s** | **7,364 / 8,188 MiB** | **525 MiB** |
| **UVM `actrs` Long-Context (`d=8192`)** | 100% GPU (`-ngl 99`) | 206.56 tok/s | 17.90 tok/s (`tg64`) | 6,728 / 8,188 MiB | 1,161 MiB |
| **UVM `actrs` 32K KV Offload (`-c 32768`)** | 100% GPU (`-ngl 99`) | Served (1,744 MiB KV) | Served | 6,560 / 8,188 MiB | 1,329 MiB |
| *Ref: Generic CPU-MoE (`-ncmoe 24`)* | Hybrid GPU+CPU | 230.59 tok/s | 20.15 tok/s | < 3,000 MiB | > 4,800 MiB |
| *Ref: Selective `-ot` (`blk.0..5,18..23=CPU`)* | Hybrid GPU+CPU | 528.56 tok/s | 35.67 tok/s | ~7,100 MiB | ~780 MiB |

* **+50.5% prefill** (`347.0` vs `230.6 tok/s`) and **+19.8% decode** (`24.14` vs `20.15 tok/s`) over `-ncmoe 24` while staying **100% on GPU**.
* **32K context (`1,744 MiB` KV cache)** runs cleanly on 8 GB VRAM by keeping `256 MiB` of global KV layers in GDDR6 and offloading `1,488 MiB` to zero-fault `SetAccessedBy(GPU)` UVM Host RAM.

---

## How It Works (`patches/ggml-cuda-uvm-actrs.patch`)

1. **Zero-Fault PTE Mapping & Access Counters:** Calls `cudaMemAdvise(..., cudaMemAdviseSetAccessedBy, gpuLoc)` on managed allocations for direct PCIe reads (13.4 GB/s measured) and hardware access-counter tracking.
2. **Looped-MoE Tiering:** Prefetches dense weights (`1.3 GiB`) and 3×-looped middle layers (`blk.6..17`, `5.0 GiB`) to GDDR6 (`PreferredLocation(GPU)`), while populating cold single-pass outer experts directly into Host RAM via CPU `memcpy` aligned inward to 64 KiB GPU pages.
3. **KV-Cache UVM Offloading:** Budgets hot KV layers up to `GGML_CUDA_UVM_KV_VRAM_MIB` in VRAM and places overflow KV layers/tails in Host-backed `SetAccessedBy(GPU)` UVM (cleared on CPU to avoid VRAM spikes).
4. **Live VRAM Watermark:** Enforces `GGML_CUDA_UVM_MIN_FREE_MIB` via `cudaMemGetInfo()` during loading so device memory never saturates.

---

## Quick Start

```bash
# 1. Patch & build llama.cpp (commit 0f8f3d7)
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp && git apply /path/to/llama-cuda-uvm/patches/ggml-cuda-uvm-actrs.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON
cmake --build build --config Release -j 6 --target llama-bench llama-cli llama-server

# 2. Run 100%-GPU UVM benchmarks (with live VRAM telemetry)
MODEL=/path/to/Inkling-2-Mini-UD-IQ3_XXS.gguf ./scripts/run_actrs_experiments.sh

# 3. Optional: enable kernel hardware access-counter migration on non-ATS PCIe Linux
sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm uvm_perf_access_counter_migration_enable=1 uvm_perf_access_counter_threshold=64
```

### Files
* [`patches/ggml-cuda-uvm-actrs.patch`](patches/ggml-cuda-uvm-actrs.patch) — `ggml-cuda.cu` patch for UVM Access-Counter weight & KV-cache offloading.
* [`probes/test_uvm_actrs.cu`](probes/test_uvm_actrs.cu) — Standalone CUDA UVM / HMM / Access-Counter & PCIe bandwidth probe.
* [`scripts/run_actrs_experiments.sh`](scripts/run_actrs_experiments.sh) — Benchmark suite with 0.5s `nvidia-smi` VRAM sampling.
