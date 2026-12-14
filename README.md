# llama-cuda-uvm

CUDA Unified Virtual Memory (UVM), [Access-Counter](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html#um-access-counters) tiering, and **Async Copy Engine (CE) + GDDR6 LRU Expert Caching** for `llama.cpp` — enabling **100% GPU execution (`-ngl 99`)** of oversubscribed MoE models on an 8 GB VRAM GPU with bounded VRAM usage.

---

## Performance & GPU Power Results

Tested on **RTX 4060 Laptop 8 GB** (`sm_89`, **PCIe 4.0 x8** ~12.5 GB/s, 70W TGP, 2 hardware Copy Engines) + **Ryzen 7 7840HS** (14 GiB RAM) running **Inkling 2 Mini** (`UD-IQ3_XXS`, **26.07B** looped MoE, **10.85 GiB** weights).

![Performance & Power Comparison](assets/perf_comparison.svg)

| Technique | Backend | Prefill (`pp512`) | Decode (`tg128`) | Active GPU Power | Peak VRAM (Min Free) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **UVM `actrs` Guided (SM)** (`5.8 GiB`) | 100% GPU (`-ngl 99`) | 301.67 tok/s | 21.15 tok/s | 38.8 W | 6,340 / 8,188 MiB (1,549 MiB) |
| **UVM `actrs` Max-Fit (SM)** (`14/24` lyrs) | 100% GPU (`-ngl 99`) | 347.03 tok/s | 24.14 tok/s | 41.3 W | 7,364 / 8,188 MiB (525 MiB) |
| **UVM `actrs` + Async CE + 768M LRU** | **100% GPU (`-ngl 99`)** | **548.03 tok/s** | **24.42 tok/s** | **43.1 W** | **7,322 / 8,188 MiB (567 MiB)** |
| **UVM `actrs` 32K KV Offload (`-c 32768`)** | 100% GPU (`-ngl 99`) | Served (1,744 MiB KV) | Served | — | 6,560 / 8,188 MiB (1,329 MiB) |
| *Ref: Generic CPU-MoE (`-ncmoe 24`)* | Hybrid GPU+CPU | 230.59 tok/s | 20.15 tok/s | 31.7 W | < 3,000 MiB (> 4,800 MiB) |
| *Ref: Selective `-ot` (`blk.0..5,18..23=CPU`)* | Hybrid GPU+CPU | 528.56 tok/s | 35.67 tok/s | 45.8 W | ~7,100 MiB (~780 MiB) |

### 65s+ Sustained Multi-Domain Public MoE Benchmark
Continuous 65s+ runs cycling interleaved prompts from **MMLU-Pro** (all 14 subjects), **HumanEval** (Python), and **GSM8K** (math reasoning) at `-c 16384` to exercise all 128 MoE experts (`scripts/run_sustained_moe_bench.py`):

![65s+ Sustained Multi-Domain MoE Benchmark](assets/sustained_moe_bench.svg)

| Configuration (`-c 16384`) | Backend | Duration | Domains / Reqs | Avg Prefill | Avg Decode | Sustained GPU Power | Peak VRAM (Min Free) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **UVM Dynamic AC (SM Zero-Copy)** | 100% GPU | 67.2 s | 6 domains / 6 reqs | 103.7 tok/s | 15.25 tok/s | 32.7 W (56 °C) | 6,444 / 8,188 MiB (1,445 MiB) |
| **UVM Max-Fit 14/24 (SM Zero-Copy)** | 100% GPU | 70.3 s | 7 domains / 7 reqs | 132.1 tok/s | 16.80 tok/s | 36.8 W (55 °C) | 7,338 / 8,188 MiB (551 MiB) |
| **UVM Async CE + 640M LRU (`USE_CE=1`)** | **100% GPU** | **68.6 s** | **9 domains / 9 reqs** | **199.4 tok/s** | **22.11 tok/s** *(74.7% hit)* | **42.2 W (57 °C)** | **7,322 / 8,188 MiB (567 MiB)** |
| **Hybrid Selective `-ot` (10/12 looped)** | GPU + CPU | 68.3 s | 12 domains / 12 reqs | **210.5 tok/s** | **31.02 tok/s** | 46.9 W (61 °C, +CPU) | 7,220 / 8,188 MiB (669 MiB) |

* **UVM + Async CE vs Hybrid Selective `-ot`:**
  * **Prefill:** UVM + Async CE **beats** Hybrid `-ot` on `pp512` (**548.0 vs 528.6 tok/s**, +3.7%) and nearly matches it on 65s+ sustained mixed-length prompts (**199.4 vs 210.5 tok/s** avg; **308.6 vs 309.6 tok/s** on the 453-token History prompt) using **0% CPU compute**.
  * **Decode:** Hybrid `-ot` is still faster on decode (**35.67 vs 24.42 tok/s** on `tg128`; **31.02 vs 22.11 tok/s** sustained) because the Ryzen 7840HS reads cold outer experts from local dual-channel DDR5 (~65 GB/s) vs the RTX 4060's PCIe 4.0 x8 link (~12.5 GB/s) on the 25.3% CE cache misses.
  * **Context scaling:** At `-c 16384`, Hybrid `-ot` had to drop from 12/12 to 10/12 looped layers to fit 8 GB VRAM, whereas UVM + Async CE kept all **12/12 looped layers** in VRAM and scales cleanly to **32K context** (`1,329 MiB` free VRAM).

---

## Memory Placement, Page Migration & Critical Path

![UVM Placement, Page Migration & Critical Path](assets/uvm_placement_migration.svg)

### Host vs Device Memory Placement
* **Device GDDR6 VRAM (612 GB/s measured, `PreferredLocation = GPU`):** Holds dense/attention weights (`1.30 GiB`), the 12 3×-looped middle MoE layers (`blk.6..17`, `5.00 GiB` = 75% of logical depth), hot global KV cache (`256 MiB`), the **Async Copy Engine LRU Expert Cache** (`640–768 MiB` = 320–384 × 2 MiB slots), VMM scratch, and **>= 450–1,500 MiB of free VRAM headroom** enforced live via `cudaMemGetInfo()`.
* **Host DDR5 RAM (`SetAccessedBy = GPU0`, CPU-populated at load):** Holds the 12 single-pass outer MoE layers (`blk.0..5, 18..23`, `4.78 GiB`, aligned inward to 64 KiB GPU pages) and overflow 32K KV-cache tails (`1.49 GiB`), consuming **0 MiB VRAM** at model load and KV `clear()`.

### Two Distinct Offloading Mechanisms in This Repo

1. **UVM `SetAccessedBy` / Hardware Access-Counter Path (`USE_CE=0` & Overflow KV Cache):**
   * Allocates weights/KV in `cudaMallocManaged` with `cudaMemAdviseSetAccessedBy(GPU0)` to create zero-fault GPU PTEs and opt into CUDA UVM Access-Counter tracking.
   * **Kernel driver note:** On non-ATS PCIe x86_64 Linux, `nvidia_uvm` defaults `uvm_perf_access_counter_migration_enable=-1` (disabled in `uvm_gpu_access_counters.c`). Without reloading `nvidia_uvm` with `uvm_perf_access_counter_migration_enable=1` (or running on an ATS/Grace system), hardware Access Counters do **not** migrate pages—they serve direct zero-fault PCIe reads (`11.7–12.5 GB/s`).
2. **Userspace Software LRU + Async Copy Engine (`GGML_CUDA_UVM_USE_CE=1`):**
   * **Does not use GPU hardware Access Counters** to move cold MoE weights. Instead, `ggml_cuda_mul_mat_id` inspects the routed `ids`, checks a userspace **software LRU cache** (`ggml_cuda_ce_expert_cache`), and explicitly DMAs missing 1.4–1.9 MiB expert slices via `cudaMemcpyAsync` on a dedicated `cudaStreamNonBlocking` **Copy Engine stream (`ce_stream`)** into a `cudaMalloc` GDDR6 cache (`640–768 MiB`, 320–384 slots).
   * Because the software LRU operates at exact expert granularity (rather than coarse 64 KiB/2 MiB pages after `N` hits), it achieves a **74.7% sustained hit rate** across 9 domains without needing root `modprobe` or ATS hardware, pushing `pp512` to **548.0 tok/s**.

### Critical Path: Free vs In Use
* **Critical Path FREE:** Dense layers, hot KV cache, all 36 looped-layer passes (`3 × 12` middle layers), and **74.7% of outer expert lookups (CE LRU hits)** execute strictly on GPU SMs at local GDDR6 speed with zero page faults and zero CPU syncs. Hardware Access-Counter migrations also run asynchronously on the Copy Engine off the SM critical path.
* **Critical Path IN USE:** On outer-layer CE cache misses (`25.3%` of lookups), `compute_stream` waits on `ev_ce_done` while `ce_stream` DMAs the 1.4–1.9 MiB expert slice over PCIe 4.0 x8 (~0.15 ms/slice).

---

## Why UVM + Access Counters + CE Is Better vs Worse

| Where UVM + Access Counters + CE Is **Better** | Where It Is **Worse** |
| :--- | :--- |
| **100% GPU execution & top prefill:** **548.0 tok/s** `pp512` (beats both `-ncmoe 24` at 230.6 and hybrid `-ot CPU` at 528.6) with zero CPU compute threads. | **PCIe 4.0 x8 decode ceiling vs local DDR5 CPU:** On a mobile x8 link (~12.5 GB/s vs ~65 GB/s DDR5), hybrid `-ot` CPU execution of outer MoE experts still wins pure decode (**35.67 vs 24.42 tok/s**). |
| **Seamless 32K+ KV cache scaling:** Runs **32K context (`1,744 MiB` KV)** cleanly on 8 GB VRAM (`1,329 MiB` free) with zero manual KV splits. | **Non-ATS Linux kernel default:** On x86_64 PCIe systems without ATS/C2C, `nvidia_uvm` defaults `uvm_perf_access_counter_migration_enable=-1` (off); hardware migration requires a `modprobe` override. |
| **Exploits Zipfian MoE locality via CE LRU:** **74.7% hit rate** across 9 diverse domains cuts PCIe traffic ~4× over raw zero-copy. | **Host `ids` read disables CUDA graphs on cold layers:** CE staging reads the 32-byte `ids` tensor per cold `MUL_MAT_ID` call (hot layers remain unaffected). |
| **Scales with interconnect bandwidth:** On PCIe 5.0 x16 (~64 GB/s) or Grace Hopper/Blackwell NVLink-C2C (~900 GB/s with native ATS), CE + UVM closes the decode gap with local VRAM. | **VRAM budget tradeoff:** Reserving 640–768 MiB for the CE LRU cache + 450+ MiB free VRAM headroom requires slightly more careful budgeting on 8 GB cards. |

---

## Quick Start

```bash
# 1. Patch & build llama.cpp (commit 0f8f3d7)
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp && git apply /path/to/llama-cuda-uvm/patches/ggml-cuda-uvm-actrs.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON
cmake --build build --config Release -j 6 --target llama-bench llama-cli llama-server

# 2. Run 100%-GPU Async Copy Engine (CE) + UVM benchmark
GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_UVM_ACCESS_COUNTERS=1 \
GGML_CUDA_UVM_USE_CE=1 GGML_CUDA_UVM_CE_CACHE_MIB=768 \
GGML_CUDA_UVM_VRAM_BUDGET_MIB=6450 GGML_CUDA_UVM_MIN_FREE_MIB=450 \
./build/bin/llama-bench -m /path/to/Inkling-2-Mini-UD-IQ3_XXS.gguf -ngl 99 -p 512 -n 128

# 3. Run 65s+ sustained multi-domain public benchmark (MMLU-Pro + HumanEval + GSM8K)
GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_UVM_ACCESS_COUNTERS=1 \
GGML_CUDA_UVM_USE_CE=1 GGML_CUDA_UVM_CE_CACHE_MIB=640 \
GGML_CUDA_UVM_VRAM_BUDGET_MIB=6450 GGML_CUDA_UVM_MIN_FREE_MIB=450 \
python3 scripts/run_sustained_moe_bench.py --name UVM-AsyncCE --duration 65 --out /tmp/sustained_ce.json
```

### Files
* [`patches/ggml-cuda-uvm-actrs.patch`](patches/ggml-cuda-uvm-actrs.patch) — `ggml-cuda.cu` patch (UVM Access-Counter tiering + Async Copy Engine `ce_stream` LRU cache + KV offloading + live VRAM guard).
* [`scripts/run_sustained_moe_bench.py`](scripts/run_sustained_moe_bench.py) — 65s+ sustained multi-domain benchmark runner (`MMLU-Pro`, `HumanEval`, `GSM8K`) with 0.5s `nvidia-smi` VRAM/power/temp telemetry.
* [`scripts/run_actrs_experiments.sh`](scripts/run_actrs_experiments.sh) — `llama-bench` experiment suite with VRAM telemetry.
* [`probes/test_uvm_actrs.cu`](probes/test_uvm_actrs.cu) — Standalone CUDA UVM / HMM / Access-Counter & PCIe bandwidth probe.
