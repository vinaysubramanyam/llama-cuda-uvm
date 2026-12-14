# llama-cuda-uvm

CUDA Unified Virtual Memory (UVM), [Access-Counter](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html#um-access-counters) tiering, and **Async Copy Engine (CE) + Software Access-Counter (AC-CRF) GDDR6 Expert Caching with CE/SM Overlap** for `llama.cpp` — enabling **100% GPU execution (`-ngl 99`)** of oversubscribed MoE models on an 8 GB VRAM GPU with bounded VRAM usage.

---

## Performance & GPU Power Results

Tested on **RTX 4060 Laptop 8 GB** (`sm_89`, **PCIe 4.0 x8** ~12.5 GB/s, 70W TGP, 2 hardware Copy Engines) + **Ryzen 7 7840HS** (14 GiB RAM) running **Inkling 2 Mini** (`UD-IQ3_XXS`, **26.07B** looped MoE, **10.85 GiB** weights).

![Performance & Power Comparison](assets/perf_comparison.svg)

| Technique | Backend | Prefill (`pp512`) | Decode (`tg128`) | Active GPU Power | Peak VRAM (Min Free) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **UVM `actrs` Guided (SM)** (`5.8 GiB`) | 100% GPU (`-ngl 99`) | 301.67 tok/s | 21.15 tok/s | 38.8 W | 6,340 / 8,188 MiB (1,549 MiB) |
| **UVM `actrs` Max-Fit (SM)** (`14/24` lyrs) | 100% GPU (`-ngl 99`) | 347.03 tok/s | 24.14 tok/s | 41.3 W | 7,364 / 8,188 MiB (525 MiB) |
| **UVM CE v1 (LRU, 768M)** | 100% GPU (`-ngl 99`) | 548.03 tok/s | 24.42 tok/s | 43.1 W | 7,322 / 8,188 MiB (567 MiB) |
| **UVM CE v2 (AC-CRF + Overlap, 768M)** | **100% GPU (`-ngl 99`)** | **564.62 tok/s** | **25.47 tok/s** | **44.8 W** | **7,322 / 8,188 MiB (567 MiB)** |
| **UVM 32K KV Offload (`-c 32768`)** | 100% GPU (`-ngl 99`) | Served (1,744 MiB KV) | Served | — | 6,560 / 8,188 MiB (1,329 MiB) |
| *Ref: Generic CPU-MoE (`-ncmoe 24`)* | Hybrid GPU+CPU | 230.59 tok/s | 20.15 tok/s | 31.7 W (+CPU) | < 3,000 MiB (> 4,800 MiB) |
| *Ref: Selective `-ot` (`blk.0..5,18..23=CPU`)* | Hybrid GPU+CPU | 528.56 tok/s | **35.67 tok/s** | 45.8 W (+CPU) | ~7,100 MiB (~780 MiB) |

### 65s+ Sustained Multi-Domain Public MoE Benchmark
Continuous 65s+ runs cycling interleaved prompts from **MMLU-Pro** (all 14 subjects), **HumanEval** (Python), and **GSM8K** (math reasoning) at `-c 16384` to exercise all 128 MoE experts (`scripts/run_sustained_moe_bench.py`):

![65s+ Sustained Multi-Domain MoE Benchmark](assets/sustained_moe_bench.svg)

| Configuration (`-c 16384`) | Backend | Duration | Domains / Reqs | Avg Prefill | Avg Decode | Sustained GPU Power | Peak VRAM (Min Free) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **UVM Dynamic AC (SM Zero-Copy)** | 100% GPU | 67.2 s | 6 domains / 6 reqs | 103.7 tok/s | 15.25 tok/s | 32.7 W (56 °C) | 6,444 / 8,188 MiB (1,445 MiB) |
| **UVM Max-Fit 14/24 (SM Zero-Copy)** | 100% GPU | 70.3 s | 7 domains / 7 reqs | 132.1 tok/s | 16.80 tok/s | 36.8 W (55 °C) | 7,338 / 8,188 MiB (551 MiB) |
| **UVM CE v1 (LRU, 640M)** | 100% GPU | 68.6 s | 9 domains / 9 reqs | 199.4 tok/s | 22.11 tok/s *(74.7% hit)* | 42.2 W (57 °C) | 7,322 / 8,188 MiB (567 MiB) |
| **UVM CE v2 (AC-CRF + Overlap, 640M)** | **100% GPU** | **67.9 s** | **9 domains / 9 reqs** | **213.0 tok/s** | **22.19 tok/s** *(73.1% hit)* | **38.6 W (57 °C)** | **7,322 / 8,188 MiB (567 MiB)** |
| **Hybrid Selective `-ot` (10/12 looped)** | GPU + CPU | 68.3 s | 12 domains / 12 reqs | 210.5 tok/s | **31.02 tok/s** | 46.9 W (61 °C, +CPU) | 7,220 / 8,188 MiB (669 MiB) |

* **UVM CE v2 vs Hybrid Selective `-ot`:**
  * **Prefill:** **UVM CE v2 beats Hybrid `-ot` on BOTH `llama-bench` (`564.6 vs 528.6 tok/s`, +6.8%) AND 65s+ sustained multi-domain serving (`213.0 vs 210.5 tok/s` avg; `344.2 vs 309.6 tok/s` on the 453-token History prompt)** while running **100% on GPU (0% CPU load)** and using **8.3W less GPU power** (`38.6W` vs `46.9W + CPU`).
  * **Decode:** Hybrid `-ot` remains faster on pure decode (**35.67 vs 25.47 tok/s** on `tg128`; **31.02 vs 22.19 tok/s** sustained) because the Ryzen 7840HS reads cold outer experts from local dual-channel DDR5 (~65 GB/s) vs the RTX 4060's PCIe 4.0 x8 link (~12.5 GB/s) on CE cache misses.
  * **CE v2 vs CE v1 (`AC-CRF` + `down_exps` overlap):** Raised `llama-bench` hit rate from `35.5%` → **`39.0%`** (`51.50` vs `54.41 GiB` CE DMA), added **`15,360` zero-sync overlapped `down_exps` prefetches** during sustained serving, and lifted sustained prefill from `199.4` → **`213.0 tok/s`** (+6.8%) and `tg128` from `24.42` → **`25.47 tok/s`** (+4.3%).

---

## Memory Placement, Page Migration & Critical Path

![UVM Placement, Page Migration & Critical Path](assets/uvm_placement_migration.svg)

### Split Tiered Architecture (Don't Let Mechanisms Fight Over the Same Pages)
1. **Dense + 3×-Looped Middle Layers (`blk.6..17`, `6.30 GiB`) → Static VRAM (`PreferredLocation = GPU`):** Prefetched to GDDR6 (612 GB/s) so 75% of logical layer depth executes with zero PCIe traffic.
2. **Cold Outer MoE Experts (`blk.0..5, 18..23`, `4.78 GiB`) → Software Access-Counter (`AC-CRF`) + Async Copy Engine (`GGML_CUDA_UVM_USE_CE=1`, `PIN_WEIGHT_HOST=1`):**
   * **Does not use GPU hardware Access Counters** to move cold MoE weights (keeping `PreferredLocation = Host` prevents UVM from double-migrating experts already cached in VRAM).
   * Instead, `ggml_cuda_mul_mat_id` tracks decayed per-expert hit counts (`score = score * 2^(-age/256) + 1`), DMAs missing 1.4–1.9 MiB expert slices via `cudaMemcpyAsync` on a dedicated `cudaStreamNonBlocking` **Copy Engine stream (`ce_stream`)** into a `cudaMalloc` GDDR6 cache (`640–768 MiB`), and **overlaps `down_exps` CE DMA behind `gate_up_exps` + SwiGLU SM compute** (cutting D2H `ids` syncs in half).
3. **Overflow KV Cache (`-c 16384` / `32768`, `1.49 GiB`) → UVM `SetAccessedBy(GPU0)` + Unpinned Hardware Access-Counter Tier (`PIN_KV_HOST=0`):**
   * Active global KV layers (`256 MiB`) stay pinned in GDDR6; overflow KV tails stay unpinned in Host UVM with `SetAccessedBy(GPU0)` (zero-fault PCIe reads by default while `uvm_perf_access_counter_migration_enable=-1`, and ready for hardware Access-Counter hot-page promotion when `uvm_perf_access_counter_migration_enable=1` or on ATS systems).

### Critical Path: Free vs In Use
* **Critical Path FREE:** Dense layers, hot KV cache, all 36 looped-layer passes (`3 × 12`), **73–75% of sustained outer expert lookups (CE hits)**, and overlapped `down_exps` prefetches run without page faults or CPU compute syncs.
* **Critical Path IN USE:** On un-hidden outer-layer CE cache misses (`gate_up_exps` misses), `compute_stream` waits on `ev_ce_done` while `ce_stream` DMAs the 1.4–1.9 MiB slice over PCIe 4.0 x8 (~0.15 ms/slice).

---

## Why UVM + Access Counters + Async CE Is Better vs Worse

| Where It Is **Better** | Where It Is **Worse** |
| :--- | :--- |
| **Beats Hybrid `-ot` on prefill (0% CPU):** **564.6 vs 528.6 tok/s** `pp512` and **213.0 vs 210.5 tok/s** sustained (344.2 vs 309.6 on 453t prompts) at lower GPU power (`38.6W` vs `46.9W + CPU`). | **PCIe 4.0 x8 decode ceiling vs local DDR5 CPU:** On a mobile x8 link (~12.5 GB/s vs ~65 GB/s DDR5), hybrid `-ot` CPU execution of outer MoE experts still wins decode (**35.67 vs 25.47 tok/s** `tg128`; **31.02 vs 22.19 tok/s** sustained). |
| **Seamless 16K–32K context on 8 GB VRAM:** Keeps all **12/12 looped layers** at `-c 16384` and `-c 32768` (`567–1,329 MiB` free VRAM), where Hybrid 12/12 must drop layers to fit. | **Non-ATS Linux kernel default:** Hardware Access-Counter migration on overflow KV requires `uvm_perf_access_counter_migration_enable=1` (`modprobe`) or ATS/C2C hardware. |
| **Exact expert-boundary caching + overlap:** Software `AC-CRF` + `down_exps` CE/SM overlap achieves 73–75% sustained hit rate and cuts `ids` syncs by 50%. | **Host `ids` read disables CUDA graphs on cold layers:** CE staging reads the 32-byte `ids` tensor once per cold MoE layer (`gate_up` + `down` share one read). |
| **Scales with interconnect speed:** On PCIe 5.0 x16 (~64 GB/s) or Grace Hopper/Blackwell NVLink-C2C (~900 GB/s), CE + UVM closes the decode gap with local VRAM. | **VRAM budget tradeoff:** Reserving 640–768 MiB for the CE cache + 450+ MiB free VRAM headroom requires tuning budgets on 8 GB cards. |

---

## Bottleneck Analysis: Why Hybrid `-ot` Still Leads Decode

On **prefill**, compute dominates over weight fetches, so 100%-GPU **UVM CE v2** beats Hybrid `-ot` (`564.6 vs 528.6 tok/s` `pp512`; `213.0 vs 210.5 tok/s` sustained). On **decode (`batch=1`)**, execution is strictly memory-bandwidth bound on the 12 cold outer layers (`~310 MiB` active weights/token):

| Per-Token Decode Component | Hybrid `-ot CPU` (12/12) | 100% GPU CE v2 (`tg128`) | 100% GPU CE v2 (65s `-c 16384`) |
| :--- | :---: | :---: | :---: |
| Dense + 36× looped middle passes (GDDR6) | ~21.0 ms | ~20.0 ms | ~21.0 ms |
| Cold outer MoE weights (`310 MiB` active) | **~6–7 ms** *(DDR5 ~65 GB/s)* | **~19.3 ms** *(61% miss = 189 MiB @ 9.8 GB/s)* | **~8.5 ms** *(27% miss = 83 MiB @ 9.8 GB/s)* |
| Overflow KV cache reads over PCIe | 0 ms *(all in VRAM)* | 0 ms *(small ctx)* | **~14–15 ms** *(~600 MiB KV in Host)* |
| **Total latency → Measured `tok/s`** | **~28 ms → `35.67 tok/s`** | **~39.3 ms → `25.47 tok/s`** | **~45.0 ms → `22.19 tok/s`** |

**Root bottlenecks on this laptop:**
1. **PCIe 4.0 x8 (~9.8–11.7 GB/s) vs local dual-channel DDR5 (~65 GB/s):** ~5.5× bandwidth gap on CE cache misses.
2. **Decode compute vs DMA ratio (~18×):** At `batch=1`, `gate_up_exps` SM compute takes ~40 µs on 612 GB/s GDDR6 while `down_exps` CE DMA takes ~750 µs over PCIe x8—so `compute_stream` still waits on `ev_pf_done` during decode (whereas prefill hides it).
3. **Pageable UVM Host DMA penalty:** `cudaMemcpyAsync` from Host-resident `cudaMallocManaged` measured **9.79 GB/s** vs **11.72 GB/s** from page-locked `cudaMallocHost` (-17%).
4. **Host-resident KV cache at `-c 16384`:** Weight caching already hit **73–75%** (~8.5 ms/token), but `KV_VRAM_MIB=256` left ~600 MiB of F16 KV cache in Host RAM (~14 ms/token extra PCIe reads).

### Next Steps to Close or Flip the Decode Gap
1. **Quantized KV cache (`-ctk q8_0 -ctv q8_0` / `q4_0`):** Keeps 100% of 16K–32K KV cache inside 256–384 MiB GDDR6, eliminating the ~14 ms/token KV PCIe penalty in sustained serving.
2. **Pinned Host (`cudaMallocHost`) backing for cold MoE experts:** Recovers +20% CE DMA bandwidth (`9.79 → 11.72 GB/s`) while keeping overflow KV in UVM.
3. **Speculative decoding (`DSpark` / draft batch=4–8):** Verifying 4–8 draft tokens per forward pass amortizes each PCIe expert transfer across multiple tokens, turning decode into mini-prefill where 100%-GPU CE beats CPU.
4. **Higher-bandwidth interconnects (PCIe 5.0 x16 ~64 GB/s or NVLink-C2C ~900 GB/s):** Drops the `189 MiB` miss transfer from **19.3 ms → 2.9 ms** (PCIe 5.0) or **0.2 ms** (C2C), flipping decode decisively to 100%-GPU CE + UVM.

---

## Quick Start

```bash
# 1. Patch & build llama.cpp (commit 0f8f3d7)
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp && git apply /path/to/llama-cuda-uvm/patches/ggml-cuda-uvm-actrs.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON
cmake --build build --config Release -j 6 --target llama-bench llama-cli llama-server

# 2. Run 100%-GPU Async CE v2 (AC-CRF + down_exps Overlap + Split KV/Weight Policy)
GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_UVM_ACCESS_COUNTERS=1 \
GGML_CUDA_UVM_USE_CE=1 GGML_CUDA_UVM_CE_AC_EVICT=1 GGML_CUDA_UVM_CE_OVERLAP=1 \
GGML_CUDA_UVM_CE_CACHE_MIB=768 GGML_CUDA_UVM_PIN_WEIGHT_HOST=1 GGML_CUDA_UVM_PIN_KV_HOST=0 \
GGML_CUDA_UVM_VRAM_BUDGET_MIB=6450 GGML_CUDA_UVM_MIN_FREE_MIB=450 \
./build/bin/llama-bench -m /path/to/Inkling-2-Mini-UD-IQ3_XXS.gguf -ngl 99 -p 512 -n 128

# 3. Run 65s+ sustained multi-domain public benchmark (MMLU-Pro + HumanEval + GSM8K)
GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_UVM_ACCESS_COUNTERS=1 \
GGML_CUDA_UVM_USE_CE=1 GGML_CUDA_UVM_CE_AC_EVICT=1 GGML_CUDA_UVM_CE_OVERLAP=1 \
GGML_CUDA_UVM_CE_CACHE_MIB=640 GGML_CUDA_UVM_PIN_WEIGHT_HOST=1 GGML_CUDA_UVM_PIN_KV_HOST=0 \
GGML_CUDA_UVM_VRAM_BUDGET_MIB=6450 GGML_CUDA_UVM_MIN_FREE_MIB=450 \
python3 scripts/run_sustained_moe_bench.py --name UVM-CE-v2 --duration 65 --out /tmp/sustained_ce_v2.json
```

### Files
* [`patches/ggml-cuda-uvm-actrs.patch`](patches/ggml-cuda-uvm-actrs.patch) — `ggml-cuda.cu` patch (split KV/weight UVM policy + Async CE `ce_stream` + `AC-CRF` eviction + `down_exps` CE/SM overlap + live VRAM guard).
* [`scripts/run_sustained_moe_bench.py`](scripts/run_sustained_moe_bench.py) — 65s+ sustained multi-domain benchmark runner (`MMLU-Pro`, `HumanEval`, `GSM8K`) with 0.5s `nvidia-smi` VRAM/power/temp telemetry.
* [`scripts/run_actrs_experiments.sh`](scripts/run_actrs_experiments.sh) — `llama-bench` experiment suite with VRAM telemetry.
* [`probes/test_uvm_actrs.cu`](probes/test_uvm_actrs.cu) — Standalone CUDA UVM / HMM / Access-Counter & PCIe bandwidth probe.
