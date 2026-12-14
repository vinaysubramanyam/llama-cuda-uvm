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

---

## Memory Placement, Page Migration & Critical Path

![UVM Placement, Page Migration & Critical Path](assets/uvm_placement_migration.svg)

### Host vs Device Memory Placement
* **Device GDDR6 VRAM (256 GB/s, `PreferredLocation = GPU`):** Holds dense/attention weights (`1.30 GiB`), the 12 3×-looped middle MoE layers (`blk.6..17`, `5.00 GiB` = 75% of logical depth), hot global KV cache (`256 MiB`), VMM compute scratch (`~560 MiB`), and **0.5–1.5 GiB of reserved free VRAM headroom** enforced live via `cudaMemGetInfo()`.
* **Host DDR5 RAM (`SetAccessedBy = GPU0`, CPU-populated at load):** Holds the 12 single-pass outer MoE layers (`blk.0..5, 18..23`, `4.78 GiB`, aligned inward to 64 KiB GPU pages) and overflow 32K KV-cache tails (`1.49 GiB`), consuming **0 MiB VRAM** during model load and KV `clear()`.

### How the Critical Path Stays Free (vs In Use)
* **Critical Path FREE (Loop Compute & Async Migration):**
  * Pre-mapping Host tensors via `cudaMemAdviseSetAccessedBy(GPU0)` eliminates replayable GPU page faults from the SM execution path.
  * Dense weights, hot KV cache, and all 36 looped-layer passes (`3 × 12` middle layers) run continuously on GPU SMs at full **256 GB/s GDDR6** with no CPU↔GPU graph splits or sync barriers.
  * When hardware Access Counters cross `uvm_perf_access_counter_threshold`, `nvidia_uvm` schedules 64 KiB / 2 MiB page promotions on the **asynchronous DMA Copy Engine (CE)** into the free VRAM headroom—overlapped off the SM compute critical path.
* **Critical Path IN USE (PCIe Read Latency on Cold Outer Experts):**
  * During the 12 single-pass outer MoE layers (`blk.0..5, 18..23`), GPU warps read the `8 / 128` (`6.25%`) active expert weights directly over PCIe 4.0 x8 (`13.4 GB/s` measured). That remote PCIe read sits on the critical path of those outer layers (~18 ms/token total), which sets the ~24.1 tok/s ceiling on a PCIe 4.0 x8 laptop.

---

## Why UVM + Access Counters Is Better vs Worse

| Where UVM + Access Counters Is **Better** | Where UVM + Access Counters Is **Worse** |
| :--- | :--- |
| **100% GPU execution & unbroken CUDA graphs:** Beats generic `-ncmoe 24` by **+50.5% prefill** (`347.0` vs `230.6 tok/s`) and **+19.8% decode** (`24.14` vs `20.15 tok/s`) with zero CPU compute threads. | **PCIe 4.0 x8 bandwidth ceiling vs local CPU DDR5:** On a mobile RTX 4060 (13.4 GB/s PCIe vs ~65 GB/s dual-channel DDR5), hybrid `-ot` CPU execution of outer MoE experts is faster on decode (**35.67 vs 24.14 tok/s**). |
| **Seamless long-context KV cache scaling:** Runs **32K context (`1,744 MiB` KV)** cleanly on an 8 GB GPU (`1,329 MiB` VRAM free) with zero manual KV-layer splits. | **Non-ATS Linux kernel default:** On x86_64 PCIe systems without ATS/C2C, `nvidia_uvm` defaults `uvm_perf_access_counter_migration_enable=-1` (off); enabling hardware hot-page migration requires a root `modprobe` override. |
| **Fine-grained sparse MoE reads:** GPU `mul_mat_id` fetches only the `6.25%` active experts over PCIe without migrating whole 400 MiB layer tensors. | **VRAM headroom tax:** Reserving 0.5–1.5 GiB of free VRAM for migration headroom and scratch leaves slightly less static VRAM than tight manual `-ot` tuning. |
| **Scales with interconnect speed:** On PCIe 5.0 x16 (~64 GB/s) or Grace Hopper/Blackwell NVLink-C2C (~900 GB/s with native ATS), zero-fault UVM + Access Counters directly closes the gap with local VRAM. | **Page-granularity mismatch:** Hardware migration operates on 64 KiB / 2 MiB chunks, so randomly routed cold experts should stay Host-preferred (`PIN_COLD_HOST=1`) to avoid migrating unused neighbor experts. |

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
