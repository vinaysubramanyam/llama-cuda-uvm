# llama-cuda-uvm: CUDA Unified Memory & Access-Counter Offloading for `llama.cpp`

Experimental `ggml-cuda` patch, hardware probes, and benchmarks evaluating **CUDA Unified Virtual Memory (UVM)** and **Access-Counter Migration** ([NVIDIA CUDA Programming Guide — Access Counters](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html#um-access-counters)) for **100% GPU-resident compute (`-ngl 99`)** with **model weight and KV-cache offloading** on an 8 GB VRAM laptop GPU.

---

## 1. Hardware & Testbed

| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace `sm_89`, 70W TGP, **8,188 MiB VRAM**, 256 GB/s GDDR6, PCIe 4.0 x8 ~13.4 GB/s measured) |
| **CPU / RAM** | AMD Ryzen 7 7840HS (8C/16T) · 14 GiB usable DDR5 RAM (+ 30 GiB NVMe swap) |
| **OS / Driver / CUDA** | Ubuntu 26.04.1 LTS (Kernel `7.0.0-44-generic`) · Driver `615.71.09` · CUDA `13.3` (UMD `13.4`) |
| **Model** | **Inkling 2 Mini** (`unsloth/Inkling-2-Mini-GGUF`, `Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS`) — **26.07B total / ~3.4B–5.4B active** looped MoE (24 physical layers, middle layers `blk.6..17` loop **3×** per token = 48 logical layer applications; **10.85 GiB** on disk) |
| **Upstream Base** | `ggml-org/llama.cpp` commit `0f8f3d7` (built with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON`) |

### Model Memory Footprint Breakdown (`UD-IQ3_XXS`)
* **Non-expert weights** (`token_embd`, `output`, attention, routers, norms, loop controllers): **`1,301.7 MiB`**
* **12 looped middle MoE layers** (`blk.6..17`, executed **3× per token**): **`5,001.6 MiB`**
* **12 outer single-pass MoE layers** (`blk.0..5`, `blk.18..23`, executed **1× per token**): **`4,780.0 MiB`**
* **32K context KV cache** across 48 logical layers (`8` global layers × 128 MiB + `40` sliding-window layers × 18 MiB): **`1,744 MiB`**

Total weights (`11.08 GiB`) + 32K KV cache (`1.74 GiB`) + compute scratch (`~563 MiB`) = **`~13.4 GiB`** on an **8.0 GiB** GPU.

---

## 2. Architecture & Implementation (`patches/ggml-cuda-uvm-actrs.patch`)

Stock `llama.cpp` with `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` calls bare `cudaMallocManaged()` with **no `cudaMemAdvise` hints**, no VRAM budget, and copies all 11+ GiB via `cudaMemcpyHostToDevice` / GPU batch-copy kernels—immediately saturating 100% of VRAM and deadlocking in replayable page-fault thrashing (`> 180s` hang on `pp512`).

Our patch in `ggml/src/ggml-cuda/ggml-cuda.cu` adds opt-in UVM Access-Counter & tiered memory management (`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_UVM_ACCESS_COUNTERS=1`):

1. **Zero-Fault GPU PTE Mapping & Access-Counter Registration (`cudaMemAdviseSetAccessedBy`)**
   * Every `cudaMallocManaged` allocation immediately calls `cudaMemAdvise(..., cudaMemAdviseSetAccessedBy, gpuLoc)`.
   * Pre-establishes direct GPU page-table entries to Host-resident pages (eliminating replayable GPU page faults) and enables hardware Access-Counter tracking/migration per the NVIDIA `#um-access-counters` specification.
2. **VRAM-Budgeted Tiered Weight Placement (Looped-MoE Aware)**
   * Keeps dense weights (`1.3 GiB`) and 3×-looped middle MoE layers (`blk.6..17`, `5.0 GiB`) hot in GDDR6 via `cudaMemAdviseSetPreferredLocation(GPU)` + `cudaMemPrefetchAsync(..., GPU)`.
   * Places cold single-pass outer MoE experts (`blk.0..5`, `blk.18..23`, or any pattern via `GGML_CUDA_UVM_COLD_REGEX`) in Host RAM via direct CPU `memcpy()` during `set_tensor` / `set_tensor_n` (bypassing GPU batch-copy kernels so cold weights consume **0 MiB VRAM at load time**), aligned inward to 64 KiB GPU page boundaries so hot neighboring tensors are never demoted.
   * Supports both **Guided mode** (`GGML_CUDA_UVM_PIN_COLD_HOST=1`, setting `PreferredLocation(Host)` to prevent counterproductive eviction thrashing) and **Dynamic Access-Counter Pool mode** (`GGML_CUDA_UVM_PIN_COLD_HOST=0`, leaving `PreferredLocation` unset so hardware access counters can promote hot 64 KiB / 2 MiB pages into reserved free VRAM headroom).
3. **Live `cudaMemGetInfo` Free-VRAM Safety Watermark**
   * Enforces `GGML_CUDA_UVM_MIN_FREE_MIB` (default `1200 MiB`) dynamically inside `set_tensor` and `set_tensor_n`, demoting overflow tensors to Host UVM before VRAM can ever saturate or hang.
4. **UVM KV-Cache Offloading (`cache_k*` / `cache_v*`)**
   * Budgets active KV cache up to `GGML_CUDA_UVM_KV_VRAM_MIB` in GDDR6 (`PreferredLocation(GPU)` + `cudaMemPrefetchAsync`) and splits overflowing KV layers/tails into Host-backed `SetAccessedBy(GPU)` UVM ranges.
   * Updates `ggml_backend_cuda_buffer_clear()` to zero cold KV ranges on CPU `memset` instead of GPU `cudaMemsetAsync`, preventing VRAM blowout when initializing 32K–128K contexts.

---

## 3. Key Findings & Systems Insights

### Finding 1: Hardware Access Counter Migration Policy on Non-ATS PCIe Linux (`nvidia_uvm`)
Using `probes/test_uvm_actrs.cu`, we queried the RTX 4060 (`sm_89`) and inspected `/sys/module/nvidia_uvm/parameters/*`:
* `managedMemory = 1`, `concurrentManagedAccess = 1`, `pageableMemoryAccess (HMM) = 1`, `pageableMemoryAccessUsesHostPageTables (ATS) = 0`.
* `uvm_perf_access_counter_migration_enable = -1` (default), `uvm_perf_access_counter_threshold = 256`, `uvm_perf_map_remote_on_eviction = 1`.
* In NVIDIA's open kernel driver (`kernel-open/nvidia-uvm/uvm_gpu_access_counters.c`, `is_migration_enabled()`), `-1` **disables access-counter-triggered migrations by default on all non-ATS systems** (x86_64 PCIe without Grace C2C / ATS).
* Empirically confirmed by `probes/test_uvm_actrs.cu`: touching a 128 MiB `SetAccessedBy(GPU0)` Host buffer 512× on GPU streamed cleanly at **13.43 GB/s** (PCIe 4.0 x8 zero-copy, zero faults) with **0 MiB migrated** into VRAM while `uvm_perf_access_counter_migration_enable=-1`.
* To force-enable hardware access-counter hot-page migration on non-ATS PCIe Linux (requires root):
  ```bash
  sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm uvm_perf_access_counter_migration_enable=1 uvm_perf_access_counter_threshold=64
  # Or persistently in /etc/modprobe.d/nvidia-uvm.conf:
  # options nvidia-uvm uvm_perf_access_counter_migration_enable=1 uvm_perf_access_counter_threshold=64
  ```

### Finding 2: The `cudaMemAdviseSetReadMostly` Oversubscription Trap
Live 0.5s `nvidia-smi` telemetry exposed a critical CUDA UVM pitfall when `GGML_CUDA_UVM_READ_MOSTLY=1` was applied to cold Host-backed weights:
* At `t = 10.0s` (after model load): VRAM stood cleanly at **`5,874 / 8,188 MiB`** (`2,015 MiB` free).
* At `t = 14.0s–16.0s` (first forward pass): VRAM jumped from `6,002` → `6,940` → **`7,882 / 8,188 MiB`** (`7 MiB` free!) and hung in eviction thrashing.
* **Why:** `cudaMemAdviseSetReadMostly` instructs CUDA UVM to create **read-only local VRAM duplicates** whenever the GPU reads a Host page—**overriding `PreferredLocation(Host)` and `SetAccessedBy(GPU)`**.
* Setting `GGML_CUDA_UVM_READ_MOSTLY=0` (now the default in our patch) immediately eliminated the duplication storm: VRAM stayed rock-solid at **`6,340 / 8,188 MiB`** (`1,549 MiB` free) and completed cleanly in 33 seconds.

### Finding 3: `ggml_backend_buffer_set_usage(WEIGHTS)` Timing in `llama.cpp`
`llama.cpp` calls `ggml_backend_alloc_ctx_tensors_from_buft()` (which invokes `init_tensor` on every weight tensor) **before** calling `ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS)`. Classifying non-compute, non-KV tensors during `init_tensor` (`usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE`) is required so weight placement advice applies before tensors are loaded.

---

## 4. Measured Benchmarks (RTX 4060 Laptop 8 GB · Inkling 2 Mini `UD-IQ3_XXS`)

All UVM experiments below run **100% on GPU (`-ngl 99`, zero CPU compute layers)** with live 0.5s `nvidia-smi` VRAM monitoring:

| Experiment / Configuration | Compute Backend | Prefill (`pp512`) | Decode (`tg128`) | Peak VRAM Used | Min Free VRAM | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Stock `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`** (no `cudaMemAdvise`) | 100% GPU (`-ngl 99`) | — | — | `~7,882 / 8,188 MiB` | `~7 MiB` | **Hung (>180s thrash)** |
| **UVM `actrs` w/ `READ_MOSTLY=1`** *(bug reproduction)* | 100% GPU (`-ngl 99`) | — | — | `7,882 / 8,188 MiB` | `7 MiB` | **Hung (VRAM dup trap)** |
| **Exp 1: UVM `actrs` Guided** (`5800 MiB` budget, `PIN_COLD_HOST=1`) | **100% GPU** (`-ngl 99`) | **301.67 tok/s** | **21.15 tok/s** | `6,340 / 8,188 MiB` | **`1,549 MiB`** | Clean (33s) |
| **Exp 3: UVM `actrs` Dynamic Pool** (`5800 MiB`, `PIN_COLD_HOST=0`) | **100% GPU** (`-ngl 99`) | **303.26 tok/s** | **21.14 tok/s** | `6,342 / 8,188 MiB` | **`1,547 MiB`** | Clean |
| **Exp 2: UVM `actrs` Tuned** (`6500 MiB`, 12/12 looped layers in VRAM) | **100% GPU** (`-ngl 99`) | **314.24 tok/s** | **22.36 tok/s** | `6,596 / 8,188 MiB` | **`1,293 MiB`** | Clean |
| **Exp 2B: UVM `actrs` Max-Fit** (`7150 MiB`, **14/24 layers in VRAM**) | **100% GPU** (`-ngl 99`) | **347.03 tok/s** | **24.14 tok/s** | `7,364 / 8,188 MiB` | **`525 MiB`** | Clean (Best 100% GPU) |
| **Exp 4: Long-Context KV + Weight UVM** (`d=8192`, `KV_VRAM=256 MiB`) | **100% GPU** (`-ngl 99`) | **206.56 tok/s** | **17.90 tok/s** (`tg64`) | `6,728 / 8,188 MiB` | **`1,161 MiB`** | Clean |
| **Exp 5: 32K Context KV + Weight UVM** (`-c 32768`, `1,744 MiB` KV total) | **100% GPU** (`-ngl 99`) | Served cleanly | Served cleanly | `6,560 / 8,188 MiB` | **`1,329 MiB`** | **Stock CUDA OOMed here!** |
| *Reference: Generic CPU-MoE (`-ncmoe 24`, no UVM)* | Hybrid GPU+CPU | 230.59 tok/s | 20.15 tok/s | < 3,000 MiB | > 4,800 MiB | Reference |
| *Reference: Manual `-ot` outer experts on CPU (`blk.0..5,18..23=CPU`)* | Hybrid GPU+CPU | 528.56 tok/s | 35.67 tok/s | ~7,100 MiB | ~780 MiB | OOMs at `-c 32768` |

### Why 100% GPU UVM Tops Out at ~24.1 tok/s vs Hybrid CPU-MoE at ~35.7 tok/s on This Laptop
* On this mobile RTX 4060, the PCIe 4.0 x8 link delivers **`13.4 GB/s`** for zero-copy GPU reads of the 10–12 outer MoE layers' active experts (`8/128 = 6.25%` of ~4.0 GiB ≈ `~250 MiB` per token → `~18.6 ms` PCIe transfer time, capping 100%-GPU decode at ~24 tok/s).
* By contrast, the Ryzen 7 7840HS CPU reads those same cold outer experts directly from local dual-channel DDR5 (`~65+ GB/s`).
* However, **100% GPU UVM + Access-Counter Offloading**:
  1. Beats generic `--cpu-moe` (`-ncmoe 24`: `20.15 tok/s` / `230.6 pp512`) on **both prefill (`+50%`, `347 tok/s`) and decode (`+20%`, `24.14 tok/s`)** while keeping 100% of compute on the GPU.
  2. Completely eliminates the **`>180s` hang** of stock `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`.
  3. Unlocks **32K+ context (`-c 32768`, `1,744 MiB` KV cache)** on an 8 GB GPU with **`1,329 MiB` free VRAM** where standard `cudaMalloc` fails with `out of memory`.
  4. On higher-bandwidth host-GPU interconnects (PCIe 5.0 x16 ~64 GB/s, NVLink-C2C Grace Hopper/Blackwell ~900 GB/s with hardware ATS Access Counters enabled), this exact `SetAccessedBy` + Access-Counter tiering scales directly with link bandwidth.

---

## 5. Quick Start & Reproducibility

### 1. Apply the Patch & Build `llama.cpp`
```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git apply /path/to/llama-cuda-uvm/patches/ggml-cuda-uvm-actrs.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON
cmake --build build --config Release -j 6 --target llama-bench llama-cli llama-server
```

### 2. Probe Hardware Access Counters & Zero-Copy PCIe Bandwidth
```bash
nvcc -O3 -arch=sm_89 probes/test_uvm_actrs.cu -o test_uvm_actrs
./test_uvm_actrs
```

### 3. Run the 100%-GPU UVM `actrs` Benchmarks
```bash
chmod +x scripts/run_actrs_experiments.sh
MODEL=/path/to/Inkling-2-Mini-UD-IQ3_XXS.gguf ./scripts/run_actrs_experiments.sh
```

### Environment Variables Added by the Patch
| Variable | Default | Description |
| :--- | :---: | :--- |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | `0` | Enables `cudaMallocManaged` (upstream flag) |
| `GGML_CUDA_UVM_ACCESS_COUNTERS` | `0` | Enables `cudaMemAdviseSetAccessedBy`, tiered weight/KV placement, and live VRAM watermark |
| `GGML_CUDA_UVM_VRAM_BUDGET_MIB` | `total - 2150` | Target static VRAM budget for hot weights (MiB) |
| `GGML_CUDA_UVM_MIN_FREE_MIB` | `1200` | Live `cudaMemGetInfo` safety floor; demotes overflow tensors to Host UVM to prevent hangs |
| `GGML_CUDA_UVM_KV_VRAM_MIB` | `512` | Hot KV-cache VRAM budget (MiB); overflow KV tensors/tails spill seamlessly to Host UVM |
| `GGML_CUDA_UVM_PIN_COLD_HOST` | `1` | `1`: sets `PreferredLocation(Host)` on cold tier (Guided); `0`: leaves unset for dynamic Access-Counter migration |
| `GGML_CUDA_UVM_READ_MOSTLY` | `0` | `0` (safe): avoids UVM read-duplication into VRAM; `1`: applies `cudaMemAdviseSetReadMostly` |
| `GGML_CUDA_UVM_COLD_REGEX` | *(auto)* | Optional regex selecting cold MoE expert tensors (defaults to outer single-pass experts `blk.<6` or `>=18`) |
| `GGML_CUDA_UVM_VERBOSE` | `0` | Prints per-tensor KV split and per-batch live VRAM telemetry to `stderr` |
