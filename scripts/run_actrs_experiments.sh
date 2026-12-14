#!/usr/bin/env bash
# Reproducible 100%-GPU CUDA UVM + Access-Counter Offloading Benchmark Suite
# Monitors live VRAM usage every 0.5s and enforces per-run timeouts to prevent hangs.

set -euo pipefail

MODEL="${MODEL:-/home/vinay/models/Inkling-2-Mini/Inkling-2-Mini-UD-IQ3_XXS.gguf}"
LLAMA_BIN="${LLAMA_BIN:-/home/vinay/llama.cpp/build/bin}"
BENCH="${LLAMA_BIN}/llama-bench"

run_exp() {
  local name="$1"
  local logfile="$2"
  shift 2
  rm -f "$logfile"
  (
    while true; do
      nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits >> "$logfile"
      sleep 0.5
    done
  ) &
  local mpid=$!
  echo "=== ${name} ==="
  timeout 120 "$@" || echo "[WARN] ${name} exited with $?"
  kill "$mpid" 2>/dev/null || true
  wait "$mpid" 2>/dev/null || true
  python3 - "$logfile" <<'PYEOF'
import csv, sys
rows = list(csv.reader(open(sys.argv[1])))
used = [int(r[0]) for r in rows if len(r) >= 3]
free = [int(r[1]) for r in rows if len(r) >= 3]
util = [int(r[2]) for r in rows if len(r) >= 3]
if used:
    print(f"[VRAM Telemetry] samples={len(used)}, peak_used={max(used)} MiB, min_free={min(free)} MiB, peak_gpu_util={max(util)}%")
PYEOF
}

echo "NVIDIA UVM kernel module parameters:"
for p in uvm_perf_access_counter_migration_enable uvm_perf_access_counter_threshold uvm_perf_map_remote_on_eviction uvm_disable_hmm; do
  if [ -r "/sys/module/nvidia_uvm/parameters/${p}" ]; then
    echo "  ${p} = $(cat /sys/module/nvidia_uvm/parameters/${p})"
  fi
done
echo ""

# Exp 1: Guided UVM actrs (5800 MiB weight budget, 1200 MiB min_free VRAM safety guard)
run_exp "Exp 1: 100% GPU UVM actrs Guided (5800 MiB budget, PIN_COLD_HOST=1)" /tmp/uvm_exp1.csv \
  env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_UVM_ACCESS_COUNTERS=1 \
      GGML_CUDA_UVM_PIN_COLD_HOST=1 GGML_CUDA_UVM_READ_MOSTLY=0 \
      GGML_CUDA_UVM_VRAM_BUDGET_MIB=5800 GGML_CUDA_UVM_MIN_FREE_MIB=1200 GGML_CUDA_UVM_KV_VRAM_MIB=512 \
      "$BENCH" -m "$MODEL" -ngl 99 -t 8 -p 512 -n 128 -r 2

# Exp 2: Tuned UVM actrs (12/12 looped middle layers blk.6..17 + dense in VRAM)
run_exp "Exp 2: 100% GPU UVM actrs Tuned (6500 MiB budget, 12/12 looped layers in VRAM)" /tmp/uvm_exp2.csv \
  env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_UVM_ACCESS_COUNTERS=1 \
      GGML_CUDA_UVM_PIN_COLD_HOST=1 GGML_CUDA_UVM_READ_MOSTLY=0 \
      GGML_CUDA_UVM_VRAM_BUDGET_MIB=6500 GGML_CUDA_UVM_MIN_FREE_MIB=600 GGML_CUDA_UVM_KV_VRAM_MIB=512 \
      "$BENCH" -m "$MODEL" -ngl 99 -t 8 -p 512 -n 128 -r 2

# Exp 2B: Max-Fit UVM actrs (14/24 layers in VRAM: blk.0..1 + looped 6..17, 10 outer in UVM)
run_exp "Exp 2B: 100% GPU UVM actrs Max-Fit (14/24 layers in VRAM, 500 MiB min_free)" /tmp/uvm_exp2b.csv \
  env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_UVM_ACCESS_COUNTERS=1 \
      GGML_CUDA_UVM_PIN_COLD_HOST=1 GGML_CUDA_UVM_READ_MOSTLY=0 \
      GGML_CUDA_UVM_COLD_REGEX='blk\.([2-5]|1[89]|2[0-3])\.ffn_.*_exps' \
      GGML_CUDA_UVM_VRAM_BUDGET_MIB=7150 GGML_CUDA_UVM_MIN_FREE_MIB=500 GGML_CUDA_UVM_KV_VRAM_MIB=384 \
      "$BENCH" -m "$MODEL" -ngl 99 -t 8 -p 512 -n 128 -r 2

# Exp 3: Unpinned Access-Counter Migration Pool (PIN_COLD_HOST=0, 1.5 GiB free VRAM headroom)
run_exp "Exp 3: 100% GPU UVM actrs Dynamic Pool (PIN_COLD_HOST=0, 1200 MiB min_free)" /tmp/uvm_exp3.csv \
  env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_UVM_ACCESS_COUNTERS=1 \
      GGML_CUDA_UVM_PIN_COLD_HOST=0 GGML_CUDA_UVM_READ_MOSTLY=0 \
      GGML_CUDA_UVM_VRAM_BUDGET_MIB=5800 GGML_CUDA_UVM_MIN_FREE_MIB=1200 GGML_CUDA_UVM_KV_VRAM_MIB=512 \
      "$BENCH" -m "$MODEL" -ngl 99 -t 8 -p 512 -n 128 -r 2

# Exp 4: Long-context KV Cache + Weight UVM Offloading (d=8192)
run_exp "Exp 4: 100% GPU UVM actrs Long-Context KV + Weight Offload (d=8192, KV_VRAM_MIB=256)" /tmp/uvm_exp4.csv \
  env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_UVM_ACCESS_COUNTERS=1 \
      GGML_CUDA_UVM_PIN_COLD_HOST=1 GGML_CUDA_UVM_READ_MOSTLY=0 \
      GGML_CUDA_UVM_VRAM_BUDGET_MIB=6200 GGML_CUDA_UVM_MIN_FREE_MIB=600 GGML_CUDA_UVM_KV_VRAM_MIB=256 \
      "$BENCH" -m "$MODEL" -ngl 99 -t 8 -p 512 -n 64 -d 8192 -r 1
