#!/usr/bin/env python3
"""
Sustained (>=60s) Multi-Domain MoE Expert Stress Benchmark for llama-cuda-uvm.

Fetches diverse public benchmark prompts across:
  - TIGER-Lab/MMLU-Pro (all 14 domains: business, law, psychology, biology,
    chemistry, history, health, economics, math, physics, computer science,
    philosophy, engineering, other)
  - openai/openai_humaneval (Python code generation)
  - openai/gsm8k (multi-step arithmetic reasoning)

Runs continuous inference against llama-server for >= --duration seconds while
recording per-request tok/s and 0.5s nvidia-smi telemetry (VRAM, GPU util, temp, power).
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "llama-cuda-uvm-bench/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_or_fetch_prompts(cache_path: str):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if len(data) >= 16:
                return data

    prompts = []
    seen_cats = set()

    # Sample spread offsets across MMLU-Pro test split (12,032 rows grouped by category)
    for offset in range(0, 12000, 650):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=TIGER-Lab/MMLU-Pro&config=default&split=test&offset={offset}&length=2"
        )
        try:
            d = fetch_json(url)
            for item in d.get("rows", []):
                row = item["row"]
                cat = row.get("category", "unknown")
                if cat in seen_cats and len(seen_cats) < 12:
                    continue
                seen_cats.add(cat)
                q = row["question"]
                opts = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(row.get("options", [])))
                prompts.append({
                    "dataset": "MMLU-Pro",
                    "domain": cat,
                    "prompt": f"Solve this {cat} problem step by step and state the final answer letter.\n\n{q}\n\n{opts}"
                })
        except Exception as e:
            print(f"[warn] MMLU-Pro offset {offset}: {e}", file=sys.stderr)

    # HumanEval (code)
    try:
        d = fetch_json(
            "https://datasets-server.huggingface.co/rows"
            "?dataset=openai/openai_humaneval&config=openai_humaneval&split=test&offset=0&length=5"
        )
        for item in d.get("rows", []):
            row = item["row"]
            prompts.append({
                "dataset": "HumanEval",
                "domain": "coding-python",
                "prompt": f"Complete the following Python function cleanly with brief explanation:\n\n```python\n{row['prompt']}\n```"
            })
    except Exception as e:
        print(f"[warn] HumanEval fetch: {e}", file=sys.stderr)

    # GSM8K (math reasoning)
    try:
        d = fetch_json(
            "https://datasets-server.huggingface.co/rows"
            "?dataset=openai/gsm8k&config=main&split=test&offset=0&length=5"
        )
        for item in d.get("rows", []):
            row = item["row"]
            prompts.append({
                "dataset": "GSM8K",
                "domain": "math-reasoning",
                "prompt": f"Solve step by step:\n\n{row['question']}"
            })
    except Exception as e:
        print(f"[warn] GSM8K fetch: {e}", file=sys.stderr)

    # Interleave domains so consecutive requests hit maximally different MoE experts
    by_dom = {}
    for p in prompts:
        by_dom.setdefault(p["domain"], []).append(p)
    ordered = []
    while any(by_dom.values()):
        for dom in sorted(list(by_dom.keys())):
            if by_dom[dom]:
                ordered.append(by_dom[dom].pop(0))

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(ordered, f, indent=2)
    return ordered


def sample_gpu(stop_event: threading.Event, samples: list, start_t: float):
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            ).strip()
            parts = [x.strip() for x in out.splitlines()[0].split(",")]
            if len(parts) >= 5:
                samples.append({
                    "t": round(time.time() - start_t, 2),
                    "vram_used_mib": int(float(parts[0])),
                    "vram_free_mib": int(float(parts[1])),
                    "gpu_util_pct": int(float(parts[2])),
                    "temp_c": int(float(parts[3])),
                    "power_w": round(float(parts[4]), 1),
                })
        except Exception:
            pass
        stop_event.wait(0.5)


def wait_for_server(port: int, timeout_s: int = 60):
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                d = json.loads(r.read().decode("utf-8"))
                if d.get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def query_completion(port: int, prompt: str, max_tokens: int):
    payload = json.dumps({
        "model": "inkling",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--server", default="/home/vinay/llama.cpp/build/bin/llama-server")
    ap.add_argument("--model", default="/home/vinay/models/Inkling-2-Mini/Inkling-2-Mini-UD-IQ3_XXS.gguf")
    ap.add_argument("--port", type=int, default=18092)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--duration", type=int, default=65, help="Minimum sustained run duration in seconds")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--cache", default="/tmp/sustained_moe_prompts.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ot", default="", help="Optional -ot override-tensor pattern for hybrid CPU offload")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    prompts = load_or_fetch_prompts(args.cache)
    domains = sorted(set(p["domain"] for p in prompts))
    print(f"[{args.name}] Loaded {len(prompts)} public prompts across {len(domains)} domains: {', '.join(domains)}", flush=True)

    srv_cmd = [
        args.server,
        "-m", args.model,
        "-ngl", "99",
        "-c", str(args.ctx),
        "-t", str(args.threads),
        "--port", str(args.port),
    ]
    if args.ot:
        srv_cmd += ["-ot", args.ot]
    srv_log = open(f"/tmp/srv_{args.port}.log", "w")
    proc = subprocess.Popen(srv_cmd, stdout=srv_log, stderr=subprocess.STDOUT)

    stop_ev = threading.Event()
    gpu_samples = []
    t_start_all = time.time()
    mon_thread = threading.Thread(target=sample_gpu, args=(stop_ev, gpu_samples, t_start_all), daemon=True)
    mon_thread.start()

    requests_log = []
    try:
        if not wait_for_server(args.port, timeout_s=60):
            raise RuntimeError("llama-server failed to become ready within 60s")

        t_bench_start = time.time()
        print(f"[{args.name}] Server ready in {t_bench_start - t_start_all:.1f}s. Starting {args.duration}s sustained MoE run...", flush=True)

        idx = 0
        while (time.time() - t_bench_start) < args.duration:
            item = prompts[idx % len(prompts)]
            idx += 1
            t_req0 = time.time()
            res = query_completion(args.port, item["prompt"], args.max_tokens)
            t_req1 = time.time()

            timings = res.get("timings", {})
            pp_tps = float(timings.get("prompt_per_second", 0.0))
            tg_tps = float(timings.get("predicted_per_second", 0.0))
            n_prompt = int(timings.get("prompt_n", 0))
            n_gen = int(timings.get("predicted_n", 0))
            elapsed = round(t_req1 - t_bench_start, 2)

            entry = {
                "req_idx": idx,
                "elapsed_s": elapsed,
                "dataset": item["dataset"],
                "domain": item["domain"],
                "prompt_n": n_prompt,
                "gen_n": n_gen,
                "pp_tps": round(pp_tps, 2),
                "tg_tps": round(tg_tps, 2),
                "wall_s": round(t_req1 - t_req0, 2),
            }
            requests_log.append(entry)
            print(
                f"  req #{idx:2d} t={elapsed:5.1f}s | {item['dataset']:9s} ({item['domain']:16s}) | "
                f"pp={pp_tps:6.1f} ({n_prompt:3d}t) | tg={tg_tps:5.2f} ({n_gen:3d}t)",
                flush=True,
            )

        total_wall = round(time.time() - t_bench_start, 2)
    finally:
        stop_ev.set()
        mon_thread.join(timeout=3)
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()

    total_pp_tok = sum(r["prompt_n"] for r in requests_log)
    total_tg_tok = sum(r["gen_n"] for r in requests_log)
    avg_pp = sum(r["pp_tps"] for r in requests_log) / max(1, len(requests_log))
    avg_tg = sum(r["tg_tps"] for r in requests_log) / max(1, len(requests_log))
    min_tg = min((r["tg_tps"] for r in requests_log), default=0.0)
    max_tg = max((r["tg_tps"] for r in requests_log), default=0.0)
    peak_vram = max((s["vram_used_mib"] for s in gpu_samples), default=0)
    min_free = min((s["vram_free_mib"] for s in gpu_samples), default=0)
    peak_temp = max((s["temp_c"] for s in gpu_samples), default=0)
    avg_power = sum(s["power_w"] for s in gpu_samples) / max(1, len(gpu_samples))

    summary = {
        "name": args.name,
        "sustained_s": total_wall,
        "num_requests": len(requests_log),
        "domains_tested": sorted(set(r["domain"] for r in requests_log)),
        "total_prompt_tokens": total_pp_tok,
        "total_generated_tokens": total_tg_tok,
        "avg_pp_tps": round(avg_pp, 2),
        "avg_tg_tps": round(avg_tg, 2),
        "min_tg_tps": round(min_tg, 2),
        "max_tg_tps": round(max_tg, 2),
        "peak_vram_mib": peak_vram,
        "min_free_vram_mib": min_free,
        "peak_temp_c": peak_temp,
        "avg_power_w": round(avg_power, 1),
        "requests": requests_log,
        "gpu_samples": gpu_samples,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n=== SUMMARY [{args.name}] ===\n"
        f"  Sustained: {total_wall}s | Requests: {len(requests_log)} | Domains: {len(summary['domains_tested'])}\n"
        f"  Tokens:    {total_pp_tok} prompt + {total_tg_tok} generated\n"
        f"  Prefill:   avg {avg_pp:.1f} tok/s\n"
        f"  Decode:    avg {avg_tg:.2f} tok/s (min {min_tg:.2f}, max {max_tg:.2f})\n"
        f"  GPU:       peak VRAM {peak_vram}/8188 MiB (min free {min_free} MiB), peak {peak_temp}C, avg {avg_power:.1f}W\n",
        flush=True,
    )


if __name__ == "__main__":
    main()
