# -*- coding: utf-8 -*-
"""
06_profile_deployment.py
Modular parameter overhead (+38.0k wave layer), peak VRAM (B=64), GPU/CPU single-window (B=1)
inference latency, and real-time deployment margin profiling across all 5 forecasting benchmarks:
  METR-LA, PEMS-BAY, PEMS08, NGSIM_US101 (L_max = 400 ft), and NGSIM_I80 (L_max = 400 ft).

Reproduces Table 8 -> results/deploy_all5_v4.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("WAVEGATE_HOME", SRC_DIR.parent))
sys.path.insert(0, str(SRC_DIR))

wg_data = import_module("02_wavegate_data")
wg_models = import_module("03_wavegate_models")

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

RESULTS_DIR = REPO_ROOT / "results"
OUT_PATH = RESULTS_DIR / "deploy_all5_v4.json"
WAVE_KEYS = ("z_proj", "g_reg", "g_pos", "g_neg", "g_cor", "wave_msg", "gate_net", "raw_lam_abst", "wave_head", "wave_hor_gate")

SPECS = [
    ("METR-LA", None, 300.0),      # 5 min = 300 s
    ("PEMS-BAY", None, 300.0),
    ("PEMS08", None, 300.0),
    ("NGSIM_US101", 400.0, 5.0),   # 5 s
    ("NGSIM_I80", 400.0, 5.0),
]


def make_inputs(b: dict, bs: int, dev: torch.device):
    spd_val = 60.0 if not b["meta"]["is_micro"] else 35.0
    return (
        torch.randn(bs, b["D"], b["N"], b["C"], device=dev),
        torch.randn(bs, b["D"], b["N"], device=dev),
        torch.randn(bs, b["D"], 4, device=dev),
        torch.randn(bs, b["D"], b["N"], 3, device=dev),
        torch.full((bs, b["D"], b["N"]), spd_val, device=dev),
        torch.ones(bs, b["D"], b["N"], device=dev),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile WaveGate modular overhead and real-time deployment margins")
    parser.add_argument("--out", default=str(OUT_PATH), help="Output JSON path")
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if has_cuda else "cpu")
    res = {}

    print("Benchmark    |  N  | |E_corr| | BasePar | +WavePar (%tot) | VRAM(B=64) | GPU B=1 (base/full) | CPU B=1 | Margin", flush=True)
    for ds, lmax, dt_sec in SPECS:
        b = wg_data.prepare_benchmark(ds, L_max_override=lmax) if lmax is not None else wg_data.prepare_benchmark(ds)
        m_full = wg_models.WaveGate(b["N"], b["C"], b["D"], b["H"], b["graph"], b["meta"], ablation_mode="full").eval()
        m_base = wg_models.WaveGate(b["N"], b["C"], b["D"], b["H"], b["graph"], b["meta"], ablation_mode="no_wave").eval()

        p_tot = sum(p.numel() for p in m_full.parameters())
        p_wave = sum(p.numel() for n, p in m_full.named_parameters() if n.startswith(WAVE_KEYS))
        p_base = p_tot - p_wave

        inp1_c = make_inputs(b, 1, torch.device("cpu"))
        if has_cuda:
            inp1_g = make_inputs(b, 1, dev)
            inp64_g = make_inputs(b, 64, dev)
            m_full_g = m_full.to(dev)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                m_full_g(*inp64_g)
                torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

            def bench_gpu(mod):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for _ in range(8):
                        mod(*inp1_g)
                    torch.cuda.synchronize()
                    ts = []
                    for _ in range(35):
                        t0 = time.perf_counter()
                        mod(*inp1_g)
                        torch.cuda.synchronize()
                        ts.append((time.perf_counter() - t0) * 1000.0)
                return float(np.median(ts))

            gpu_full = bench_gpu(m_full_g)
            gpu_base = bench_gpu(m_base.to(dev))
            m_full_c = m_full_g.to("cpu")
        else:
            peak_mb, gpu_base, gpu_full = 0.0, 0.0, 0.0
            m_full_c = m_full

        with torch.no_grad():
            for _ in range(3):
                m_full_c(*inp1_c)
            ts_c = []
            for _ in range(15):
                t0 = time.perf_counter()
                m_full_c(*inp1_c)
                ts_c.append((time.perf_counter() - t0) * 1000.0)
        cpu_full = float(np.median(ts_c))

        margin_gpu = int(round((dt_sec * 1000.0) / gpu_full)) if gpu_full > 0 else 0
        margin_cpu = int(round((dt_sec * 1000.0) / cpu_full)) if cpu_full > 0 else 0

        rec = {
            "N": int(b["N"]),
            "E_corr": int(b["graph"]["n_edges"]),
            "total_params": int(p_tot),
            "base_params": int(p_base),
            "wave_params": int(p_wave),
            "wave_pct": round(100.0 * p_wave / p_tot, 1),
            "peak_mb_b64": round(peak_mb, 1),
            "gpu_b1_base_ms": round(gpu_base, 2),
            "gpu_b1_full_ms": round(gpu_full, 2),
            "cpu_b1_full_ms": round(cpu_full, 1),
            "dt_sec": dt_sec,
            "margin_gpu_x": margin_gpu,
            "margin_cpu_x": margin_cpu,
        }
        res[ds] = rec
        print(
            f"{ds:12s} | {rec['N']:3d} | {rec['E_corr']:8d} | {p_base:7d} | +{p_wave:5d} ({rec['wave_pct']:4.1f}%) | "
            f"{rec['peak_mb_b64']:7.1f} MB | {gpu_base:4.2f} / {gpu_full:4.2f} ms | {cpu_full:5.1f} ms | {rec['margin_gpu_x']:,}x",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[SAVED] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
