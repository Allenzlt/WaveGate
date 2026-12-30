# -*- coding: utf-8 -*-
"""
emit_latex_tables.py
Deterministically prints and verifies all manuscript tables (Tables 2, 4, 5, 6, 7, 8)
and key statistical tests directly from the verified JSON archives in results/.
Zero GPU required.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
RES_DIR = REPO_ROOT / "results"


def _load(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


def main() -> None:
    s0_fin = _load("stage0_final_real.json")
    s0_q = _load("stage0_diagnostics.json")
    v4 = _load("v4_full_summary.json")
    p2 = _load("plan2_summary.json")
    ng4 = _load("ngsim_prop4_v4.json")
    ng3 = _load("ngsim_v3_results.json")
    dep = _load("deploy_all5_v4.json")
    peer = _load("peer_cost_warm_metrla.json")
    f4 = _load("fault_stress_metrla_v4.json")

    print("=== TABLE 2: SECTION 3 EMPIRICAL DIAGNOSTICS (4 FREEWAY NETWORKS, FIXED-BASELINE RESIDUAL UTILITY) ===")
    for ds in ["PEMS04", "PEMS08", "METR-LA", "PEMS-BAY"]:
        c = s0_fin[ds]["ccf"]["speed_diff"]
        u = s0_fin[ds]["util_x1e2"]["H30m"]
        q_str = ""
        if ds in s0_q and "diag3_quintile_lags" in s0_q[ds]:
            ql = s0_q[ds]["diag3_quintile_lags"]
            q1, q5 = ql["Q1"]["median_lag_per_3km_min"], ql["Q5"]["median_lag_per_3km_min"]
            q_str = f" | Q1={q1:.2f}m, Q5={q5:.2f}m ({q1 / q5:.1f}x)"
        print(
            f"  {ds:8s} | pairs={s0_fin[ds]['n_pairs']:4d} | FF_A={c['ff_asym']:+.3f}+/-{c['ff_ci95']:.3f} CG_A={c['cg_asym']:+.3f}+/-{c['cg_ci95']:.3f} | "
            f"U_aln={u['aligned']['mean']:+.2f}+/-{u['aligned']['ci95']:.2f} U_amb={u['ambiguous']['mean']:+.2f}+/-{u['ambiguous']['ci95']:.2f} "
            f"U_echo={u['echo']['mean']:+.2f}+/-{u['echo']['ci95']:.2f}{q_str}"
        )

    print("\n=== TABLE 4: MAIN MACROSCOPIC 3-SEED RESULTS (FULL / TRANS / BK / RC / SEV / LAG) ===")
    models_order = [
        ("DCRNN", "DCRNN"),
        ("DPSTGC", "DPSTGC"),
        ("D2STGNN", "D2STGNN"),
        ("GraphWaveNet", "Graph WaveNet"),
        ("PDFormer", "PDFormer"),
        ("STAEformer", "STAEformer"),
        ("TEgSTGNN", "TEg-STGNN"),
        ("WaveGate", "WaveGate (Ours)"),
    ]
    for ds in ["METR-LA", "PEMS-BAY", "PEMS08"]:
        print(f"\n  [{ds}]")
        for key, label in models_order:
            r = v4["datasets"][ds]["v4_variants"]["WaveGateV4_full"] if key == "WaveGate" else p2["datasets"][ds]["models"][key]
            lag = r["onset_phase_lag"]["mean"] if r.get("onset_phase_lag") else float("nan")
            print(
                f"    {label:16s} | MAE={r['FULL_mae']['mean']:6.3f}+/-{r['FULL_mae']['std']:.3f} "
                f"RMSE={r['FULL_rmse']['mean']:6.3f} | TRANS={r['TRANS_mae']['mean']:6.3f} "
                f"BK={r['BREAKDOWN_mae']['mean']:6.3f} RC={r['RECOVERY_mae']['mean']:6.3f} "
                f"SEV={r['SEV_mae']['mean']:6.3f} | Lag={lag:5.2f}"
            )
        dm = v4["datasets"][ds]["dm_v4_vs_baselines"]
        max_p = max(v["FULL"]["p_val"] for v in dm.values())
        print(f"    -> Max Newey-West HAC DM FULL p-value across all 7 baselines: {max_p:.2e}")

    print("\n=== TABLE 5: HORIZON-SPECIFIC TRANSITION MAE (15 / 30 / 60 MIN) ===")
    for key, label in models_order:
        parts = []
        for ds in ["METR-LA", "PEMS-BAY", "PEMS08"]:
            r = v4["datasets"][ds]["v4_variants"]["WaveGateV4_full"] if key == "WaveGate" else p2["datasets"][ds]["models"][key]
            parts.append(f"{r['H3_TRANS_mae']['mean']:.3f}/{r['H6_TRANS_mae']['mean']:.3f}/{r['H12_TRANS_mae']['mean']:.3f}")
        print(f"  {label:16s} | METR-LA: {parts[0]} | PEMS-BAY: {parts[1]} | PEMS08: {parts[2]}")

    p08_s42 = _load("PEMS08_WaveGateV4_full_s42.json")

    print("\n=== TABLE 6: CONTROLLED ABLATIONS (METR-LA 3-SEED, PEMS08 MATCHED s42, NGSIM 3-SEED) ===")
    abls = [
        ("full", "Full WaveGate"),
        ("no_wave", "w/o Wave Layer"),
        ("no_echo_gate", "w/o Echo Gate"),
        ("sync_t", "w/o Char. Align"),
        ("inverted_sign", "Inverted Direction"),
    ]
    for akey, alabel in abls:
        mla = v4["datasets"]["METR-LA"]["v4_variants"][f"WaveGateV4_{akey}"]
        if akey == "full":
            p08_mae, p08_lag = p08_s42["FULL"]["mae"], p08_s42["onset_phase_lag"]
        else:
            p08 = v4["datasets"]["PEMS08"]["v4_variants"][f"WaveGateV4_{akey}"]
            p08_mae, p08_lag = p08["FULL_mae"]["mean"], p08["onset_phase_lag"]["mean"]
        u101 = ng4["datasets"]["NGSIM_US101"][akey]
        i80 = ng4["datasets"]["NGSIM_I80"][akey]
        print(
            f"  {alabel:19s} | LA={mla['FULL_mae']['mean']:.3f}/{mla['TRANS_mae']['mean']:.3f}/{mla['H3_TRANS_mae']['mean']:.3f}/{mla['SEV_mae']['mean']:.3f}/{mla['onset_phase_lag']['mean']:.2f} "
            f"| P08(s42)={p08_mae:.3f}/{p08_lag:.2f} "
            f"| US101={u101['MAE_mean']:.3f}/{u101['SEV_mean']:.3f} | I80={i80['MAE_mean']:.3f}/{i80['RMSE_mean']:.3f}"
        )

    print("\n=== TABLE 7: MICROSCOPIC NGSIM SHOCKWAVE BENCHMARK (3-SEED MEAN, ft/s) ===")
    for ds in ["NGSIM_US101", "NGSIM_I80"]:
        print(f"\n  [{ds}]")
        for bname in ["EKF_Fused", "PINNs", "PIDL_FDL", "GraphWaveNet", "TEgSTGNN"]:
            runs = ng3[ds][bname]
            maes = [r["FULL"]["mae"] for r in runs]
            rmses = [r["FULL"]["rmse"] for r in runs]
            sevs = [r["SEV"]["mae"] for r in runs]
            print(f"    {bname:16s} | MAE={np.mean(maes):.3f}+/-{np.std(maes):.3f} | RMSE={np.mean(rmses):.3f}+/-{np.std(rmses):.3f} | SEV={np.mean(sevs):.3f}")
        w = ng4["datasets"][ds]["full"]
        print(f"    {'WaveGate (Ours)':16s} | MAE={w['MAE_mean']:.3f}+/-{w['MAE_std']:.3f} | RMSE={w['RMSE_mean']:.3f}+/-{w['RMSE_std']:.3f} | SEV={w['SEV_mean']:.3f}")

    print("\n=== FIG. 5: METR-LA DETECTOR-OUTAGE STRESS TEST (MATCHED 25-EP, 0% -> 30% FULL / TRANS / SEV MAE, mph) ===")
    for label, d in [
        ("WaveGate (Full)", f4["WaveGateV4_full"]),
        ("WaveGate (w/o Wave)", f4["WaveGateV4_no_wave"]),
        ("TEg-STGNN", f4["TEgSTGNN"]),
        ("Graph WaveNet", f4["GraphWaveNet"]),
    ]:
        f_vals = " -> ".join(f"{d[k]['FULL_mean']:.3f}" for k in ["p0", "p10", "p20", "p30"])
        s_vals = " -> ".join(f"{d[k]['SEV_mean']:.3f}" for k in ["p0", "p10", "p20", "p30"])
        print(f"  {label:20s} | FULL: {f_vals} | SEV: {s_vals}")

    print("\n=== TABLE 8: MODULAR OVERHEAD & REAL-TIME DEPLOYMENT PROFILE (ALL 5 BENCHMARKS) ===")
    for ds, r in dep.items():
        d_ms = r["gpu_b1_full_ms"] - r["gpu_b1_base_ms"]
        print(
            f"  {ds:12s} | N={r['N']:3d} |E|={r['E_corr']:4d} | Base={r['base_params']:,} +Wave={r['wave_params']:,} ({r['wave_pct']:.1f}%) "
            f"| VRAM={r['peak_mb_b64']:6.1f} MB | GPU={r['gpu_b1_full_ms']:.2f} ms (+{d_ms:.2f}) | CPU={r['cpu_b1_full_ms']:.1f} ms | Margin={r['margin_gpu_x']:,}x"
        )

    print("\n=== TABLE B.10: BACK-TO-BACK METR-LA 8-MODEL PEER EFFICIENCY (WARMED-UP) ===")
    for mname, r in peer.items():
        print(f"  {mname:14s} | Params={r['params']:7,d} | VRAM={r['peak_mb_b64']:6.1f} MB | GPU={r['gpu_b1_ms']:4.2f} ms | CPU={r['cpu_b1_ms']:4.1f} ms")


if __name__ == "__main__":
    main()
