# -*- coding: utf-8 -*-
"""
render_figures.py
Regenerates all 6 publication figures (Figs. 1-6) directly from the verified archives in results/
and analytical/schematic definitions, with zero GPU required.

Figures generated into figures/:
  - fig1_concept.png              (Fig. 1: Fundamental diagram, space-time cone, soft-threshold rule)
  - fig2_empirical_motivation.png (Fig. 2: Real Section 3 diagnostics on 4 freeway networks)
  - fig3_theory.png               (Fig. 3: Analytical Proposition 1 SNR decay & Proposition 3(iv) gate)
  - fig4_architecture.png         (Fig. 4: WaveGate architecture synchronized 1:1 with Eqs. 12-24)
  - fig5_fault_stress.png         (Fig. 5: METR-LA 0-30% detector-outage stress curves)
  - fig6_ngsim_shockwave.png      (Fig. 6: NGSIM US-101 30-s ahead shockwave speed fields)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
RES_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"

sys.path.insert(0, str(SCRIPT_DIR))
import make_fig1_concept
import make_fig4_architecture

C_BLUE = "#1B4F72"
C_RED = "#C0392B"
C_ORANGE = "#D97706"
C_GREEN = "#1B9E77"
DS_COL = {"PEMS04": "#1B9E77", "PEMS08": "#D97706", "METR-LA": "#7570B3", "PEMS-BAY": "#C0392B"}


def _set_data_plot_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 7.9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "mathtext.fontset": "stix",
    })


def clean_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.6)


def make_fig2(out_dir: Path) -> None:
    _set_data_plot_rc()
    fin = json.loads((RES_DIR / "stage0_final_real.json").read_text(encoding="utf-8"))
    q = json.loads((RES_DIR / "stage0_diagnostics.json").read_text(encoding="utf-8"))
    dsets = ["PEMS04", "PEMS08", "METR-LA", "PEMS-BAY"]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1))
    plt.subplots_adjust(wspace=0.30)

    # (a) Directional lead-lag asymmetry
    ax = axes[0]
    pos = np.arange(1, 7)
    for ds in dsets:
        c = fin[ds]["ccf"]["speed_diff"]
        ff, cg = np.array(c["ff"]), np.array(c["cg"])
        ax.plot(pos * 5, ff[6 + pos] - ff[6 - pos], "-o", color=DS_COL[ds], lw=1.7, ms=3.6, label=f"{ds} free flow")
        ax.plot(pos * 5, cg[6 + pos] - cg[6 - pos], "--s", color=DS_COL[ds], lw=1.5, ms=3.4, mfc="white", label=f"{ds} congested")
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xlabel("Lag $l$ (min)")
    ax.set_ylabel("Directional lead  $\\rho(+l)-\\rho(-l)$")
    ax.set_title("(a) Lead-lag asymmetry reverses with regime")
    ax.text(0.98, 0.97, "> 0: upstream leads\n< 0: downstream leads", transform=ax.transAxes, va="top", ha="right", fontsize=7.4, color="#475569")
    clean_ax(ax)
    ax.legend(ncol=2, fontsize=6.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17))

    # (b) Unconfounded fixed-baseline OOS single-edge residual utility at H=30 min
    ax = axes[1]
    groups = [("aligned", "Physically aligned", C_GREEN), ("ambiguous", "Ambiguous", C_ORANGE), ("echo", "Counter-physical", C_RED)]
    x = np.arange(len(dsets))
    wdt = 0.26
    for k, (key, lab, col) in enumerate(groups):
        m = [fin[ds]["util_x1e2"]["H30m"][key]["mean"] for ds in dsets]
        e = [fin[ds]["util_x1e2"]["H30m"][key]["ci95"] for ds in dsets]
        ax.bar(x + (k - 1) * wdt, m, wdt, yerr=e, color=col, alpha=0.88, capsize=2.5, label=lab, error_kw=dict(lw=0.85))
    ax.axhline(0, color="#334155", lw=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(dsets)
    ax.set_ylim(-4.85, 1.30)
    ax.set_ylabel("OOS residual utility ($\\times 10^{-2}$)")
    ax.set_title("(b) Fixed-baseline single-edge utility ($H=30$ min)")
    clean_ax(ax)
    ax.legend(frameon=False, fontsize=7.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))

    # (c) Lag stretching across speed-ratio quintiles (all 4 networks)
    ax = axes[2]
    qs = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    fmts = {"PEMS04": "-o", "PEMS08": "-s", "METR-LA": "--^", "PEMS-BAY": "--D"}
    for ds in dsets:
        d = q[ds]["diag3_quintile_lags"]
        med = [d[k]["median_lag_per_3km_min"] for k in qs]
        ci = [d[k]["ci95_min"] for k in qs]
        ax.errorbar(np.arange(5), med, yerr=ci, fmt=fmts[ds], color=DS_COL[ds], lw=1.6, ms=3.8, capsize=2.8, label=ds)
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels(["Q1\n(deep cong.)", "Q2", "Q3", "Q4", "Q5\n(free flow)"])
    ax.set_ylabel("Median arrival lag per 3 km (min)")
    ax.set_title("(c) Arrival lag across speed-ratio quintiles")
    clean_ax(ax)
    ax.legend(frameon=False, ncol=2, fontsize=7.4, loc="upper right")

    out_path = out_dir / "fig2_empirical_motivation.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def make_fig3(out_dir: Path) -> None:
    _set_data_plot_rc()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))
    plt.subplots_adjust(wspace=0.28)

    ax = axes[0]
    L_win = np.linspace(0.3, 25.0, 400)
    L_km, H_min, sigma_eta2, c0_kmh = 3.0, 30.0, 1.2, 30.0

    def calc_snr(c_kmh: float, aligned: bool = True):
        if not aligned:
            return np.zeros_like(L_win)
        delta_t = (L_km / c_kmh) * 60.0
        gamma = c_kmh / c0_kmh
        tau_lead = delta_t * gamma
        tau_H = H_min * gamma
        tau_j_span = L_win * gamma
        left = tau_lead - tau_j_span
        right = tau_lead
        target_right = min(tau_lead, tau_H)
        sig = np.maximum(0.0, np.minimum(right, target_right) - np.maximum(left, 0.0))
        interf = np.maximum(0.0, tau_j_span - sig)
        return sig / (interf + sigma_eta2)

    ax.plot(L_win, calc_snr(90.0, True), color=C_GREEN, lw=2.3, label=r"Free Flow ($c^+ = 90$ km/h, $L^*=2.0$ min)")
    ax.plot(L_win, calc_snr(25.0, True), color=C_ORANGE, lw=2.3, label=r"Mod. Cong. ($c^- = 25$ km/h, $L^*=7.2$ min)")
    ax.plot(L_win, calc_snr(15.0, True), color=C_BLUE, lw=2.3, label=r"Deep Shockwave ($c^- = 15$ km/h, $L^*=12.0$ min)")
    ax.plot(L_win, calc_snr(18.0, False), "--", color=C_RED, lw=2.2, label=r"Counter-Physical ($\iota=-R$, $\mathrm{SNR}_{\mathrm{phys}}\equiv 0$)")
    for opt_t, col in [(2.0, C_GREEN), (7.2, C_ORANGE), (12.0, C_BLUE)]:
        ax.axvline(opt_t, color=col, linestyle=":", lw=1.1, alpha=0.8)
    ax.annotate(
        "Stale echo tail\n($L_{\\mathrm{win}} > L^*$)",
        xy=(17.5, 1.55), xytext=(15.8, 3.25),
        fontsize=8.0, color="#334155",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )
    ax.set_xlabel(r"Fixed Physical Lookback Window $L_{\mathrm{win}}$ (min)")
    ax.set_ylabel(r"Conditional In-Feature $\mathrm{SNR}_{\mathrm{phys}}$")
    ax.set_title(r"(a) Prop. 1: Fixed-Lag SNR Decay ($L = 3$ km Corridor)")
    ax.set_xlim(0, 25)
    ax.set_ylim(-0.2, 7.1)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.4)
    clean_ax(ax)

    ax = axes[1]
    P, S = np.meshgrid(np.linspace(0.0, 1.0, 250), np.linspace(0.1, 3.0, 250))
    v_ov, v_echo, lam_abst = 1.0, 1.0, 0.15
    D_p = P * (v_ov + 0.6 * S) + (1.0 - P) * v_echo + 0.4 * S
    W_star = (P * v_ov) / D_p
    W_abst = np.maximum(P * v_ov - lam_abst, 0.0) / D_p

    cf = ax.contourf(P, S, W_abst, levels=np.linspace(0, 0.85, 18), cmap="YlGnBu")
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label(r"Prop. 3(iv) Soft-Threshold Weight $w^{\mathrm{abst}}$", fontsize=8.6)
    cs = ax.contour(P, S, W_star, levels=[0.5], colors=[C_RED], linewidths=2.2, linestyles="--")
    ax.clabel(cs, fmt={0.5: r"$\Delta\mathcal{R}(1)=0$ ($w^*=0.5$)"}, fontsize=7.6, inline=True)
    ax.axvline(lam_abst / v_ov, color="#FFFFFF", linestyle=":", lw=1.6)
    ax.text(0.075, 2.50, "Exact\nAbstention\n$w^{\\mathrm{abst}}=0$", ha="center", va="center", fontsize=7.4,
            color="#0F172A", fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.88, edgecolor=C_RED))
    ax.text(0.45, 2.35, "Forced $w=1$ yields\nNegative Propagation\n($\\Delta\\mathcal{R}(1) < 0$)",
            ha="center", va="center", fontsize=7.8, color=C_RED, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.88, edgecolor=C_RED))
    ax.text(0.84, 0.42, "Safe Aligned\nPropagation", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
    ax.set_xlabel(r"Directional Alignment Posterior $p_{j \to i}^{\mathrm{align}}$")
    ax.set_ylabel(r"Total Uncertainty Budget $S = \sigma_{\mathrm{wave}}^2 + \sigma_\nu^2$")
    ax.set_title(r"(b) Prop. 3(i)–(iv): Shrinkage & Soft-Threshold Abstention")
    clean_ax(ax)

    out_path = out_dir / "fig3_theory.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def make_fig5(out_dir: Path) -> None:
    _set_data_plot_rc()
    f_v4 = json.loads((RES_DIR / "fault_stress_metrla_v4.json").read_text(encoding="utf-8"))

    rates = [0, 10, 20, 30]
    keys = ["p0", "p10", "p20", "p30"]
    series = [
        ("WaveGate (Full)", f_v4["WaveGateV4_full"], "#1B4F72", "o-", 2.4),
        ("WaveGate (w/o Wave Layer)", f_v4["WaveGateV4_no_wave"], "#1B9E77", "s--", 2.0),
        ("TEg-STGNN", f_v4["TEgSTGNN"], "#D97706", "^-.", 2.0),
        ("Graph WaveNet", f_v4["GraphWaveNet"], "#C0392B", "D:", 2.0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), dpi=300)
    for ax, metric, title, ylabel in [
        (axes[0], "FULL_mean", "(a) Full-Network MAE", "FULL MAE (mph)"),
        (axes[1], "TRANS_mean", "(b) Transition-Slice MAE", "TRANS MAE (mph)"),
        (axes[2], "SEV_mean", "(c) Severe-Congestion MAE", "SEV MAE (mph)"),
    ]:
        for label, d, col, fmt, lw in series:
            vals = [d[k][metric] for k in keys]
            ax.plot(rates, vals, fmt, color=col, linewidth=lw, markersize=5.5, label=label)
        ax.set_xticks(rates)
        ax.set_xticklabels([f"{r}%" for r in rates])
        ax.set_xlabel("Inference-Time Stuck-Zero Outage Rate")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.30)
        if metric == "FULL_mean":
            ax.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    out_path = out_dir / "fig5_fault_stress.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def make_fig6(out_dir: Path) -> None:
    _set_data_plot_rc()
    z = np.load(RES_DIR / "fig6_ngsim_us101_v4.npz")
    ng = json.loads((RES_DIR / "ngsim_prop4_v4.json").read_text(encoding="utf-8"))
    wg_mae = ng["datasets"]["NGSIM_US101"]["full"]["MAE_mean"]

    gt = z["gt_h6"]
    wg = z["WaveGateV4_h6"]
    teg = z["TEgSTGNN_h6"]
    pidl = z["PIDL_FDL_h6"]

    T_n, N_x = gt.shape
    t_min = np.arange(T_n) * (5.0 / 60.0)
    x_ft = 100.0 + np.arange(N_x) * 20.0
    T_grid, X_grid = np.meshgrid(t_min, x_ft)
    vmin = float(np.percentile(gt, 2))
    vmax = float(np.percentile(gt, 98))

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.4), sharex=True, sharey=True)
    plt.subplots_adjust(wspace=0.08, hspace=0.18)
    wg_30s = float(np.mean(np.abs(wg - gt)))
    teg_30s = float(np.mean(np.abs(teg - gt)))
    pidl_30s = float(np.mean(np.abs(pidl - gt)))
    panels = [
        (r"(a) Ground Truth (Edie 20 ft $\times$ 5 s)", gt.T),
        (f"(b) WaveGate (30-s MAE = {wg_30s:.2f} ft/s)", wg.T),
        (f"(c) TEg-STGNN (30-s MAE = {teg_30s:.2f} ft/s)", teg.T),
        (f"(d) PIDL (30-s MAE = {pidl_30s:.2f} ft/s)", pidl.T),
    ]
    for idx, (title, fld) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        im = ax.pcolormesh(T_grid, X_grid, fld, cmap="turbo_r", vmin=vmin, vmax=vmax, shading="auto")
        ax.set_title(title, pad=6)
        if idx % 2 == 0:
            ax.set_ylabel("Longitudinal Position (ft)")
        if idx // 2 == 1:
            ax.set_xlabel("Test Time (min)")
        ax.set_xlim(t_min[0], t_min[-1])
        ax.set_ylim(x_ft[0], x_ft[-1])

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), pad=0.02, fraction=0.025)
    cbar.set_label("Traffic Speed (ft/s)", fontsize=9.5)
    out_path = out_dir / "fig6_ngsim_shockwave.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_concept.main(FIG_DIR)
    make_fig2(FIG_DIR)
    make_fig3(FIG_DIR)
    make_fig4_architecture.main(FIG_DIR)
    make_fig5(FIG_DIR)
    make_fig6(FIG_DIR)
    print(f"\nAll 6 publication figures rendered to {FIG_DIR}")


if __name__ == "__main__":
    main()
