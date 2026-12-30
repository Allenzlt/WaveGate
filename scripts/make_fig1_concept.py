# -*- coding: utf-8 -*-
"""
make_fig1_concept.py
Authentic top-journal (IEEE TITS / Transportation Research Part B/C / EAAI) Figure 1.
Design philosophy:
  - Pure white canvas, classic serif typography (Times New Roman / STIX) matching LaTeX
  - Zero colored rounded callout boxes, zero rainbow pastel stripes
  - Restrained 2-ink academic print palette: Deep Navy (#124E78) + Academic Brick Red (#B42318) + Charcoal (#1F2937)
  - Clean 1 x 3 equal-height layout with generous breathing room:
      (a) Newell fundamental diagram q(k): regime-reversing characteristic velocity (+c+ vs -c-)
      (b) Hero space-time (t, x) characteristic diagram: counter-physical echo, fixed-lag mismatch,
          and WaveGate's 4-point characteristic-cone alignment into T_i(t, H)
      (c) Soft-threshold echo abstention gate w^abst(p_align) vs forced pooling (w=1) and linear shrinkage (w*)
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, Polygon

# Self-contained repository-relative figure generator (no external plugin path required)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 9.0,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 600,
})

# Classic 2-ink academic print palette
C_INK   = "#111827"   # Charcoal black (axes, text)
C_GRAY  = "#6B7280"   # Secondary annotations, grid
C_NAVY  = "#124E78"   # Aligned wave / WaveGate (hero ink)
C_RED   = "#B42318"   # Congested shockwave / counter-physical echo
C_LIGHT = "#F3F4F6"   # Subtle neutral gray tint

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "figures"


def style_axes(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_INK)
    ax.spines["bottom"].set_color(C_INK)
    ax.tick_params(colors=C_INK, width=0.75, length=3.2, pad=3.5)


def draw_panel_a(ax):
    """(a) Fundamental diagram: regime-reversing characteristics & 5x speed ratio."""
    k_c, k_jam = 25.0, 150.0
    v_f, v_w = 90.0, 18.0
    q_max = v_f * k_c / 1000.0  # 2.25

    k_ff = np.linspace(0, k_c, 60)
    k_cg = np.linspace(k_c, k_jam, 100)
    q_ff = v_f * k_ff / 1000.0
    q_cg = v_w * (k_jam - k_cg) / 1000.0

    # Curves (pure white background — zero pastel stripes!)
    ax.plot(k_ff, q_ff, color=C_NAVY, lw=2.0, zorder=4)
    ax.plot(k_cg, q_cg, color=C_RED, lw=2.0, zorder=4)
    ax.plot([k_c, k_c], [0, q_max], color=C_GRAY, lw=0.85, linestyle=":", zorder=2)
    ax.scatter([k_c], [q_max], s=28, color=C_INK, zorder=5)

    # Geometric slope triangles (classic TR-B textbook clarity!)
    # Left slope triangle (+c+)
    ax.plot([8, 17, 17], [0.72, 0.72, 1.53], color=C_NAVY, lw=0.85, linestyle="-", alpha=0.85)
    ax.text(28.5, 1.02, "$+c^+ \\approx +90$ km/h\n(free flow, $R=+1$)",
            fontsize=8.2, color=C_NAVY, ha="left", va="center", linespacing=1.2)

    # Right slope triangle (-c-)
    ax.plot([72, 118, 118], [1.404, 1.404, 0.576], color=C_RED, lw=0.85, linestyle="-", alpha=0.85)
    ax.text(78, 1.58, "$-c^- \\approx -18$ km/h\n(congestion, $R=-1$)",
            fontsize=8.2, color=C_RED, ha="left", va="bottom", linespacing=1.2)

    # Peak breakdown label
    ax.annotate("Breakdown ($k_c$)", xy=(k_c + 1.5, q_max + 0.03), xytext=(44, 2.46),
                fontsize=8.3, color=C_INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=C_INK, lw=0.8))

    # Minimal clean physical note inside open lower space (NO box!)
    ax.text(80, 0.30, "$|c^+| / |c^-| \\approx 5\\times$\n3 km lag: 2 min vs. 10 min",
            fontsize=8.0, color=C_GRAY, ha="center", va="center", style="italic", linespacing=1.25)

    ax.set_xlim(0, 158)
    ax.set_ylim(0, 2.75)
    ax.set_xticks([0, k_c, 75, 125, k_jam])
    ax.set_xticklabels(["0", "$k_c$", "75", "125", "$k_{\\mathrm{jam}}$"])
    ax.set_yticks([0, 1.0, 2.0])
    ax.set_xlabel("Density $k$ (veh/km/lane)")
    ax.set_ylabel("Flow $q$ ($10^3$ veh/h/lane)")
    ax.set_title("(a) Fundamental diagram", loc="left", pad=8, fontweight="bold", color=C_INK)
    style_axes(ax)


def draw_panel_b(ax):
    """(b) Hero Space-Time (t, x) Characteristic Diagram (TikZ / TR-B style)."""
    t_now, t_H = 0.0, 12.0
    x_u, x_i, x_d = 1.0, 3.2, 5.4
    c_pos = 1.45   # km/min
    c_neg = 0.26   # km/min -> dt = 8.46 min across 2.2 km
    dt_tr = (x_d - x_i) / c_neg
    t_d0 = -dt_tr
    t_front_d = -7.0
    t_front_i = t_front_d + dt_tr
    t_front_u = t_front_i + (x_i - x_u) / c_neg

    # Minimal shading: ONLY faint neutral gray for Forecast Horizon (t, t+H]
    ax.axvspan(t_now, 14.5, color=C_LIGHT, alpha=0.85, zorder=0)

    # Subtle hatched shockwave region (classic grayscale-safe print convention!)
    poly_shk = Polygon([
        (t_front_d, x_d + 0.35), (14.5, x_d + 0.35), (14.5, x_u - 0.50),
        (t_front_u + 1.5, x_u - 0.50), (t_front_i, x_i), (t_front_d, x_d),
    ], closed=True, facecolor="#FDF2F2", edgecolor="none", alpha=0.70, zorder=1)
    ax.add_patch(poly_shk)

    # Shockwave front (crisp dashed red line)
    ts_f = np.linspace(t_front_d - 1.0, min(14.3, t_front_u + 1.0), 60)
    xs_f = x_d - c_neg * (ts_f - t_front_d)
    ok_f = (xs_f >= 0.50) & (xs_f <= 5.75)
    ax.plot(ts_f[ok_f], xs_f[ok_f], color=C_RED, lw=1.15, linestyle="--", alpha=0.85, zorder=2)

    # Sparse thin free-flow characteristics (+c+, dotted gray-blue)
    for t0 in [-20.0, -15.5, -11.0, -6.5]:
        ts = np.linspace(t0, t0 + 3.6, 30)
        xs = 0.55 + c_pos * (ts - t0)
        xlim_v = np.where(ts > t_front_d - 1.0, x_d - c_neg * (ts - t_front_d), 5.75)
        ok = (xs <= np.minimum(5.75, xlim_v)) & (ts <= 13.5)
        if ok.sum() > 2:
            ax.plot(ts[ok], xs[ok], color=C_NAVY, lw=0.65, linestyle=":", alpha=0.45, zorder=2)

    # Sparse thin backward shockwave rays (-c-, faint red)
    for t0 in [-3.5, 1.0, 5.5]:
        ts = np.linspace(t0, min(14.2, t0 + 18.0), 30)
        xs = x_d - c_neg * (ts - t0)
        ok = (xs >= 0.55) & (xs <= 5.75)
        if ok.sum() > 2:
            ax.plot(ts[ok], xs[ok], color=C_RED, lw=0.65, alpha=0.35, zorder=2)

    # Sensor tracks
    for xp in (x_u, x_i, x_d):
        ax.axhline(xp, color="#9CA3AF", lw=0.75, zorder=2)

    # Forecast origin line t (Now)
    ax.axvline(t_now, color=C_INK, lw=1.15, zorder=4)
    ax.text(-0.6, 6.46, "History $[t\\!-\\!D,\\, t]$", fontsize=8.1, color=C_GRAY, ha="right", va="center")
    ax.text(0.6, 6.46, "Horizon $(t,\\, t\\!+\\!H]$", fontsize=8.1, color=C_INK, ha="left", va="center")

    # Aligned characteristic cone (WaveGate hero geometry!)
    cone = Polygon([(t_d0, x_d), (0.0, x_d), (dt_tr, x_i), (0.0, x_i)],
                   closed=True, facecolor=C_NAVY, edgecolor="none", alpha=0.12, zorder=3)
    ax.add_patch(cone)
    ax.annotate("", xy=(0.0, x_i + 0.05), xytext=(t_d0, x_d - 0.05),
                arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.5), zorder=6)
    ax.annotate("", xy=(dt_tr, x_i + 0.05), xytext=(0.0, x_d - 0.05),
                arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.5), zorder=6)

    # Aligned preview segment on d with 4 characteristic-cone sample points + target segment on i
    ax.plot([t_d0, 0.0], [x_d, x_d], color=C_NAVY, lw=2.8, solid_capstyle="round", zorder=6)
    t_pts = np.linspace(t_d0, -0.4, 4)
    ax.scatter(t_pts, np.full_like(t_pts, x_d), s=22, color="white", edgecolor=C_NAVY, lw=1.3, zorder=8)
    ax.plot([0.0, t_H], [x_i, x_i], color=C_NAVY, lw=2.8, solid_capstyle="round", zorder=6)
    ax.scatter([0.0], [x_i], s=30, color=C_NAVY, zorder=8)

    # Clean direct labels — ZERO rounded boxes!
    ax.text(0.6, 4.30, "Aligned cone\n($d\\!\\to\\!i$, $-c^-$)", fontsize=8.1, color=C_NAVY,
            ha="left", va="center", linespacing=1.18,
            bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.80), zorder=8)
    ax.text(6.6, x_i - 0.36, "Target $\\mathcal{T}_i(t,H)$", fontsize=8.1, color=C_NAVY,
            ha="center", va="top",
            bbox=dict(boxstyle="square,pad=0.04", facecolor=C_LIGHT, edgecolor="none", alpha=0.85), zorder=8)

    # Failure 2: Fixed physical lookback bracket above downstream d (clean dimension bracket!)
    y_br = x_d + 0.30
    ax.plot([-17.5, -17.5, 0.0, 0.0], [y_br - 0.12, y_br, y_br, y_br - 0.12], color=C_INK, lw=0.9, linestyle="--", zorder=5)
    ax.text(-8.8, y_br + 0.08, "Fixed window $L_{\\mathrm{win}}$ (stale tail)", fontsize=7.9, color=C_INK, ha="center", va="bottom")

    # Failure 1: Counter-physical echo arrow from upstream u -> i (clean red dashed arc + cross)
    ax.plot([-5.5, 0.0], [x_u, x_u], color=C_RED, lw=2.6, solid_capstyle="round", zorder=6)
    arc = FancyArrowPatch((-2.0, x_u + 0.10), (-0.30, x_i - 0.12),
                          connectionstyle="arc3,rad=0.22", arrowstyle="-|>", mutation_scale=11,
                          lw=1.35, linestyle="--", color=C_RED, zorder=7)
    ax.add_patch(arc)
    ax.text(-1.80, 2.06, "$\\times$", fontsize=13.5, color=C_RED, fontweight="bold", ha="center", va="center", zorder=9)
    ax.annotate("Counter-physical echo\n($u\\!\\to\\!i$, $\\mathrm{SNR}_{\\mathrm{phys}}=0$)",
                xy=(-4.2, x_u + 0.08), xytext=(-20.8, 2.15),
                fontsize=8.1, color=C_RED, ha="left", va="center", linespacing=1.2,
                bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9, connectionstyle="arc3,rad=0.14"),
                zorder=8)

    # Regime annotations (minimal italic text)
    ax.text(-16.5, 4.10, "Free flow\n($+c^+$)", fontsize=8.0, color=C_GRAY, style="italic", ha="center", va="center")
    ax.text(10.3, 4.90, "Shockwave\n($-c^-$)", fontsize=8.0, color=C_RED, style="italic", ha="center", va="center")

    # Driving direction arrow
    ax.annotate("", xy=(13.6, 2.35), xytext=(13.6, 1.25),
                arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=0.95), zorder=5)
    ax.text(13.2, 1.80, "Flow", fontsize=7.8, color=C_GRAY, rotation=90, ha="right", va="center")

    ax.set_xlim(-21.8, 14.5)
    ax.set_ylim(0.45, 6.72)
    ax.set_yticks([x_u, x_i, x_d])
    ax.set_yticklabels(["Upstream $u$", "Target $i$", "Downstream $d$"])
    ax.set_xticks([-20, -10, 0, 10])
    ax.set_xticklabels(["$-20$", "$-10$", "$t$", "$+10$"])
    ax.set_xlabel("Time relative to forecast origin (min)")
    ax.set_title("(b) Space\u2013time characteristic geometry", loc="left", pad=8, fontweight="bold", color=C_INK)
    style_axes(ax)


def draw_panel_c(ax):
    """(c) Soft-threshold echo abstention gate (Prop. 3(iv)) vs forced pooling."""
    p = np.linspace(0.0, 1.0, 300)
    s_util = 0.85
    lam = 0.22
    kappa = 0.25
    p_th = lam / s_util  # 0.259

    # Analytical curves:
    w_forced = np.ones_like(p)
    w_lin = (p * s_util) / (p * s_util + kappa)  # unthresholded shrinkage (Prop. 3(i))
    w_abst = np.maximum(p * s_util - lam, 0.0) / (p * s_util + kappa)  # soft-threshold abstention (Prop. 3(iv))

    # Minimal subtle shading ONLY for the exact-zero abstention dead-zone (pure print elegance!)
    ax.axvspan(0.0, p_th, color=C_LIGHT, alpha=0.90, zorder=0)
    ax.axvline(p_th, color=C_GRAY, lw=0.85, linestyle=":", zorder=2)

    # Curves
    ax.plot(p, w_forced, color=C_RED, lw=1.4, linestyle="--", label="Forced pooling ($w\\equiv 1$)", zorder=3)
    ax.plot(p, w_lin, color=C_GRAY, lw=1.3, linestyle=":", label="Shrinkage $w^*$ ($\\lambda=0$)", zorder=4)
    ax.plot(p, w_abst, color=C_NAVY, lw=2.3, linestyle="-", label="WaveGate $w^{\\mathrm{abst}}$", zorder=5)
    ax.scatter([p_th], [0.0], s=30, color=C_NAVY, zorder=6)

    # Direct clean labels inside open canvas (zero boxes, zero curve overlap!)
    ax.text(p_th * 0.5, 0.72, "Exact\nabstention\n($w\\equiv 0$)", fontsize=8.0, color=C_INK,
            ha="center", va="center", linespacing=1.2)
    ax.text(0.56, 1.03, "Standard STGNN ($w\\equiv 1$)", fontsize=8.0, color=C_RED, ha="center", va="bottom")

    ax.annotate("Unthresholded $w^*$", xy=(0.48, float(np.interp(0.48, p, w_lin))), xytext=(0.45, 0.83),
                fontsize=7.9, color=C_GRAY, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.8))

    ax.annotate("WaveGate $w^{\\mathrm{abst}}$", xy=(0.76, float(np.interp(0.76, p, w_abst))), xytext=(0.56, 0.20),
                fontsize=8.3, color=C_NAVY, fontweight="bold", ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95))

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.06, 1.16)
    ax.set_xticks([0.0, p_th, 0.5, 1.0])
    ax.set_xticklabels(["0\n(Echo)", "$\\lambda/v_{\\mathrm{ov}}$", "0.5", "1\n(Aligned)"])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Alignment posterior $p_{\\mathrm{align}}$")
    ax.set_ylabel("Edge weight $w$")
    ax.set_title("(c) Echo abstention rule", loc="left", pad=8, fontweight="bold", color=C_INK)
    style_axes(ax)


def main(out_dir: Path = OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13.6, 3.85), facecolor="white")
    gs = gridspec.GridSpec(
        1, 3,
        width_ratios=[0.95, 1.50, 0.95],
        wspace=0.30,
        left=0.052, right=0.988, top=0.89, bottom=0.18,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c)

    png_path = out_dir / "fig1_concept.png"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"Saved -> {png_path}")


if __name__ == "__main__":
    main()
