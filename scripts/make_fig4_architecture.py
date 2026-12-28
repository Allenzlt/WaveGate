# -*- coding: utf-8 -*-
"""
make_fig4_architecture.py
Authentic top-journal (IEEE TITS / TPAMI / EAAI) neural architecture schematic for WaveGate (Fig. 4).
Matches the exact visual language of Fig. 1:
  - Pure white canvas, Times New Roman / STIX serif typography matching Elsevier LaTeX 1:1
  - Restrained 2-ink print palette: Deep Prussian Navy (#124E78) + Academic Brick Red (#B42318) + Charcoal (#111827)
  - Orthogonal Manhattan signal routing with explicit mathematical operator nodes (circle +, circle x)
  - Embedded miniature glyphs for piecewise-linear characteristic-cone gather and soft-threshold echo gate
  - Exact 1:1 correspondence with WaveGate_EAAI.tex Eqs. (12)-(24) and Propositions 3(iv) & 4.
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 8.6,
    "figure.dpi": 300,
    "savefig.dpi": 600,
})

C_INK    = "#111827"
C_SLATE  = "#475569"
C_BORDER = "#64748B"
C_NAVY   = "#124E78"
C_RED    = "#B42318"
C_BG_GRY = "#F8FAFC"
C_BG_NVY = "#F3F8FC"
C_BG_RED = "#FDF5F5"

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "figures"


def box(ax, x, y, w, h, fc="white", ec=C_INK, lw=0.95, ls="-", r=0.07, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def header_box(ax, x, y, w, h, title, hh=0.33, fc="white", hfc=C_BG_GRY, ec=C_INK, htc=C_INK, lw=0.95, z=3):
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=0.06, z=z)
    rect = Rectangle((x + 0.012, y + h - hh), w - 0.024, hh - 0.012,
                     facecolor=hfc, edgecolor="none", zorder=z + 0.2)
    ax.add_patch(rect)
    ax.plot([x, x + w], [y + h - hh, y + h - hh], color=ec, lw=0.65, zorder=z + 0.4)
    ax.text(x + w * 0.5, y + h - hh * 0.52, title,
            fontsize=8.3, fontweight="bold", color=htc, ha="center", va="center", zorder=z + 0.6)


def wire(ax, pts, color=C_INK, lw=1.05, ls="-", arrow=True, z=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, linestyle=ls, solid_capstyle="round", zorder=z)
    if arrow:
        ax.annotate(
            "", xy=pts[-1], xytext=pts[-2],
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, mutation_scale=10.5),
            zorder=z + 0.2,
        )
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, linestyle=ls, zorder=z)


def op_node(ax, cx, cy, sym, r=0.16, ec=C_INK, fc="white", tc=C_INK, z=7):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, lw=1.05, zorder=z)
    ax.add_patch(c)
    ax.text(cx, cy - 0.005, sym, fontsize=10.5, fontweight="bold", color=tc, ha="center", va="center", zorder=z + 0.5)


def draw_mini_clock(ax, x0, y0, w, h):
    ax.plot([x0, x0 + w], [y0, y0], color=C_SLATE, lw=0.65, zorder=5)
    ax.plot([x0, x0], [y0, y0 + h], color=C_SLATE, lw=0.65, zorder=5)
    u = np.linspace(0, 1, 20)
    v = 0.08 + 0.84 * (0.45 * u + 0.55 * (u ** 1.35))
    ax.plot(x0 + 0.04 * w + 0.90 * w * u, y0 + h * v, color=C_NAVY, lw=1.25, zorder=6)
    y_lo, y_hi = y0 + 0.44 * h, y0 + 0.92 * h
    ax.add_patch(Rectangle((x0 + 0.01, y_lo), w - 0.02, y_hi - y_lo,
                           facecolor=C_NAVY, alpha=0.10, edgecolor="none", zorder=4.5))
    u_q = np.array([0.48, 0.63, 0.78, 0.94])
    v_q = 0.08 + 0.84 * (0.45 * u_q + 0.55 * (u_q ** 1.35))
    xq = x0 + 0.04 * w + 0.90 * w * u_q
    yq = y0 + h * v_q
    ax.scatter(xq, yq, s=14, color="white", edgecolor=C_RED, lw=0.95, zorder=7)
    for xi, yi in zip(xq, yq):
        ax.plot([xi, xi], [y0, yi], color=C_RED, lw=0.55, linestyle=":", zorder=5.5)
    ax.text(x0 + 0.14 * w, y0 + 0.76 * h, "$\\tau_j^{(r)}$", fontsize=7.6, color=C_NAVY, ha="left", va="center", zorder=7)
    ax.text(x0 + 0.88 * w, y0 - 0.08, "$\\ell$", fontsize=7.5, color=C_SLATE, ha="center", va="top", zorder=7)


def draw_mini_gate(ax, x0, y0, w, h):
    ax.plot([x0, x0 + w], [y0, y0], color=C_SLATE, lw=0.65, zorder=5)
    ax.plot([x0, x0], [y0, y0 + h], color=C_SLATE, lw=0.65, zorder=5)
    p_th = 0.34
    ax.add_patch(Rectangle((x0 + 0.01, y0 + 0.01), p_th * w, h - 0.02,
                           facecolor=C_RED, alpha=0.09, edgecolor="none", zorder=4.5))
    ax.plot([x0 + p_th * w, x0 + p_th * w], [y0, y0 + h], color=C_RED, lw=0.55, linestyle=":", zorder=5.5)
    p = np.linspace(0, 1, 60)
    wv = np.maximum(p - p_th, 0.0) / (p + 0.35)
    wv = wv / max(wv.max(), 1e-6) * 0.86
    ax.plot(x0 + w * p, y0 + 0.03 * h + h * wv, color=C_RED, lw=1.45, zorder=6.5)
    ax.scatter([x0 + p_th * w], [y0 + 0.03 * h], s=14, color=C_RED, zorder=7)
    ax.text(x0 + 0.17 * w, y0 + 0.56 * h, "$w\\!\\equiv\\!0$", fontsize=7.5, color=C_RED, ha="center", va="center", zorder=7)
    ax.text(x0 + 0.90 * w, y0 - 0.08, "$p\\,s$", fontsize=7.5, color=C_SLATE, ha="center", va="top", zorder=7)


def main(out_dir: Path = OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14.8, 5.75), facecolor="white")
    ax.set_xlim(0.0, 14.8)
    ax.set_ylim(0.0, 5.75)
    ax.axis("off")

    # =========================================================================
    # 1. LEFT COLUMN: CAUSAL INPUTS & CORRIDOR GRAPH
    # =========================================================================
    header_box(ax, 0.12, 3.68, 2.18, 1.56, "Causal Node Inputs", hh=0.32,
               fc="white", hfc=C_BG_GRY, ec=C_INK, htc=C_INK)
    ax.text(1.21, 4.30,
            "Window $X_{t-D+1:t}$, innov. $\\tilde{z}_{i,\\ell}$\n"
            "Calendar $c_\\ell$, mask $m^{\\mathrm{valid}}_{i,\\ell}$\n"
            "Node $e_i$ & ST emb. $E_{\\mathrm{st}}$",
            fontsize=7.7, color=C_INK, ha="center", va="center", linespacing=1.40, zorder=5)

    header_box(ax, 0.12, 0.62, 2.18, 1.94, "Corridor Graph $E_{\\mathrm{corr}}$", hh=0.32,
               fc="white", hfc=C_BG_GRY, ec=C_INK, htc=C_INK)
    ax.text(1.21, 1.43,
            "Directed $K$-hop corridor\n"
            "Length $L_{j\\to i} \\leq L_{\\max}$, sign $\\iota_{j\\to i}$\n"
            "Kinematics $\\phi_{i,\\ell}$ (Eq. 13)\n"
            "(no ungated 1-hop $A, A^\\top$)",
            fontsize=7.65, color=C_INK, ha="center", va="center", linespacing=1.38, zorder=5)

    # =========================================================================
    # 2. TOP LANE: SPATIO-TEMPORAL BASE ENCODER (y = 3.68 .. 5.44)
    # =========================================================================
    box(ax, 2.66, 3.68, 7.98, 1.76, fc=C_BG_GRY, ec=C_BORDER, lw=0.95, ls="--", r=0.08, z=1)
    ax.text(2.82, 5.27, "Spatio-temporal base encoder (Sec. 5.2)",
            fontsize=8.6, fontweight="bold", color=C_SLATE, ha="left", va="center", zorder=3)

    header_box(ax, 2.86, 3.84, 3.30, 1.24, "Fast / Slow Causal TCN", hh=0.31,
               fc="white", hfc="#EEF2F6", ec=C_SLATE, htc=C_INK)
    ax.text(4.51, 4.31,
            "Fast $\\{1,1,2\\}$ & Slow $\\{1,2,4\\}$ ($d_h\\!=\\!80$)\n"
            "Gated temporal fusion $\\to h^{\\mathrm{loc}}_{i,t}$",
            fontsize=7.7, color=C_INK, ha="center", va="center", linespacing=1.38, zorder=5)

    header_box(ax, 6.84, 3.84, 3.60, 1.24, "Health-Masked Dynamic Attn. (Eq. 12)", hh=0.31,
               fc="white", hfc="#EEF2F6", ec=C_SLATE, htc=C_INK)
    ax.text(8.64, 4.31,
            "Faulty keys masked ($m^{\\mathrm{valid}}_j\\!=\\!0$)\n"
            "Residual update $\\to h^{\\mathrm{base}}_{i,t}$",
            fontsize=7.7, color=C_INK, ha="center", va="center", linespacing=1.38, zorder=5)

    wire(ax, [(2.30, 4.46), (2.86, 4.46)], color=C_INK)
    wire(ax, [(6.16, 4.46), (6.84, 4.46)], color=C_INK)
    ax.text(6.50, 4.60, "$h^{\\mathrm{loc}}_{i,t}$", fontsize=8.0, color=C_INK, ha="center", va="bottom", zorder=6)

    # =========================================================================
    # 3. BOTTOM HERO LANE: WAVEGATE OPERATOR (y = 0.22 .. 3.16)
    # =========================================================================
    box(ax, 2.66, 0.22, 8.06, 2.94, fc=C_BG_NVY, ec=C_NAVY, lw=1.25, ls="--", r=0.08, z=1)
    ax.text(3.32, 2.99, "WaveGate operator  (Secs. 5.3\u20135.5;  +38.0k params,  $\\mathcal{O}(|E_{\\mathrm{corr}}|)$)",
            fontsize=8.55, fontweight="bold", color=C_NAVY, ha="left", va="center", zorder=3)

    # Module 1: Dual-Phase Kinematics
    header_box(ax, 2.84, 0.56, 2.28, 2.24, "Dual-Phase Kinematics", hh=0.31,
               fc="white", hfc="#E6F0F8", ec=C_NAVY, htc=C_NAVY, lw=1.0)
    ax.text(3.98, 2.15,
            "Causal EMA $\\bar{\\phi}$, $\\mathrm{sg}[W_z h^f]$\n"
            "Bounded $c^+, c^-$ (Eqs. 14\u201316)\n"
            "Monotone $\\tau^{(r)}_j(\\ell)$ (Prop. 4)",
            fontsize=7.55, color=C_INK, ha="center", va="center", linespacing=1.34, zorder=5)
    ax.plot([2.98, 4.98], [1.62, 1.62], color="#CBD5E1", lw=0.65, linestyle="--", zorder=4)
    ax.text(3.98, 1.11,
            "Corridor posterior (Eq. 17):\n"
            "$0.75\\tanh(g_{\\mathrm{cor}})$ around $p^{\\mathrm{cong}}_d$\n"
            "$\\Rightarrow p^{\\mathrm{align}}_{u\\to d} + p^{\\mathrm{align}}_{d\\to u} = 1$",
            fontsize=7.55, color=C_NAVY, ha="center", va="center", linespacing=1.34, zorder=5)

    # Module 2: Characteristic-Cone Alignment & Pre-LN Message
    header_box(ax, 5.48, 0.56, 2.40, 2.24, "Characteristic-Cone Msg.", hh=0.31,
               fc="white", hfc="#E6F0F8", ec=C_NAVY, htc=C_NAVY, lw=1.0)
    ax.text(6.10, 2.12,
            "4-pt PL gather\n(Eq. 20)\n$\\tilde{\\tau}_{\\mathrm{start}}, \\tilde{\\tau}_{2,4,8}$\non cache $z_j$",
            fontsize=7.5, color=C_INK, ha="center", va="center", linespacing=1.28, zorder=5)
    draw_mini_clock(ax, 6.80, 1.77, 0.94, 0.63)
    ax.plot([5.62, 7.74], [1.58, 1.58], color="#CBD5E1", lw=0.65, linestyle="--", zorder=4)
    ax.text(6.68, 1.07,
            "Pre-LN wave message (Eq. 21)\n"
            "$[\\tilde{z}_j(\\tilde{\\tau}_{\\mathrm{start}}),\\, \\Delta z^{(2,4,8)}_{j\\to i},\\, \\tilde{e}_{j\\to i}]$\n"
            "2-layer MLP + LN $\\to m_{j\\to i,t}$",
            fontsize=7.55, color=C_INK, ha="center", va="center", linespacing=1.34, zorder=5)

    # Module 3: Soft-Threshold Echo Gate & Zero-Preserving Pool (shifted slightly right for clean gap!)
    header_box(ax, 8.36, 0.56, 2.20, 2.24, "Echo Gate & Pooling", hh=0.31,
               fc="white", hfc=C_BG_RED, ec=C_RED, htc=C_RED, lw=1.0)
    ax.text(8.94, 2.22,
            "Gate (Eq. 22)\nProp. 3(iv)",
            fontsize=7.55, fontweight="bold", color=C_RED, ha="center", va="center", linespacing=1.22, zorder=5)
    draw_mini_gate(ax, 9.50, 1.94, 0.90, 0.49)
    # Inline slash division -> crisp readable >=5.3pt subscripts (ZERO tiny nested fraction subscripts!)
    ax.text(9.46, 1.65,
            "$w_{j\\to i} = m^{\\mathrm{valid}}_j (p\\,s\\!-\\!\\lambda)_+ / (p\\,s\\!+\\!\\kappa)$",
            fontsize=7.55, color=C_INK, ha="center", va="center", zorder=5)
    ax.plot([8.50, 10.42], [1.44, 1.44], color="#E2B4B4", lw=0.65, linestyle="--", zorder=4)

    op_node(ax, 8.70, 1.00, "$\\odot$", r=0.145, ec=C_RED, fc=C_BG_RED, tc=C_RED)
    ax.text(9.72, 1.00,
            "Zero-preserving pool\n"
            "$\\sum w_{j\\to i} m_{j\\to i} / (\\sum w_{j\\to i}\\!+\\!1)$\n"
            "$\\to c^{\\mathrm{wave}}_{i,t}$ (Eq. 23, no LN)",
            fontsize=7.35, color=C_INK, ha="center", va="center", linespacing=1.44, zorder=5)
    wire(ax, [(8.70, 1.42), (8.70, 1.15)], color=C_RED, lw=0.95)
    wire(ax, [(8.85, 1.00), (8.98, 1.00)], color=C_RED, lw=0.95)

    # =========================================================================
    # 4. CLEAN ORTHOGONAL INTER-MODULE WIRES (ZERO text/border collisions!)
    # =========================================================================
    # Corridor graph -> Dual-Phase Kinematics
    wire(ax, [(2.30, 1.56), (2.84, 1.56)], color=C_INK)

    # Fast TCN -> downward tap into Kinematics (x=3.08, left of title!) & horizontal branch in wide middle corridor -> Module 2 (x=7.64, right of title!)
    wire(ax, [(3.08, 3.84), (3.08, 2.80)], color=C_NAVY, lw=1.0)
    ax.text(3.00, 3.42, "$h^f_{i,0:D-1}$", fontsize=7.65, color=C_NAVY, ha="right", va="center", zorder=6)
    wire(ax, [(3.08, 3.42), (7.64, 3.42), (7.64, 2.80)], color=C_NAVY, lw=1.0)
    ax.text(5.40, 3.44, "cache $z_{i,\\ell}=[W_z h^f_{i,\\ell},\\, x^{\\mathrm{tgt}}_{i,\\ell},\\, \\tilde{z}_{i,\\ell}]$",
            fontsize=7.6, color=C_NAVY, ha="center", va="bottom",
            bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none"), zorder=6)

    # Kinematics -> Characteristic-Cone Gather
    wire(ax, [(5.12, 2.15), (5.48, 2.15)], color=C_NAVY, lw=1.05)
    ax.text(5.30, 2.25, "$\\tau^{(r)}_j$", fontsize=7.9, color=C_NAVY, ha="center", va="bottom", zorder=6)

    # Kinematics -> bottom bus -> Echo Gate (enters Gate cleanly at left of Gate via x=8.12 with crisp bridge!)
    wire(ax, [(3.98, 0.56), (3.98, 0.35), (8.12, 0.35), (8.12, 2.18), (8.36, 2.18)], color=C_RED, lw=1.0)
    ax.text(6.18, 0.37, "alignment posterior $p^{\\mathrm{align}}_{j\\to i}$ & health mask $m^{\\mathrm{valid}}_j$",
            fontsize=7.55, color=C_RED, ha="center", va="bottom",
            bbox=dict(boxstyle="square,pad=0.04", facecolor=C_BG_NVY, edgecolor="none"), zorder=6)

    # Characteristic-Cone Msg -> Echo Gate multiply node (white halo at single wire crossing x=8.12!)
    ax.plot([8.06, 8.18], [1.00, 1.00], color=C_BG_NVY, lw=3.8, zorder=5.4)
    wire(ax, [(7.88, 1.00), (8.55, 1.00)], color=C_NAVY, lw=1.05, z=5.8)
    ax.text(8.05, 1.14, "$m_{j\\to i}$", fontsize=7.65, color=C_NAVY, ha="center", va="bottom",
            bbox=dict(boxstyle="square,pad=0.03", facecolor=C_BG_NVY, edgecolor="none"), zorder=6)

    # =========================================================================
    # 5. RIGHT COLUMN: HORIZON-AWARE READOUT (Eq. 24; wide gutter x=10.72..11.30!)
    # =========================================================================
    box(ax, 11.32, 0.56, 2.94, 4.68, fc="white", ec=C_NAVY, lw=1.15, ls="-", r=0.08, z=2)
    rect_r = Rectangle((11.335, 4.91), 2.91, 0.315, facecolor="#E6F0F8", edgecolor="none", zorder=2.2)
    ax.add_patch(rect_r)
    ax.plot([11.32, 14.26], [4.91, 4.91], color=C_NAVY, lw=0.70, zorder=2.4)
    ax.text(12.79, 5.065, "Horizon-Aware Readout (Eq. 24)",
            fontsize=8.35, fontweight="bold", color=C_NAVY, ha="center", va="center", zorder=3)

    # Branch 1: Health-gated persistence anchor
    box(ax, 11.50, 3.88, 1.72, 0.80, fc=C_BG_GRY, ec=C_SLATE, lw=0.85, r=0.05, z=3)
    ax.text(12.36, 4.28, "Persistence anchor\n$\\sigma(\\beta_h)\\, m^{\\mathrm{valid}}_{i,t}\\, x^{\\mathrm{tgt}}_{i,t}$",
            fontsize=7.55, color=C_INK, ha="center", va="center", linespacing=1.32, zorder=5)

    # Branch 2: Base prediction head
    box(ax, 11.50, 2.60, 1.72, 0.80, fc=C_BG_GRY, ec=C_SLATE, lw=0.85, r=0.05, z=3)
    ax.text(12.36, 3.00, "Base head\n$f_{\\mathrm{base}}([h^{\\mathrm{base}}_{i,t},\\, e_i])$",
            fontsize=7.55, color=C_INK, ha="center", va="center", linespacing=1.32, zorder=5)

    # Branch 3: Horizon-gated wave head
    box(ax, 11.50, 1.24, 1.72, 0.90, fc=C_BG_NVY, ec=C_NAVY, lw=0.95, r=0.05, z=3)
    ax.text(12.36, 1.69, "Horizon-gated wave\n$\\gamma_h\\, f_{\\mathrm{wave}}([h^{\\mathrm{base}}_{i,t},\\, c^{\\mathrm{wave}}_{i,t},\\, e_i])$",
            fontsize=7.45, color=C_NAVY, ha="center", va="center", linespacing=1.32, zorder=5)

    # Circular summing node + crisp exiting output arrow to Y_hat outside right border!
    op_node(ax, 13.72, 3.00, "$\\oplus$", r=0.17, ec=C_NAVY, fc="#E6F0F8", tc=C_NAVY)
    wire(ax, [(13.22, 4.28), (13.72, 4.28), (13.72, 3.18)], color=C_INK, lw=0.95)
    wire(ax, [(13.22, 3.00), (13.54, 3.00)], color=C_INK, lw=0.95)
    wire(ax, [(13.22, 1.69), (13.72, 1.69), (13.72, 2.82)], color=C_NAVY, lw=1.05)

    wire(ax, [(13.89, 3.00), (14.62, 3.00)], color=C_NAVY, lw=1.25)
    ax.text(14.52, 3.18, "$\\hat{Y}^{(1:H)}_{i,t}$", fontsize=9.8, fontweight="bold", color=C_NAVY, ha="center", va="bottom", zorder=7)
    ax.text(12.79, 0.85, "All $w_{j\\to i}\\!=\\!0 \\Rightarrow c^{\\mathrm{wave}}_{i,t}\\!\\equiv\\!\\mathbf{0}$ (base fallback)",
            fontsize=7.45, style="italic", color=C_RED, ha="center", va="center", zorder=5)

    # Top persistence skip wire across top margin
    wire(ax, [(1.21, 5.24), (1.21, 5.56), (12.36, 5.56), (12.36, 4.68)], color=C_SLATE, lw=0.90, ls=":")
    ax.text(6.65, 5.58, "health-gated persistence skip ($m^{\\mathrm{valid}}_{i,t},\\, x^{\\mathrm{tgt}}_{i,t}$)",
            fontsize=7.6, color=C_SLATE, ha="center", va="bottom", zorder=6)

    # Base encoder output h^base -> Base head & Wave head (clean wide gutter at x=10.96)
    wire(ax, [(10.44, 4.46), (10.96, 4.46), (10.96, 3.00), (11.50, 3.00)], color=C_INK, lw=1.05)
    wire(ax, [(10.96, 3.00), (10.96, 1.88), (11.50, 1.88)], color=C_INK, lw=1.05)
    ax.text(10.96, 3.82, "$h^{\\mathrm{base}}_{i,t}$", fontsize=8.0, color=C_INK, ha="center", va="center",
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none"), zorder=6)

    # WaveGate output c^wave -> Wave head
    wire(ax, [(10.56, 1.00), (10.96, 1.00), (10.96, 1.48), (11.50, 1.48)], color=C_NAVY, lw=1.15)
    ax.text(10.96, 0.88, "$c^{\\mathrm{wave}}_{i,t}$", fontsize=8.0, color=C_NAVY, ha="center", va="top", zorder=6)

    png_path = out_dir / "fig4_architecture.png"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"Saved -> {png_path}")


if __name__ == "__main__":
    main()
