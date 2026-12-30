# WaveGate: Wave-Directed Message Passing with Echo Abstention for Traffic Forecasting

Official code and verified out-of-sample result archives accompanying the manuscript submitted to *Engineering Applications of Artificial Intelligence (EAAI)* (**WaveGate: Wave-Directed Message Passing with Echo Abstention for Traffic Forecasting** by Lutao Zheng, Jingjing Su, Chenxiao Zhang, and Chuyue Lou).

<p align="center">
  <img src="figures/fig4_architecture.png" width="96%" alt="WaveGate Architecture"/>
</p>

## Overview

Prevailing spatio-temporal graph neural networks (STGNNs) aggregate upstream and downstream detector states on a shared physical-time grid with weights that do not depend on the direction in which traffic disturbances currently travel. Kinematic wave theory (Lighthill–Whitham–Richards with Newell's triangular fundamental diagram) shows that this premise breaks down across traffic regimes:

- **Direction reversal & counter-physical echo:** Free-flow perturbations propagate forward at $+c^+ \approx 80\text{--}110\text{ km/h}$ (upstream leads downstream), whereas congestion shockwaves propagate backward at $-c^- \approx -15\text{ to }-25\text{ km/h}$ (downstream bottlenecks lead upstream). Messages routed against the active wave direction carry stale disturbances that have already passed the target sensor—a failure mode we term **counter-physical echo**—degrading out-of-sample accuracy across all four diagnosed public freeway networks.
- **Multi-fold travel-time stretching:** Corridor arrival lags stretch $7.4\times\text{--}12.8\times$ between free flow and deep congestion across all four diagnosed networks, proving that no constant physical lookback window remains phase-aligned across regimes (Proposition 1).

**WaveGate** resolves both failure modes in strictly causal $\mathcal{O}(|E_{\mathrm{corr}}|)$ directional wave complexity (adding a constant **`+38.0k`** wave-layer parameters across all five benchmarks) through four tightly coupled components:

1. **Spatio-Temporal Base Encoder:** A dual-pathway fast/slow causal temporal convolutional encoder ($d_h = 80$) with static node and spatio-temporal adaptive embeddings paired with health-masked residual dynamic attention that prevents faulty detector readings from leaking across non-corridor edges.
2. **Physics-Bounded Dual-Phase Wave Kinematics:** Learns strictly bounded forward ($c^+$) and backward ($c^-$) wave speeds, constructs strictly monotone discrete characteristic clocks $\tau^{(r)}$ with exact interior lookback coverage (Proposition 4), and outputs a physics-bounded coherent corridor alignment posterior $p_{j \to i}^{\mathrm{align}}$ anchored on downstream congestion.
3. **Characteristic-Cone Alignment:** Performs 4-point piecewise-linear gather in learned characteristic time ($\tilde{\tau}_{\mathrm{start}}$ plus preview steps $k \in \{2, 4, 8\}$), advecting latent states alongside explicit target and innovation channels, with pre-gating normalization so total abstention yields an exact zero wave context.
4. **Soft-Threshold Echo Abstention Gate & Horizon-Aware Readout:** Applies Proposition 3(iv)'s soft-threshold abstention rule $w_{j \to i} = m_j^{\mathrm{valid}} \max(p_{j \to i}^{\mathrm{align}} s_{j \to i} - \lambda, 0) / (p_{j \to i}^{\mathrm{align}} s_{j \to i} + \kappa)$ to prune counter-physical, ambiguous, or faulty edges to exact zero, and fuses the wave context with a health-gated persistence anchor and horizon-aware readout.

---

## Repository Structure

```text
.
├── src/
│   ├── 01_empirical_diagnostics.py    # Sec. 3 model-free lead-lag asymmetry, OOS single-edge utility, & quintile lag stretching (Table 2, Fig. 2)
│   ├── 02_wavegate_data.py            # Causal K-hop corridor tensors, Edie 20ft×5s NGSIM grid builder, gap-purged splits, slice & Newey–West HAC DM metrics
│   ├── 03_wavegate_models.py          # Frozen WaveGate (Eqs. 12–24, 5 ablation modes) + 7 macroscopic & 5 microscopic baselines
│   ├── 04_run_macro_benchmarks.py     # Resumable 3-seed macroscopic suite (METR-LA, PEMS-BAY, PEMS08), ablations, & 21 Newey–West HAC DM tests (Tables 4–6)
│   ├── 05_run_ngsim_and_fault.py      # Prop. 4 microscopic NGSIM (US-101, I-80, L_max=400 ft) 3-seed suite & METR-LA 0–30% detector-outage stress test (Tables 6–7, Figs. 5–6)
│   └── 06_profile_deployment.py       # Modular +38.0k wave overhead, VRAM (B=64), GPU/CPU B=1 latency, & real-time deployment margins across all 5 benchmarks (Table 8)
├── scripts/
│   ├── make_fig1_concept.py           # Vector-grade Fig. 1 (Newell FD, space–time characteristic cone, soft-threshold abstention rule)
│   ├── make_fig4_architecture.py      # Vector-grade Fig. 4 (WaveGate architecture synchronized 1:1 with Eqs. 12–24)
│   ├── render_figures.py              # Regenerates all 6 publication figures (Figs. 1–6) directly from results/
│   └── emit_latex_tables.py           # Reproduces and verifies all summary metrics for Tables 2 and 4–8 directly from results/
├── results/
│   ├── stage0_final_real.json         # Verified Sec. 3 lead-lag CIs & fixed-baseline OOS residual utility across 4 networks
│   ├── stage0_diagnostics.json        # Verified Sec. 3 speed-ratio quintile arrival-lag stretching (all 4 networks)
│   ├── v4_full_summary.json           # Frozen 3-seed WaveGate macroscopic benchmark, ablations, & 21 Newey–West HAC DM tests
│   ├── plan2_summary.json             # Verified 3-seed macroscopic archive for all 7 baselines (METR-LA, PEMS-BAY, PEMS08)
│   ├── PEMS08_WaveGateV4_full_s42.json# Matched seed-42 PEMS08 full checkpoint log for Table 6
│   ├── PEMS-BAY_WaveGateV4_full_s42.json # Matched seed-42 PEMS-BAY full checkpoint log
│   ├── ngsim_prop4_v4.json            # Prop. 4 3-seed WaveGate & ablations on NGSIM US-101 and I-80 (L_max = 400 ft)
│   ├── ngsim_v3_results.json          # 3-seed microscopic baseline archive (EKF, PINN, PIDL, Graph WaveNet, TEg-STGNN)
│   ├── fault_stress_metrla_v4.json    # METR-LA 0–30% matched 25-epoch outage stress curves (WaveGate variants, TEg-STGNN, Graph WaveNet)
│   ├── fig6_ngsim_us101_v4.npz        # Held-out US-101 30-s ahead shockwave speed fields for Fig. 6
│   ├── deploy_all5_v4.json            # 5-benchmark warmed-up modular parameter, VRAM, GPU/CPU latency, & deployment margins (Table 8)
│   └── peer_cost_warm_metrla.json     # Back-to-back warmed-up 8-model METR-LA peer runtime/VRAM benchmark (Table B.10)
├── figures/                           # High-resolution publication figures (Figs. 1–6)
├── run_full_suite.sh                  # End-to-end replication shell script
├── requirements.txt
└── LICENSE
```

---

## Quick Verification & Figure Reproduction (No GPU Required)

All manuscript tables (`Tables 2, 4, 5, 6, 7, 8`) and publication figures (`Figs. 1–6`) can be reproduced locally in seconds directly from the verified archives in `results/`:

```bash
pip install -r requirements.txt
python scripts/emit_latex_tables.py
python scripts/render_figures.py
```

---

## Full End-to-End Replication Protocol

> **Note on Public Traffic Benchmark Data:** Raw detector archives (`METR-LA`, `PEMS-BAY`, `PEMS04`, `PEMS08`) and microscopic vehicle trajectories (`NGSIM US-101` and `I-80`, U.S. Federal Highway Administration) are obtained from their standard public archives rather than redistributed in bulk. Place the downloaded files under `data/` using the layout below:

```text
data/
├── METR-LA/   (metr-la.h5, distances_la_2012.csv)
├── PEMS-BAY/  (pems-bay.h5, distances_bay_2017.csv)
├── PEMS04/    (PEMS04.npz, PEMS04.csv)
├── PEMS08/    (PEMS08.npz, PEMS08.csv)
└── NGSIM/     (i101_trajectories-*.txt, i80_trajectories-*.txt)
```

Then execute the complete pipeline (or run individual stages):

```bash
bash run_full_suite.sh
```

Individual stages:
1. **Section 3 model-free diagnostics:** `python src/01_empirical_diagnostics.py`
2. **Macroscopic 3-seed benchmarks & ablations:** `python src/04_run_macro_benchmarks.py --datasets METR-LA,PEMS-BAY,PEMS08 --seeds 42,43,44`
3. **Microscopic Prop. 4 NGSIM suite & METR-LA outage stress test:** `python src/05_run_ngsim_and_fault.py --task all --seeds 42,43,44`
4. **Deployment overhead profiling & figure/table verification:** `python src/06_profile_deployment.py --peer && python scripts/render_figures.py && python scripts/emit_latex_tables.py`

All experiments were executed on a single NVIDIA DGX Spark (GB10 GPU, 20-core ARM Grace CPU, 121 GiB unified memory) using `bfloat16` mixed precision.

---

## Key Verified Out-of-Sample Results (3-Seed Mean)

- **Macroscopic Freeway Forecasting (Tables 4–5, 3 seeds):** Achieves the best performance across **every reported index (23/23 in Table 4 and 9/9 in Table 5)** against seven baselines (`DCRNN`, `DPSTGC`, `D²STGNN`, `Graph WaveNet`, `PDFormer`, `STAEformer`, `TEg-STGNN`) on **METR-LA** (`2.950` FULL MAE, `7.731` TRANS, `25.28 min` onset lag), **PEMS-BAY** (`1.571` FULL MAE, `6.625` TRANS, `23.31 min` lag), and **PEMS08** (`14.847` FULL MAE, `29.802` TRANS, `30.43 min` lag), with all 21 pairwise Newey–West HAC Diebold–Mariano tests significant at $p < 4.0 \times 10^{-5}$ while cutting breakdown onset lag by `2.2–3.3 min` on speed networks.
- **Controlled Ablations (Table 6):** Beats its own base encoder (`w/o Wave Layer`) by 2–12 full-model standard deviations across MAE, TRANS, SEV, and onset lag on METR-LA (`2.950` vs. `2.963` MAE, `25.28` vs. `28.50 min` lag; `0.235 mph` on 15-min TRANS) and lowers NGSIM US-101/I-80 MAE by `9.3%–10.6%` relative to the base encoder (removing the wave layer increases MAE by `10.3%–11.9%`), achieving the best or second-best score in **11/11** ablation columns (`9/11` best) while organically abstaining on `46%–64%` of corridor edges.
- **Detector-Outage Resilience (Fig. 5, METR-LA 30% Stuck-Zero Outages, matched 25-epoch protocol):** Delivers the lowest error among the four compared models across every outage rate (`0%–30%`) on all three slices (`FULL: 5.50`, `TRANS: 9.30`, `SEV: 7.23 mph` at 30% outage), lowering severe-congestion MAE by **`10.4%`** over its identical health-masked base encoder (`8.07 mph`), **`24.1%`** over TEg-STGNN (`9.53 mph`), and **`50.1%`** over unmasked Graph WaveNet (`14.48 mph`).
- **Microscopic Shockwave Forecasting (Table 7, Fig. 6, Prop. 4 $L_{\max}=400\text{ ft}$):** On **NGSIM US-101**, ranks first overall (`4.826` MAE, `6.775` RMSE, `5.385` SEV ft/s), beating TEg-STGNN by `8.4%`, Graph WaveNet by `17.9%`, and physics baselines (`EKF`, `PINN`, `PIDL`) by `30%–35%`. On **NGSIM I-80**, outperforms every neural and physics-ML baseline (`5.827` MAE: `7.9%` below Graph WaveNet and `17.5%` below TEg-STGNN).
- **Lightweight Modular Deployment (Table 8):** Adds a constant **`+38.0k`** wave-layer parameters (`16.5%–21.3%` of total parameters) across all five benchmarks (`80–325` nodes), requiring **`+1.11–1.46 ms`** warmed-up GPU `B=1` delta (`2.69–4.40 ms` total), **`< 1.25 GB`** peak VRAM (`B=64`), **`6.0–48.4 ms`** warmed-up CPU-only `B=1` latency, and **`1,730×–104,700×`** real-time deployment margins.

## Citation

If you find this code or framework useful in your research, please cite:

```bibtex
@article{zheng2026wavegate,
  title={WaveGate: Wave-Directed Message Passing with Echo Abstention for Traffic Forecasting},
  author={Zheng, Lutao and Su, Jingjing and Zhang, Chenxiao and Lou, Chuyue},
  journal={Engineering Applications of Artificial Intelligence},
  year={2026},
  note={Under review}
}
```
