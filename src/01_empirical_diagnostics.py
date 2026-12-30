# -*- coding: utf-8 -*-
"""
01_empirical_diagnostics.py
Section 3 model-free empirical diagnostics across four public freeway networks
(PEMS04, PEMS08, METR-LA, and PEMS-BAY):
  1. Directional cross-correlation lead-lag asymmetry reversal across free-flow vs. congested regimes
     with pair-level bootstrap 95% CIs and p-values (B = 2,000)
  2. Fixed-baseline out-of-sample single-edge residual utility (Aligned vs. Ambiguous vs. Counter-Physical Echo;
     plus pooled-regime sensitivity check) with 95% 24-hour moving-block bootstrap confidence intervals
  3. Distance-normalized arrival-lag stretching across speed-ratio quintiles Q1..Q5 (all 4 networks)

Outputs:
  - results/stage0_final_real.json (Table 2 & Fig. 2a-b)
  - results/stage0_diagnostics.json (Table 2 & Fig. 2c)
"""
from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("WAVEGATE_HOME", SRC_DIR.parent))
DATA_ROOT = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def load_ds(name: str):
    if name in ("PEMS04", "PEMS08"):
        d = DATA_ROOT / name
        data = np.load(d / f"{name}.npz")["data"].astype(np.float64)
        flow, occ, speed = data[:, :, 0], data[:, :, 1], data[:, :, 2]
        df = pd.read_csv(d / f"{name}.csv")
        edges = [(int(r["from"]), int(r["to"]), float(r["cost"])) for _, r in df.iterrows() if r["cost"] > 0]
        return speed, flow, occ, edges
    if name == "METR-LA":
        df_s = pd.read_hdf(DATA_ROOT / "METR-LA" / "metr-la.h5")
        id2idx = {str(c): i for i, c in enumerate(df_s.columns)}
        speed = df_s.values.astype(np.float64)
        df_e = pd.read_csv(DATA_ROOT / "METR-LA" / "distances_la_2012.csv")
        edges = [
            (id2idx[str(int(r["from"]))], id2idx[str(int(r["to"]))], float(r["cost"]))
            for _, r in df_e.iterrows()
            if str(int(r["from"])) in id2idx and str(int(r["to"])) in id2idx and int(r["from"]) != int(r["to"]) and r["cost"] > 0
        ]
        return speed, None, None, edges
    if name == "PEMS-BAY":
        df_s = pd.read_hdf(DATA_ROOT / "PEMS-BAY" / "pems-bay.h5")
        id2idx = {str(c): i for i, c in enumerate(df_s.columns)}
        speed = df_s.values.astype(np.float64)
        df_e = pd.read_csv(DATA_ROOT / "PEMS-BAY" / "distances_bay_2017.csv", header=None, names=["from", "to", "cost"])
        edges = [
            (id2idx[str(int(r["from"]))], id2idx[str(int(r["to"]))], float(r["cost"]))
            for _, r in df_e.iterrows()
            if str(int(r["from"])) in id2idx and str(int(r["to"])) in id2idx and int(r["from"]) != int(r["to"]) and r["cost"] > 0
        ]
        return speed, None, None, edges
    raise ValueError(f"Unsupported dataset: {name}")


def get_directed_corridors(N: int, edges, min_m: float = 800.0, max_m: float = 4000.0, max_hops: int = 8):
    cost_map = {}
    for u, v, c in edges:
        if (u, v) not in cost_map or c < cost_map[(u, v)]:
            cost_map[(u, v)] = c
    adj = [[] for _ in range(N)]
    for (u, v), c in cost_map.items():
        if c <= max_m and ((v, u) not in cost_map or c < 0.7 * cost_map[(v, u)]):
            adj[u].append((v, c))
    pairs = []
    for src in range(N):
        best = {src: 0.0}
        q = deque([(src, 0.0, 0)])
        while q:
            cur, dist, hop = q.popleft()
            if hop >= max_hops:
                continue
            for nxt, w in adj[cur]:
                nd = dist + w
                if nd <= max_m and (nxt not in best or nd < best[nxt]):
                    best[nxt] = nd
                    q.append((nxt, nd, hop + 1))
        for dst, dist in best.items():
            if dst != src and min_m <= dist <= max_m:
                pairs.append((src, dst, dist))
    return pairs


def parabolic_peak(lags_min: np.ndarray, vals: np.ndarray):
    idx = int(np.argmax(vals))
    peak_grid = float(lags_min[idx])
    peak_val = float(vals[idx])
    if 0 < idx < len(vals) - 1:
        y_l, y_c, y_r = vals[idx - 1], vals[idx], vals[idx + 1]
        denom = y_l - 2.0 * y_c + y_r
        if denom < -1e-12:
            delta = float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5))
            step = float(lags_min[1] - lags_min[0])
            return peak_grid, peak_val, peak_grid + delta * step
    return peak_grid, peak_val, peak_grid


def pair_boot(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    v = vals[np.isfinite(vals)]
    n = len(v)
    if n < 5:
        return {"mean": float("nan"), "ci95": float("nan"), "p_val": 1.0, "n": int(n)}
    obs = float(np.mean(v))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = v[idx].mean(axis=1)
    se = float(np.std(bm, ddof=1))
    p = float(2.0 * np.mean(bm <= 0.0)) if obs >= 0 else float(2.0 * np.mean(bm >= 0.0))
    return {"mean": obs, "ci95": 1.96 * se, "p_val": min(max(p, 1.0 / n_boot), 1.0), "n": int(n)}


def block_boot(ts: np.ndarray, block: int = 288, n_boot: int = 1000, seed: int = 42) -> dict:
    v = ts[np.isfinite(ts)]
    n = len(v)
    if n < 30:
        return {"mean": float("nan"), "ci95": float("nan"), "p_val": 1.0, "n": int(n)}
    obs = float(np.mean(v))
    rng = np.random.default_rng(seed)
    b = min(block, max(n // 5, 1))
    nb = int(np.ceil(n / b))
    ms = max(n - b, 1)
    bm = np.empty(n_boot)
    for k in range(n_boot):
        st = rng.integers(0, ms, size=nb)
        idx = np.concatenate([np.arange(s, min(s + b, n)) for s in st])[:n]
        bm[k] = np.mean(v[idx])
    se = float(np.std(bm, ddof=1))
    p = float(2.0 * np.mean(bm <= 0.0)) if obs >= 0 else float(2.0 * np.mean(bm >= 0.0))
    return {"mean": obs, "se": se, "ci95": 1.96 * se, "p_val": min(max(p, 1.0 / n_boot), 1.0), "n": int(n)}


def causal_diurnal_detrend(x: np.ndarray, steps_per_day: int = 288) -> np.ndarray:
    T, N = x.shape
    innov = np.zeros_like(x)
    sums = np.zeros((2, steps_per_day, N), dtype=np.float64)
    cnts = np.zeros((2, steps_per_day, N), dtype=np.float64)
    global_sum = np.zeros(N, dtype=np.float64)
    for t in range(T):
        wk = 0 if ((t // steps_per_day) % 7) < 5 else 1
        tod = t % steps_per_day
        if cnts[wk, tod, 0] > 0:
            innov[t] = x[t] - sums[wk, tod] / cnts[wk, tod]
        elif t > 0:
            innov[t] = x[t] - global_sum / t
        sums[wk, tod] += x[t]
        cnts[wk, tod] += 1.0
        global_sum += x[t]
    return innov


def compute_quintile_lag_stretching(speed: np.ndarray, ratio: np.ndarray, pairs, start_t: int = 288 * 5) -> dict:
    T = speed.shape[0]
    lags = np.arange(-6, 7)
    lags_min = lags * 5.0
    max_lag = 6
    innov = causal_diurnal_detrend(speed, steps_per_day=288)
    q_lags = {f"Q{q}": [] for q in range(1, 6)}

    for u, d, dist_m in pairs:
        if dist_m < 1000.0:
            continue
        r_pair = np.minimum(ratio[start_t : T - max_lag, u], ratio[start_t : T - max_lag, d])
        qs = np.percentile(r_pair, [0, 20, 40, 60, 80, 100])
        for qi in range(5):
            lo, hi = qs[qi], qs[qi + 1]
            m = (r_pair >= lo) & (r_pair < hi) if qi < 4 else (r_pair >= lo) & (r_pair <= hi)
            if m.sum() < 150:
                continue
            vals = np.array([
                float(np.corrcoef(innov[start_t - l : T - max_lag - l, u][m], innov[start_t : T - max_lag, d][m])[0, 1])
                if (innov[start_t - l : T - max_lag - l, u][m].std() > 1e-6 and innov[start_t : T - max_lag, d][m].std() > 1e-6)
                else 0.0
                for l in lags
            ])
            _, peak_r, sub_lag = parabolic_peak(lags_min, vals)
            if peak_r > 0.10 and abs(sub_lag) > 0.25:
                lag_per_3km = abs(sub_lag) * (3000.0 / dist_m)
                if 0.5 <= lag_per_3km <= 25.0:
                    q_lags[f"Q{qi + 1}"].append((lag_per_3km, sub_lag))

    summary = {}
    rng = np.random.default_rng(42)
    for qk, arr in q_lags.items():
        if len(arr) >= 5:
            vals = np.array([a[0] for a in arr])
            med = float(np.median(vals))
            b_meds = [float(np.median(rng.choice(vals, size=len(vals), replace=True))) for _ in range(1000)]
            summary[qk] = {
                "n_pairs": len(arr),
                "median_lag_per_3km_min": med,
                "ci95_min": float(1.96 * np.std(b_meds, ddof=1)),
            }
    return summary


def run_all() -> None:
    out_final = {}
    out_quint = {}

    for name in ["PEMS04", "PEMS08", "METR-LA", "PEMS-BAY"]:
        speed, flow, _, edges = load_ds(name)
        T, N = speed.shape
        train_end = int(T * 0.6)
        vf = np.array([
            np.percentile(speed[:train_end, i][speed[:train_end, i] > 1.0], 95)
            if np.any(speed[:train_end, i] > 1.0)
            else 65.0
            for i in range(N)
        ])
        ratio = speed / (vf[None, :] + 1e-6)
        pairs = get_directed_corridors(N, edges, 800.0, 4000.0, 8)
        lags = np.arange(-6, 7)
        start_t = 288 * 5

        # 1. Directional cross-correlation asymmetry
        ccf_res = {}
        channels = [("speed_diff", np.diff(speed, axis=0, prepend=speed[:1]))]
        if flow is not None:
            channels.append(("flow_diff", np.diff(flow, axis=0, prepend=flow[:1])))
        for cname, sig in channels:
            sig = sig.copy()
            sig[speed <= 1.0] = np.nan
            ff_rows, cg_rows = [], []
            for u, d, _ in pairs[:1000]:
                ru = ratio[start_t : T - 6, u]
                rd = ratio[start_t : T - 6, d]
                m_ff = (ru > 0.88) & (rd > 0.88)
                m_cg = (ru < 0.72) & (rd < 0.72) & (speed[start_t : T - 6, u] > 1.0) & (speed[start_t : T - 6, d] > 1.0)
                for m, bkt in [(m_ff, ff_rows), (m_cg, cg_rows)]:
                    if m.sum() >= 150:
                        r = []
                        for l in lags:
                            xu = sig[start_t - l : T - 6 - l, u][m]
                            xd = sig[start_t : T - 6, d][m]
                            ok = np.isfinite(xu) & np.isfinite(xd)
                            if ok.sum() >= 100 and xu[ok].std() > 1e-6 and xd[ok].std() > 1e-6:
                                r.append(float(np.corrcoef(xu[ok], xd[ok])[0, 1]))
                            else:
                                r.append(np.nan)
                        if np.all(np.isfinite(r)):
                            bkt.append(r)
            ff_m = np.mean(ff_rows, axis=0) if ff_rows else np.zeros(len(lags))
            cg_m = np.mean(cg_rows, axis=0) if cg_rows else np.zeros(len(lags))
            ff_arr = np.array(ff_rows) if ff_rows else np.zeros((0, len(lags)))
            cg_arr = np.array(cg_rows) if cg_rows else np.zeros((0, len(lags)))
            ff_pair_a = (ff_arr[:, lags > 0].sum(axis=1) - ff_arr[:, lags < 0].sum(axis=1)) if len(ff_arr) else np.array([])
            cg_pair_a = (cg_arr[:, lags > 0].sum(axis=1) - cg_arr[:, lags < 0].sum(axis=1)) if len(cg_arr) else np.array([])
            bf = pair_boot(ff_pair_a)
            bc = pair_boot(cg_pair_a)
            ccf_res[cname] = {
                "n_ff": len(ff_rows),
                "n_cg": len(cg_rows),
                "ff_asym": float(bf["mean"]),
                "ff_ci95": float(bf["ci95"]),
                "ff_p": float(bf["p_val"]),
                "cg_asym": float(bc["mean"]),
                "cg_ci95": float(bc["ci95"]),
                "cg_p": float(bc["p_val"]),
                "ff": [round(float(x), 4) for x in ff_m],
                "cg": [round(float(x), 4) for x in cg_m],
            }

        # 2. Fixed-baseline OOS single-edge residual utility (H = 15 min, 30 min)
        #    Target AR(6) + intercept w0 is fitted on ALL training steps and held strictly fixed;
        #    only the 4 neighbor weights are fitted to baseline residuals r_tr (eliminating target-AR regime-shift confound).
        target_clean = pd.DataFrame(speed.copy()).replace(0.0, np.nan).ffill().bfill().values
        tod_idx = np.arange(T) % 288
        tr_mean = np.zeros((288, N))
        for td in range(288):
            tr_mean[td] = target_clean[:train_end][tod_idx[:train_end] == td].mean(axis=0)
        innov = target_clean - tr_mean[tod_idx]

        util_res = {}
        util_pooled_res = {}
        for horizon in [3, 6]:
            ar_l = 6
            idx_tr = np.arange(ar_l, train_end - horizon)
            idx_te = np.arange(train_end + ar_l, T - horizon)
            T_te = len(idx_te)
            s_aln, c_aln = np.zeros(T_te), np.zeros(T_te)
            s_amb, c_amb = np.zeros(T_te), np.zeros(T_te)
            s_ech, c_ech = np.zeros(T_te), np.zeros(T_te)
            sp_aln, cp_aln = np.zeros(T_te), np.zeros(T_te)
            sp_amb, cp_amb = np.zeros(T_te), np.zeros(T_te)
            sp_ech, cp_ech = np.zeros(T_te), np.zeros(T_te)

            step_p = max(1, len(pairs) // 400)
            for u, d, _ in pairs[::step_p]:
                for src, dst, sign in [(u, d, +1), (d, u, -1)]:
                    y_tr = innov[idx_tr + horizon, dst] - innov[idx_tr, dst]
                    y_te = innov[idx_te + horizon, dst] - innov[idx_te, dst]
                    var_y = np.var(y_tr) + 1e-6

                    X0_tr = np.column_stack([np.ones(len(idx_tr))] + [innov[idx_tr - k, dst] for k in range(ar_l)])
                    X0_te = np.column_stack([np.ones(len(idx_te))] + [innov[idx_te - k, dst] for k in range(ar_l)])
                    Z_tr = np.column_stack([innov[idx_tr - k, src] - innov[idx_tr - k - 1, src] for k in range(4)])
                    Z_te = np.column_stack([innov[idx_te - k, src] - innov[idx_te - k - 1, src] for k in range(4)])

                    I0 = np.eye(X0_tr.shape[1]); I0[0, 0] = 0.0
                    Iz = np.eye(Z_tr.shape[1])
                    w0 = np.linalg.solve(X0_tr.T @ X0_tr + 1.0 * I0, X0_tr.T @ y_tr)
                    r_tr = y_tr - X0_tr @ w0
                    r_te = y_te - X0_te @ w0
                    e0 = r_te ** 2

                    r_dst_tr, r_src_tr = ratio[idx_tr, dst], ratio[idx_tr, src]
                    m_fit = ((r_dst_tr > 0.88) & (r_src_tr > 0.88)) if sign == +1 else ((r_dst_tr < 0.72) & (r_src_tr < 0.72))
                    if m_fit.sum() < 100:
                        m_fit = np.ones(len(idx_tr), dtype=bool)
                    w_nb = np.linalg.solve(Z_tr[m_fit].T @ Z_tr[m_fit] + 5.0 * Iz, Z_tr[m_fit].T @ r_tr[m_fit])
                    e1 = (r_te - Z_te @ w_nb) ** 2
                    u_val = np.clip((e0 - e1) / var_y, -2.0, 2.0)

                    w_nb_pool = np.linalg.solve(Z_tr.T @ Z_tr + 5.0 * Iz, Z_tr.T @ r_tr)
                    e1_p = (r_te - Z_te @ w_nb_pool) ** 2
                    up_val = np.clip((e0 - e1_p) / var_y, -2.0, 2.0)

                    r_dst_te, r_src_te = ratio[idx_te, dst], ratio[idx_te, src]
                    v_ok = (speed[idx_te, dst] > 1.0) & (speed[idx_te, src] > 1.0)
                    is_ff = (r_dst_te > 0.88) & (r_src_te > 0.88) & v_ok
                    is_cg = (r_dst_te < 0.72) & (r_src_te < 0.72) & v_ok
                    is_amb = (~is_ff) & (~is_cg) & v_ok

                    m_aln = is_ff if sign == +1 else is_cg
                    m_ech = is_cg if sign == +1 else is_ff

                    s_aln[m_aln] += u_val[m_aln]; c_aln[m_aln] += 1.0
                    s_amb[is_amb] += u_val[is_amb]; c_amb[is_amb] += 1.0
                    s_ech[m_ech] += u_val[m_ech]; c_ech[m_ech] += 1.0

                    sp_aln[m_aln] += up_val[m_aln]; cp_aln[m_aln] += 1.0
                    sp_amb[is_amb] += up_val[is_amb]; cp_amb[is_amb] += 1.0
                    sp_ech[m_ech] += up_val[m_ech]; cp_ech[m_ech] += 1.0

            ts_a = np.where(c_aln > 0, s_aln / np.maximum(c_aln, 1.0), np.nan) * 100.0
            ts_m = np.where(c_amb > 0, s_amb / np.maximum(c_amb, 1.0), np.nan) * 100.0
            ts_e = np.where(c_ech > 0, s_ech / np.maximum(c_ech, 1.0), np.nan) * 100.0
            util_res[f"H{horizon * 5}m"] = {
                "aligned": block_boot(ts_a),
                "ambiguous": block_boot(ts_m),
                "echo": block_boot(ts_e),
            }
            tsp_a = np.where(cp_aln > 0, sp_aln / np.maximum(cp_aln, 1.0), np.nan) * 100.0
            tsp_m = np.where(cp_amb > 0, sp_amb / np.maximum(cp_amb, 1.0), np.nan) * 100.0
            tsp_e = np.where(cp_ech > 0, sp_ech / np.maximum(cp_ech, 1.0), np.nan) * 100.0
            util_pooled_res[f"H{horizon * 5}m"] = {
                "aligned": block_boot(tsp_a),
                "ambiguous": block_boot(tsp_m),
                "echo": block_boot(tsp_e),
            }

        out_final[name] = {
            "n_pairs": len(pairs),
            "ccf": ccf_res,
            "util_x1e2": util_res,
            "util_pooled_x1e2": util_pooled_res,
        }
        out_quint[name] = {"diag3_quintile_lags": compute_quintile_lag_stretching(speed, ratio, pairs)}

        print(f"\n=== {name} (pairs={len(pairs)}) ===")
        for cn, cv in ccf_res.items():
            print(f"  CCF[{cn:10s}] FF_asym={cv['ff_asym']:+.4f} (n={cv['n_ff']}) | CG_asym={cv['cg_asym']:+.4f} (n={cv['n_cg']})")
        for hk, hv in util_res.items():
            print(
                f"  Util[{hk}] Aln={hv['aligned']['mean']:+.3f}+/-{hv['aligned']['ci95']:.3f} | "
                f"Amb={hv['ambiguous']['mean']:+.3f}+/-{hv['ambiguous']['ci95']:.3f} | "
                f"Echo={hv['echo']['mean']:+.3f}+/-{hv['echo']['ci95']:.3f}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "stage0_final_real.json").write_text(json.dumps(out_final, indent=2), encoding="utf-8")
    (RESULTS_DIR / "stage0_diagnostics.json").write_text(json.dumps(out_quint, indent=2), encoding="utf-8")
    print(f"\nSaved diagnostics to {RESULTS_DIR}")


if __name__ == "__main__":
    run_all()
