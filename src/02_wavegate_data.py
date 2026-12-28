# -*- coding: utf-8 -*-
"""
02_wavegate_data.py
Unified Real-Data Pipeline for WaveGate (Elsevier EAAI):
  - Supports all 6 real benchmarks: PEMS04, PEMS08, METR-LA, PEMS-BAY, NGSIM_US101, NGSIM_I80
  - Strictly chronological splits with D+H-1 gap exclusion (zero boundary leakage)
  - Training-only fitting of scalers, diurnal means, v_{f,i}, o_{c,i}, l_{eff,i}, SEV 25th speed threshold
  - Precomputed K-hop directed corridor tensors [N, K_deg] for O(|E_corr|) vectorized GPU execution
  - Evaluation slices: FULL, BREAKDOWN, RECOVERY, TRANS (BREAKDOWN|RECOVERY), SEV
  - Statistical & operational metrics: MAE, RMSE, Newey-West HAC DM test, Onset Phase Lag, Early-Warning F1
"""

from collections import deque
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

REPO_ROOT = Path(os.environ.get("WAVEGATE_HOME", Path(__file__).resolve().parent.parent))
DATA_ROOT = REPO_ROOT / "data"


def build_edie_ngsim_grid(highway: str, cache_dir: Path = None):
    if cache_dir is None:
        cache_dir = DATA_ROOT / "NGSIM"
    """
    Reconstruct 20 ft x 5 s lane-averaged (q, k, v) grid from raw NGSIM trajectory .txt files
    using Edie's (1965) generalized definitions:
      q = sum(dx) / (dX * dT)   [veh/s]
      k = sum(dt) / (dX * dT)   [veh/ft]
      v = sum(dx) / sum(dt)     [ft/s]
    Carefully stitches overlapping 15-min files at their overlap midpoint (zero double-counting!)
    and records any multi-episode gap (I-80 04:15-05:00) so training/eval windows never straddle it.
    """
    cache_file = cache_dir / f"ngsim_{highway.lower()}_edie_20ft_5s_v2.npz"
    if cache_file.exists():
        z = np.load(cache_file)
        return z["data"], z["edges"], z["ep_breaks"].tolist()

    if highway == "US101":
        # Contiguous 45-min morning peak (07:50-08:35)
        episodes = [[
            cache_dir / "i101_trajectories-0750am-0805am.txt",
            cache_dir / "i101_trajectories-0805am-0820am.txt",
            cache_dir / "i101_trajectories-0820am-0835am.txt",
        ]]
        x_min, x_max = 100.0, 1700.0  # 1600 ft -> 80 cells of 20 ft
        valid_lanes = {1, 2, 3, 4, 5}
    else:
        # I-80 has Episode 1 (04:00-04:15) and Episode 2 (05:00-05:30, separated by 45-min gap)
        episodes = [
            [cache_dir / "i80_trajectories-0400-0415.txt"],
            [
                cache_dir / "i80_trajectories-0500-0515.txt",
                cache_dir / "i80_trajectories-0515-0530.txt",
            ],
        ]
        x_min, x_max = 50.0, 1650.0  # 1600 ft -> 80 cells of 20 ft
        valid_lanes = {1, 2, 3, 4, 5, 6}

    dx_cell = 20.0
    dt_cell = 5.0
    n_cells = 80
    dt_frame = 0.1  # 10 Hz
    area = dx_cell * dt_cell

    ep_arrays = []
    ep_breaks = []
    total_len = 0

    for ep_files in episodes:
        raw_dfs = []
        for fp in ep_files:
            df = pd.read_csv(
                fp, sep=r"\s+", header=None, usecols=[0, 3, 5, 11, 13],
                names=["vid", "gtime", "y", "vel", "lane"],
                dtype={"vid": np.int32, "gtime": np.int64, "y": np.float32, "vel": np.float32, "lane": np.int16},
            )
            df = df[df["lane"].isin(valid_lanes) & (df["y"] >= x_min) & (df["y"] < x_max)]
            raw_dfs.append(df)

        # Stitch overlapping consecutive files at exact overlap midpoint to eliminate double counting
        stitched = []
        for idx, df in enumerate(raw_dfs):
            lo = -10**18
            hi = 10**18
            if idx > 0:
                lo = (int(raw_dfs[idx - 1]["gtime"].max()) + int(df["gtime"].min())) // 2
            if idx < len(raw_dfs) - 1:
                hi = (int(df["gtime"].max()) + int(raw_dfs[idx + 1]["gtime"].min())) // 2
            stitched.append(df[(df["gtime"] >= lo) & (df["gtime"] < hi)])
        full = pd.concat(stitched, ignore_index=True)

        t0 = int(full["gtime"].min())
        t_sec = (full["gtime"].values - t0) / 1000.0
        t_bin = (t_sec // dt_cell).astype(np.int32)
        x_bin = np.clip(((full["y"].values - x_min) // dx_cell).astype(np.int32), 0, n_cells - 1)
        vel = np.clip(full["vel"].values, 0.0, 120.0)

        n_tbins = int(t_bin.max()) + 1
        bin_counts = np.bincount(t_bin, minlength=n_tbins)
        good_t = np.where(bin_counts >= 800)[0]
        t_start, t_end = int(good_t[0]), int(good_t[-1])
        T_ep = t_end - t_start + 1

        mask = (t_bin >= t_start) & (t_bin <= t_end)
        tb = t_bin[mask] - t_start
        xb = x_bin[mask]
        vl = vel[mask]

        idx_flat = tb * n_cells + xb
        sum_dt = np.bincount(idx_flat, minlength=T_ep * n_cells).reshape(T_ep, n_cells) * dt_frame
        sum_dx = np.bincount(idx_flat, weights=vl * dt_frame, minlength=T_ep * n_cells).reshape(T_ep, n_cells)

        q = (sum_dx / area) * 3600.0 / len(valid_lanes)  # veh / h / lane
        k = (sum_dt / area) * 5280.0 / len(valid_lanes)  # veh / mi / lane
        v = np.where(sum_dt > 0.05, sum_dx / np.maximum(sum_dt, 1e-6), np.nan)
        v_df = pd.DataFrame(v).ffill().bfill().interpolate(axis=1, limit_direction="both")
        v = np.clip(v_df.values, 0.5, 90.0)

        ep_arr = np.stack([q, k, v], axis=-1).astype(np.float32)  # (T_ep, 80, 3)
        ep_arrays.append(ep_arr)
        total_len += T_ep
        ep_breaks.append(total_len)

    ep_breaks = ep_breaks[:-1]  # internal break points only
    data = np.concatenate(ep_arrays, axis=0)
    edges = np.array([[i, i + 1, dx_cell] for i in range(n_cells - 1)], dtype=np.float32)
    np.savez_compressed(cache_file, data=data, edges=edges, ep_breaks=np.array(ep_breaks, dtype=np.int64))
    print(f"[NGSIM_{highway}] Built Edie 20ft x 5s grid: shape={data.shape}, breaks={ep_breaks}, v_med={np.median(data[...,2]):.1f} ft/s")
    return data, edges, ep_breaks


def load_raw_benchmark(name: str):
    """
    Returns dict with:
      data: (T, N, C) float32 where C=3 [flow, occ/k, speed] or C=1 [speed]
      target_ch: int (0 for flow on PEMS04/08, 0 for speed on METR-LA/PEMS-BAY, 2 for speed on NGSIM)
      speed_ch: int (2 for PEMS04/08/NGSIM, 0 for METR-LA/PEMS-BAY)
      edges: list of (u, v, dist_native)
      meta: dict (unit, dt_native, speed_to_phys, is_micro, split_ratios, L_max, K_max, speed_bounds, c0)
    """
    if name in ("PEMS04", "PEMS08"):
        d = DATA_ROOT / name
        data = np.load(d / f"{name}.npz")["data"].astype(np.float32)  # [q, o, v(mph)]
        df = pd.read_csv(d / f"{name}.csv")
        edges = [(int(r["from"]), int(r["to"]), float(r["cost"]) / 1000.0)  # meters -> km
                 for _, r in df.iterrows() if r["cost"] > 0]
        meta = dict(
            name=name, target_ch=0, speed_ch=2, has_qo=True, is_micro=False,
            speed_to_kmh=1.60934, dt_hr=5.0 / 60.0, steps_per_day=288,
            split=(0.6, 0.2, 0.2), L_max=6.0, K_max=6, stride=1,
            c_pos_bounds=(40.0, 120.0), c_neg_bounds=(8.0, 35.0), c0_pos=80.0, c0_neg=20.0,
        )
        return data, edges, meta

    elif name == "METR-LA":
        df_s = pd.read_hdf(DATA_ROOT / "METR-LA" / "metr-la.h5")
        id2idx = {str(c): i for i, c in enumerate(df_s.columns)}
        data = df_s.values.astype(np.float32)[:, :, None]  # (T, 207, 1) mph
        df_e = pd.read_csv(DATA_ROOT / "METR-LA" / "distances_la_2012.csv")
        edges = [(id2idx[str(int(r["from"]))], id2idx[str(int(r["to"]))], float(r["cost"]) / 1000.0)
                 for _, r in df_e.iterrows()
                 if str(int(r["from"])) in id2idx and str(int(r["to"])) in id2idx
                 and int(r["from"]) != int(r["to"]) and r["cost"] > 0]
        meta = dict(
            name=name, target_ch=0, speed_ch=0, has_qo=False, is_micro=False,
            speed_to_kmh=1.60934, dt_hr=5.0 / 60.0, steps_per_day=288,
            split=(0.7, 0.1, 0.2), L_max=6.0, K_max=6, stride=1,
            c_pos_bounds=(40.0, 120.0), c_neg_bounds=(8.0, 35.0), c0_pos=80.0, c0_neg=20.0,
        )
        return data, edges, meta

    elif name == "PEMS-BAY":
        df_s = pd.read_hdf(DATA_ROOT / "PEMS-BAY" / "pems-bay.h5")
        id2idx = {str(c): i for i, c in enumerate(df_s.columns)}
        data = df_s.values.astype(np.float32)[:, :, None]  # (T, 325, 1) mph
        df_e = pd.read_csv(DATA_ROOT / "PEMS-BAY" / "distances_bay_2017.csv", header=None, names=["from", "to", "cost"])
        edges = [(id2idx[str(int(r["from"]))], id2idx[str(int(r["to"]))], float(r["cost"]) / 1000.0)
                 for _, r in df_e.iterrows()
                 if str(int(r["from"])) in id2idx and str(int(r["to"])) in id2idx
                 and int(r["from"]) != int(r["to"]) and r["cost"] > 0]
        meta = dict(
            name=name, target_ch=0, speed_ch=0, has_qo=False, is_micro=False,
            speed_to_kmh=1.60934, dt_hr=5.0 / 60.0, steps_per_day=288,
            split=(0.7, 0.1, 0.2), L_max=6.0, K_max=6, stride=1,
            c_pos_bounds=(40.0, 120.0), c_neg_bounds=(8.0, 35.0), c0_pos=80.0, c0_neg=20.0,
        )
        return data, edges, meta

    elif name in ("NGSIM_US101", "NGSIM_I80"):
        hw = "US101" if "101" in name else "I80"
        data, edges_arr, ep_breaks = build_edie_ngsim_grid(hw)
        edges = [(int(r[0]), int(r[1]), float(r[2])) for r in edges_arr]  # ft
        meta = dict(
            name=name, target_ch=2, speed_ch=2, has_qo=True, is_micro=True,
            speed_to_kmh=1.0, dt_hr=5.0, steps_per_day=0,  # native ft, ft/s, s
            split=(0.6, 0.2, 0.2), L_max=1000.0, K_max=6, stride=5,
            c_pos_bounds=(30.0, 80.0), c_neg_bounds=(8.0, 30.0), c0_pos=55.0, c0_neg=18.0,
            ep_breaks=ep_breaks,
        )
        return data, edges, meta
    else:
        raise ValueError(f"Unknown benchmark: {name}")


def build_corridor_tensors(N: int, edges, L_max: float = 6.0, K_max: int = 8,
                           one_hop_only: bool = False, is_micro: bool = False, stride: int = 1):
    """
    Build precomputed directed K-hop corridor tensors padded to K_deg = 2 * K_max (or actual max):
      nbr_idx:  (N, K_deg) int64  -- neighbor index j (self-index 0 if padded)
      nbr_dist: (N, K_deg) float32 -- positive path length L_{j->i} (km on macro, ft on NGSIM)
      nbr_sign: (N, K_deg) float32 -- +1 if j upstream of i (j~>i), -1 if j downstream of i (i~>j)
      nbr_mask: (N, K_deg) float32 -- 1.0 if real corridor edge else 0.0
      adj_1hop: (N, N) float32     -- standard 1-hop directed adjacency (row-normalized)
      adj_khop: (N, N) float32     -- K-hop directed adjacency (row-normalized) for topology-parity controls
    """
    cost_map = {}
    for u, v, c in edges:
        if 0 <= u < N and 0 <= v < N and u != v and c > 0:
            if (u, v) not in cost_map or c < cost_map[(u, v)]:
                cost_map[(u, v)] = c

    # Filter non-corridor U-turn shortcuts on dense METR-LA / PEMS-BAY graphs
    fwd_adj = [[] for _ in range(N)]
    bwd_adj = [[] for _ in range(N)]
    adj_1hop = np.zeros((N, N), dtype=np.float32)

    for (u, v), c in cost_map.items():
        if c <= L_max:
            # Keep edge u->v unless (v,u) is strictly much shorter (interchange loop artifact)
            is_valid_dir = ((v, u) not in cost_map) or (c <= 1.25 * cost_map[(v, u)])
            if is_valid_dir:
                fwd_adj[u].append((v, c))
                bwd_adj[v].append((u, c))
                adj_1hop[v, u] = max(adj_1hop[v, u], np.exp(-c / max(L_max * 0.25, 1e-3)))

    def shortest_neighbors(start, adj_list):
        if one_hop_only:
            cands = sorted(adj_list[start], key=lambda x: x[1])[:K_max]
            return cands
        if is_micro and stride > 1:
            # Strided 1D corridor neighbors (every 5 cells = 100 ft up to 800 ft)
            # Also include immediate 1-hop neighbor (20 ft) for sharp local front
            best = {start: 0.0}
            q = deque([(start, 0.0, 0)])
            while q:
                cur, dist, hop = q.popleft()
                if dist >= L_max:
                    continue
                for nxt, w in adj_list[cur]:
                    nd = dist + w
                    if nd <= L_max and (nxt not in best or nd < best[nxt]):
                        best[nxt] = nd
                        q.append((nxt, nd, hop + 1))
            cands = sorted([(n, d) for n, d in best.items() if n != start], key=lambda x: x[1])
            picked = []
            if cands:
                picked.append(cands[0])  # 1-hop (20 ft)
                for n, d in cands[stride - 1::stride]:
                    if n != picked[0][0]:
                        picked.append((n, d))
            return picked[:K_max]

        best = {start: 0.0}
        q = deque([(start, 0.0, 0)])
        while q:
            cur, dist, hop = q.popleft()
            if hop >= K_max:
                continue
            for nxt, w in adj_list[cur]:
                nd = dist + w
                if nd <= L_max and (nxt not in best or nd < best[nxt]):
                    best[nxt] = nd
                    q.append((nxt, nd, hop + 1))
        cands = sorted([(n, d) for n, d in best.items() if n != start], key=lambda x: x[1])
        return cands[:K_max]

    K_deg = 2 * K_max
    nbr_idx = np.zeros((N, K_deg), dtype=np.int64)
    nbr_dist = np.zeros((N, K_deg), dtype=np.float32)
    nbr_sign = np.zeros((N, K_deg), dtype=np.float32)
    nbr_mask = np.zeros((N, K_deg), dtype=np.float32)
    adj_khop = np.zeros((N, N), dtype=np.float32)

    for i in range(N):
        # Upstream u -> i: search backwards from i along bwd_adj!
        up = shortest_neighbors(i, bwd_adj)
        # Downstream d -> i (shockwave): search forwards from i along fwd_adj!
        dn = shortest_neighbors(i, fwd_adj)
        # Exclude duplicates where a node appears in both up & dn on cyclic roads: keep shorter direction
        up_map = dict(up)
        dn_map = dict(dn)
        up_clean = [(u, d) for u, d in up if (u not in dn_map or d <= dn_map[u])]
        dn_clean = [(v, d) for v, d in dn if (v not in up_map or d < up_map[v])]

        slot = 0
        for u, dist in up_clean[:K_max]:
            nbr_idx[i, slot] = u
            nbr_dist[i, slot] = dist
            nbr_sign[i, slot] = +1.0
            nbr_mask[i, slot] = 1.0
            adj_khop[i, u] = max(adj_khop[i, u], np.exp(-dist / max(L_max * 0.35, 1e-3)))
            slot += 1
        for d_node, dist in dn_clean[:K_max]:
            nbr_idx[i, slot] = d_node
            nbr_dist[i, slot] = dist
            nbr_sign[i, slot] = -1.0
            nbr_mask[i, slot] = 1.0
            adj_khop[i, d_node] = max(adj_khop[i, d_node], np.exp(-dist / max(L_max * 0.35, 1e-3)))
            slot += 1

    return dict(
        nbr_idx=nbr_idx, nbr_dist=nbr_dist, nbr_sign=nbr_sign, nbr_mask=nbr_mask,
        adj_1hop=adj_1hop, adj_khop=adj_khop,
        n_edges=int(nbr_mask.sum()), mean_deg=float(nbr_mask.sum() / N),
    )


def prepare_benchmark(name: str, D: int = 12, H: int = 12, one_hop_only: bool = False, L_max_override: float = None):
    """
    Prepares all strictly leak-free tensors, physical kinematics features, health masks,
    corridor graph, and regime evaluation masks for training and testing.
    """
    raw, edges, meta = load_raw_benchmark(name)
    if L_max_override is not None:
        meta = dict(meta)
        meta["L_max"] = float(L_max_override)
    T, N, C = raw.shape
    tr_r, va_r, _ = meta["split"]
    tr_end = int(T * tr_r)
    va_end = int(T * (tr_r + va_r))

    target_ch = meta["target_ch"]
    speed_ch = meta["speed_ch"]

    # Binary detector health mask m^{valid}_{i,t} in {0, 1}:
    # 0 if NaN or speed <= 0.1 for >= 1 step (missing/stuck-zero on METR-LA)
    raw_speed = raw[:, :, speed_ch].astype(np.float32)
    valid_mask = (np.isfinite(raw_speed) & (raw_speed > 0.1)).astype(np.float32)

    # Forward-fill missing readings causally for model input (while health mask explicitly flags 0!)
    clean = raw.copy()
    for ch in range(C):
        arr = clean[:, :, ch]
        if ch == speed_ch:
            arr = np.where(valid_mask > 0.5, arr, np.nan)
        df_c = pd.DataFrame(arr).ffill().bfill().fillna(0.0)
        clean[:, :, ch] = df_c.values.astype(np.float32)

    speed_phys = clean[:, :, speed_ch] * meta["speed_to_kmh"]  # km/h (macro) or ft/s (NGSIM)

    # Training-fold physical constants (ZERO leakage)
    vf_phys = np.zeros(N, dtype=np.float32)
    sev_thresh = np.zeros(N, dtype=np.float32)
    for i in range(N):
        v_tr = speed_phys[:tr_end, i][valid_mask[:tr_end, i] > 0.5]
        vf_phys[i] = np.percentile(v_tr, 95) if len(v_tr) > 10 else 100.0
        sev_thresh[i] = np.percentile(v_tr, 25) if len(v_tr) > 10 else 60.0

    # Critical occupancy o_c and effective length l_eff on (q, o, v) datasets
    if meta["has_qo"]:
        q_tr = clean[:tr_end, :, 0]
        o_tr = clean[:tr_end, :, 1]
        oc = np.zeros(N, dtype=np.float32)
        l_eff = np.ones(N, dtype=np.float32)
        for i in range(N):
            q95 = np.percentile(q_tr[:, i], 95)
            hi = q_tr[:, i] >= q95
            oc[i] = np.median(o_tr[:, i][hi]) if hi.sum() > 0 else np.percentile(o_tr[:, i], 85)
            oc[i] = max(oc[i], 1e-4)
            ff = (speed_phys[:tr_end, i] > 0.85 * vf_phys[i]) & (q_tr[:, i] > 1.0) & (o_tr[:, i] > 1e-4)
            if not meta["is_micro"] and ff.sum() > 10:
                # k = q(veh/h) / v(km/h) = (q_5min * 12) / v_kmh; l_eff = o / k
                k_est = (q_tr[ff, i] * 12.0) / np.maximum(speed_phys[:tr_end, i][ff], 5.0)
                l_eff[i] = float(np.clip(np.median(o_tr[ff, i] / np.maximum(k_est, 1e-3)), 1e-5, 1.0))
            else:
                l_eff[i] = 1.0
        # Density k (veh/km on PeMS; already veh/mi/lane on NGSIM)
        density = clean[:, :, 1] / (l_eff[None, :] + 1e-6)
        flow_hr = clean[:, :, 0] * (12.0 if not meta["is_micro"] else 1.0)
        dq = np.diff(flow_hr, axis=0, prepend=flow_hr[:1])
        dk = np.diff(density, axis=0, prepend=density[:1])
        rh_ratio = np.where(np.abs(dk) > 0.5, dq / np.where(np.abs(dk) > 0.5, dk, 1.0), 0.0)
        rh_max = 120.0 if not meta["is_micro"] else 80.0
        rh_norm = np.clip(rh_ratio, -rh_max, rh_max) / rh_max
        occ_norm = np.clip(clean[:, :, 1] / (oc[None, :] + 1e-4), 0.0, 3.0)
        # Empirical intra-congested RH shockwave target w^{RH} > 0
        rh_target = np.clip(-rh_ratio, meta["c_neg_bounds"][0], meta["c_neg_bounds"][1]).astype(np.float32)
        rh_valid = ((np.abs(dk) > 0.5) & (-rh_ratio > meta["c_neg_bounds"][0] * 0.5) & (-rh_ratio < meta["c_neg_bounds"][1] * 1.5)).astype(np.float32)
    else:
        occ_norm = np.zeros((T, N), dtype=np.float32)
        rh_norm = np.zeros((T, N), dtype=np.float32)
        rh_target = np.zeros((T, N), dtype=np.float32)
        rh_valid = np.zeros((T, N), dtype=np.float32)

    # Speed deficit psi^{def} (health-masked!)
    psi_def = valid_mask * np.clip(1.0 - speed_phys / (vf_phys[None, :] + 1e-6), 0.0, 1.0)
    kin_feat = np.stack([psi_def, occ_norm, rh_norm], axis=-1).astype(np.float32)  # (T, N, 3)

    # Standardize target & channels using training fold ONLY
    y_raw = clean[:, :, target_ch].astype(np.float32)
    y_valid_tr = y_raw[:tr_end][valid_mask[:tr_end] > 0.5]
    y_mean = float(y_valid_tr.mean())
    y_std = float(y_valid_tr.std() + 1e-6)

    x_mean = np.zeros(C, dtype=np.float32)
    x_std = np.ones(C, dtype=np.float32)
    for ch in range(C):
        v_tr = clean[:tr_end, :, ch][valid_mask[:tr_end] > 0.5]
        x_mean[ch] = float(v_tr.mean())
        x_std[ch] = float(v_tr.std() + 1e-6)
    x_norm = ((clean - x_mean[None, None, :]) / x_std[None, None, :]).astype(np.float32)

    # Diurnal-detrended innovation (fitted strictly on training fold!)
    if meta["steps_per_day"] > 0:
        spd = meta["steps_per_day"]
        tod = np.arange(T) % spd
        dow = (np.arange(T) // spd) % 7
        tod_mean = np.zeros((spd, N), dtype=np.float32)
        for td in range(spd):
            m = (tod[:tr_end] == td)
            tod_mean[td] = y_raw[:tr_end][m].mean(axis=0)
        innov = ((y_raw - tod_mean[tod]) / y_std).astype(np.float32)
        # Calendar features: sin(tod), cos(tod), sin(dow), cos(dow) -> 4D
        cal = np.stack([
            np.sin(2 * np.pi * tod / spd),
            np.cos(2 * np.pi * tod / spd),
            np.sin(2 * np.pi * dow / 7.0),
            np.cos(2 * np.pi * dow / 7.0),
        ], axis=-1).astype(np.float32)  # (T, 4)
    else:
        # Single-episode NGSIM: rolling 12-step causal mean removal, zero calendar
        s_df = pd.DataFrame(y_raw)
        roll_m = s_df.rolling(12, min_periods=1).mean().values.astype(np.float32)
        innov = ((y_raw - roll_m) / y_std).astype(np.float32)
        cal = np.zeros((T, 4), dtype=np.float32)

    # Horizon target variance sigma_h^2 on training fold (standardized target space)
    sigma_h2 = np.ones(H, dtype=np.float32)
    for h in range(1, H + 1):
        diff_h = (y_raw[h:tr_end] - y_raw[:tr_end - h]) / y_std
        sigma_h2[h - 1] = float(np.var(diff_h) + 1e-4)

    # Regime slice masks per timestamp (T, N) computed strictly from speed_phys & training vf_phys / sev_thresh
    v_ratio = speed_phys / (vf_phys[None, :] + 1e-6)
    win = 6  # +/- 30 min (6 steps) around transition event
    # Breakdown event: was >0.85 within past 6 steps and drops <0.70 now
    # Recovery event: was <0.65 within past 6 steps and rises >0.80 now
    bk_evt = np.zeros((T, N), dtype=bool)
    rc_evt = np.zeros((T, N), dtype=bool)
    for lag in range(1, win + 1):
        bk_evt[lag:] |= (v_ratio[:-lag] > 0.85) & (v_ratio[lag:] < 0.70)
        rc_evt[lag:] |= (v_ratio[:-lag] < 0.65) & (v_ratio[lag:] > 0.80)
    # Dilate +/- 6 steps around event
    bk_mask = np.zeros((T, N), dtype=bool)
    rc_mask = np.zeros((T, N), dtype=bool)
    for off in range(-win, win + 1):
        if off == 0:
            bk_mask |= bk_evt; rc_mask |= rc_evt
        elif off > 0:
            bk_mask[off:] |= bk_evt[:-off]; rc_mask[off:] |= rc_evt[:-off]
        else:
            bk_mask[:off] |= bk_evt[-off:]; rc_mask[:off] |= rc_evt[-off:]
    sev_mask = speed_phys <= sev_thresh[None, :]

    # Strict non-overlapping split origin indices t (window X[t-D+1..t], Y[t+1..t+H])
    # Train: t in [D-1, tr_end - H - 1]
    # Val  : t in [tr_end + D - 1, va_end - H - 1]   (zero overlap with Train!)
    # Test : t in [va_end + D - 1, T - H - 1]        (zero overlap with Val!)
    # Also exclude any window straddling an episode break (e.g., I-80 04:15-05:00 gap).
    ep_breaks = meta.get("ep_breaks", [])
    def _filter_breaks(arr):
        if not ep_breaks:
            return arr
        keep = np.ones(len(arr), dtype=bool)
        for brk in ep_breaks:
            # Window spans [t - D + 1, t + H]; must lie strictly < brk or >= brk
            keep &= ((arr + H < brk) | (arr - D + 1 >= brk))
        return arr[keep]

    idx_train = _filter_breaks(np.arange(D - 1, tr_end - H, dtype=np.int64))
    idx_val = _filter_breaks(np.arange(tr_end + D - 1, va_end - H, dtype=np.int64))
    idx_test = _filter_breaks(np.arange(va_end + D - 1, T - H, dtype=np.int64))

    graph = build_corridor_tensors(
        N, edges, L_max=meta["L_max"], K_max=meta["K_max"],
        one_hop_only=one_hop_only, is_micro=meta["is_micro"], stride=meta["stride"],
    )

    return dict(
        meta=meta, T=T, N=N, C=C, D=D, H=H,
        x_norm=x_norm, innov=innov, cal=cal, kin_feat=kin_feat,
        speed_phys=speed_phys.astype(np.float32), vf_phys=vf_phys,
        valid_mask=valid_mask, y_raw=y_raw, y_mean=y_mean, y_std=y_std,
        rh_target=rh_target, rh_valid=rh_valid, sigma_h2=sigma_h2,
        bk_mask=bk_mask, rc_mask=rc_mask, sev_mask=sev_mask,
        idx_train=idx_train, idx_val=idx_val, idx_test=idx_test,
        graph=graph,
    )


class TrafficWindowDataset(Dataset):
    def __init__(self, bundle: dict, indices: np.ndarray):
        self.b = bundle
        self.indices = indices
        self.D = bundle["D"]
        self.H = bundle["H"]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        t = int(self.indices[k])
        s0 = t - self.D + 1
        s1 = t + 1
        y1 = t + self.H + 1
        return (
            torch.from_numpy(self.b["x_norm"][s0:s1]),        # (D, N, C)
            torch.from_numpy(self.b["innov"][s0:s1]),         # (D, N)
            torch.from_numpy(self.b["cal"][s0:s1]),           # (D, 4)
            torch.from_numpy(self.b["kin_feat"][s0:s1]),      # (D, N, 3)
            torch.from_numpy(self.b["speed_phys"][s0:s1]),    # (D, N)
            torch.from_numpy(self.b["valid_mask"][s0:s1]),    # (D, N)
            torch.from_numpy(self.b["y_raw"][s1:y1]),         # (H, N)
            torch.from_numpy(self.b["valid_mask"][s1:y1]),    # (H, N)
            torch.from_numpy(self.b["rh_target"][t]),         # (N,)
            torch.from_numpy(self.b["rh_valid"][t]),          # (N,)
            t,
        )


def newey_west_dm_test(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = None):
    """
    Two-sided Diebold-Mariano test on time series of cross-sectionally averaged loss differentials
    d_t = loss_a[t] - loss_b[t] (negative means model A is better than B), using Bartlett-kernel
    Newey-West HAC long-run variance estimator.
    """
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 30:
        return {"dm_stat": 0.0, "p_val": 1.0}
    if lag is None:
        lag = max(11, int(np.floor(T ** (1.0 / 3.0))))
    d_mean = d.mean()
    dc = d - d_mean
    gamma0 = np.dot(dc, dc) / T
    lrv = gamma0
    for l in range(1, min(lag, T - 1) + 1):
        w = 1.0 - l / (lag + 1.0)
        gl = np.dot(dc[l:], dc[:-l]) / T
        lrv += 2.0 * w * gl
    lrv = max(lrv, 1e-12)
    dm_stat = float(d_mean / np.sqrt(lrv / T))
    # Normal two-sided p-value (erf)
    from math import erfc, sqrt
    p_val = float(erfc(abs(dm_stat) / sqrt(2.0)))
    return {"dm_stat": dm_stat, "p_val": p_val}


def compute_slice_metrics(y_pred: np.ndarray, y_true: np.ndarray, y_mask: np.ndarray,
                          test_origins: np.ndarray, bundle: dict):
    """
    y_pred, y_true, y_mask: (M, H, N) in original target units.
    Returns FULL, BREAKDOWN, RECOVERY, TRANS, SEV MAE/RMSE + horizon 15/30/60m + per-step loss_t for DM test
    + Breakdown Onset Phase Lag & Early-Warning F1 (on speed datasets, or proxy on flow).
    """
    M, H, N = y_pred.shape
    abs_err = np.abs(y_pred - y_true)
    sq_err = (y_pred - y_true) ** 2

    # Build (M, H, N) slice masks from target timestamps t + h
    bk = np.zeros((M, H, N), dtype=bool)
    rc = np.zeros((M, H, N), dtype=bool)
    sv = np.zeros((M, H, N), dtype=bool)
    for h in range(H):
        ts = test_origins + (h + 1)
        bk[:, h, :] = bundle["bk_mask"][ts]
        rc[:, h, :] = bundle["rc_mask"][ts]
        sv[:, h, :] = bundle["sev_mask"][ts]
    tr = bk | rc

    def agg(mask_bool):
        m = mask_bool & (y_mask > 0.5)
        cnt = m.sum()
        if cnt == 0:
            return {"mae": float("nan"), "rmse": float("nan"), "n": 0}
        return {
            "mae": float(abs_err[m].mean()),
            "rmse": float(np.sqrt(sq_err[m].mean())),
            "n": int(cnt),
        }

    out = {
        "FULL": agg(np.ones((M, H, N), dtype=bool)),
        "BREAKDOWN": agg(bk),
        "RECOVERY": agg(rc),
        "TRANS": agg(tr),
        "SEV": agg(sv),
    }

    # Horizon-specific FULL and TRANS (h=3 [15m/15s], h=6 [30m/30s], h=12 [60m/60s])
    for h_step in [3, 6, 12]:
        if h_step <= H:
            hi = h_step - 1
            m_f = y_mask[:, hi, :] > 0.5
            m_t = tr[:, hi, :] & m_f
            out[f"H{h_step}_FULL"] = {
                "mae": float(abs_err[:, hi, :][m_f].mean()),
                "rmse": float(np.sqrt(sq_err[:, hi, :][m_f].mean())),
            }
            out[f"H{h_step}_TRANS"] = {
                "mae": float(abs_err[:, hi, :][m_t].mean()) if m_t.sum() > 0 else float("nan"),
                "rmse": float(np.sqrt(sq_err[:, hi, :][m_t].mean())) if m_t.sum() > 0 else float("nan"),
            }

    # Cross-sectional per-origin time series of MAE for exact Newey-West HAC DM test
    m_all = y_mask > 0.5
    loss_full_t = np.array([abs_err[m][m_all[m]].mean() if m_all[m].any() else np.nan for m in range(M)])
    m_tr_all = tr & m_all
    loss_trans_t = np.array([abs_err[m][m_tr_all[m]].mean() if m_tr_all[m].any() else np.nan for m in range(M)])
    out["loss_full_t"] = loss_full_t
    out["loss_trans_t"] = loss_trans_t

    # Breakdown Onset Phase Lag (at h=6 -> 30 min / 30 s) via cross-correlation of predicted vs true series during breakdown
    hi = min(5, H - 1)
    dt_unit = 5.0  # 5 min on macro, 5 s on NGSIM
    lags = np.arange(-4, 9)  # covers -20 min to +40 min so lag is never ceiling-clipped!
    node_lags = []
    # Also compute Operational Breakdown Early-Warning F1 on speed datasets (target == speed)
    tp = fp = fn = 0
    is_speed_target = (bundle["meta"]["target_ch"] == bundle["meta"]["speed_ch"])
    thresh_native = 0.70 * bundle["vf_phys"] / bundle["meta"]["speed_to_kmh"]

    for i in range(N):
        b_i = bk[:, hi, i] & (y_mask[:, hi, i] > 0.5)
        if b_i.sum() >= 30:
            yt = y_true[:, hi, i]
            yp = y_pred[:, hi, i]
            # Correlate yp[t + l] with yt[t] (positive l means prediction LAGS truth by l steps!)
            corrs = []
            for l in lags:
                if l >= 0:
                    a, b = yt[:M - l][b_i[:M - l]], yp[l:][b_i[:M - l]]
                else:
                    a, b = yt[-l:][b_i[-l:]], yp[:M + l][b_i[-l:]]
                if len(a) >= 20 and a.std() > 1e-5 and b.std() > 1e-5:
                    corrs.append(float(np.corrcoef(a, b)[0, 1]))
                else:
                    corrs.append(-1.0)
            corrs = np.array(corrs)
            idx = int(np.argmax(corrs))
            if corrs[idx] > 0.2:
                lag_est = float(lags[idx])
                if 0 < idx < len(lags) - 1:
                    yl, yc, yr = corrs[idx - 1], corrs[idx], corrs[idx + 1]
                    den = yl - 2 * yc + yr
                    if den < -1e-9:
                        lag_est += float(np.clip(0.5 * (yl - yr) / den, -0.5, 0.5))
                node_lags.append(max(0.0, lag_est) * dt_unit)

        if is_speed_target:
            vm = y_mask[:, hi, i] > 0.5
            true_alert = (y_true[:, hi, i] < thresh_native[i]) & vm
            pred_alert = (y_pred[:, hi, i] < thresh_native[i]) & vm
            tp += int((true_alert & pred_alert).sum())
            fp += int((~true_alert & pred_alert).sum())
            fn += int((true_alert & ~pred_alert).sum())

    out["onset_phase_lag"] = float(np.median(node_lags)) if node_lags else float("nan")
    if is_speed_target and (2 * tp + fp + fn) > 0:
        out["early_warning_f1"] = float(2.0 * tp / (2.0 * tp + fp + fn))
    else:
        out["early_warning_f1"] = float("nan")
    return out
