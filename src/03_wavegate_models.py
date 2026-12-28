# -*- coding: utf-8 -*-
"""
03_wavegate_models.py
Vectorized PyTorch implementations accompanying:
  WaveGate: Wave-Directed Message Passing with Echo Abstention for Traffic Forecasting
  (Elsevier Engineering Applications of Artificial Intelligence)

Includes:
  1. Frozen WaveGate architecture (Section 5, Eqs. 12-24, Propositions 3(iv) & 4)
     with all 5 controlled ablation modes (full, no_wave, no_echo_gate, sync_t, inverted_sign).
  2. Seven macroscopic baselines: DCRNN, DPSTGC, D2STGNN, Graph WaveNet, PDFormer,
     STAEformer, and TEg-STGNN (plus additional reference STGNN blocks).
  3. Five microscopic baselines: EKF_Fused, PINNs, PIDL_FDL, Graph WaveNet, and TEg-STGNN.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalConv1dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 2, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        # x: (BN, C, D)
        h = F.pad(x, (self.pad, 0))
        h = self.conv(h)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(h))
        return h + self.res(x)



class WaveGate(nn.Module):
    """
    Frozen WaveGate architecture (Elsevier EAAI, Section 5, Eqs. 12-24):
      1. Spatio-temporal base encoder: dual-pathway fast/slow causal TCN (d_h=80)
         with node & spatio-temporal embeddings and health-masked residual dynamic attention.
      2. Dual-phase wave kinematics: bounded free-flow (+c^+) and shockwave (-c^-) speeds,
         strictly monotone discrete characteristic clocks (Proposition 4), and physics-bounded
         coherent corridor alignment posterior.
      3. Characteristic-cone alignment: 4-point piecewise-linear gather (start + k={2,4,8})
         advecting latent plus explicit target & innovation channels, pre-normalized before gating.
      4. Soft-threshold echo abstention gate (Proposition 3(iv)) with exact zero-preserving pooling.
      5. Horizon-aware readout: health-gated persistence anchor + base head + horizon-gated wave head.

    Supported `ablation_mode` values:
      - "full"          : Full WaveGate model
      - "no_wave"       : Base encoder only (w/o Wave Layer)
      - "no_echo_gate"  : Ungated corridor pooling (w/o Echo Gate)
      - "sync_t"        : Synchronous physical-time pooling at t (w/o Char. Align)
      - "inverted_sign" : Flipped corridor signs (-iota_{j->i}, Inverted Direction)
    """

    def __init__(
        self,
        num_nodes: int,
        in_channels: int,
        D: int,
        H: int,
        graph: dict,
        meta: dict,
        d_h: int = 80,
        d_node: int = 24,
        d_st: int = 16,
        d_w: int = 24,
        ablation_mode: str = "full",
    ):
        super().__init__()
        self.N, self.C, self.D, self.H, self.d_h = num_nodes, in_channels, D, H, d_h
        self.d_w = d_w
        self.ablation_mode = ablation_mode
        self.target_ch = int(meta.get("target_ch", 0))
        self.dt_hr = float(meta["dt_hr"])
        self.L_max = float(meta["L_max"])
        self.c_pos_min, self.c_pos_max = map(float, meta["c_pos_bounds"])
        self.c_neg_min, self.c_neg_max = map(float, meta["c_neg_bounds"])
        self.c0_pos = float(meta["c0_pos"])
        self.c0_neg = float(meta["c0_neg"])

        nbr_idx = torch.as_tensor(graph["nbr_idx"], dtype=torch.long)
        nbr_dist = torch.as_tensor(graph["nbr_dist"], dtype=torch.float32)
        nbr_sign = torch.as_tensor(graph["nbr_sign"], dtype=torch.float32)
        nbr_mask = torch.as_tensor(graph["nbr_mask"], dtype=torch.float32)
        if ablation_mode == "inverted_sign":
            nbr_sign = -nbr_sign
        self.register_buffer("nbr_idx", nbr_idx)
        self.register_buffer("nbr_dist", nbr_dist)
        self.register_buffer("nbr_sign", nbr_sign)
        self.register_buffer("nbr_mask", nbr_mask)
        self.K_deg = int(nbr_idx.shape[1])

        c0_edge = torch.where(nbr_sign > 0, self.c0_pos, self.c0_neg)
        self.register_buffer("delta_tau", nbr_dist / (c0_edge * self.dt_hr + 1e-8))

        alpha_ema = 0.4
        ema_mat = torch.zeros(D, D, dtype=torch.float32)
        for l_i in range(D):
            for m_j in range(l_i + 1):
                ema_mat[l_i, m_j] = ((1.0 - alpha_ema) ** l_i) if m_j == 0 else (alpha_ema * ((1.0 - alpha_ema) ** (l_i - m_j)))
        self.register_buffer("ema_mat", ema_mat)

        self.node_emb = nn.Parameter(torch.randn(num_nodes, d_node) * 0.04)
        self.st_emb = nn.Parameter(torch.randn(1, D, num_nodes, d_st) * 0.02)
        in_d = in_channels + 1 + 4 + 1 + d_node + d_st

        self.fast_enc = nn.Sequential(
            CausalConv1dBlock(in_d, d_h, 2, 1, 0.1),
            CausalConv1dBlock(d_h, d_h, 2, 1, 0.1),
            CausalConv1dBlock(d_h, d_h, 2, 2, 0.1),
        )
        self.slow_enc = nn.Sequential(
            CausalConv1dBlock(in_d, d_h, 2, 1, 0.1),
            CausalConv1dBlock(d_h, d_h, 2, 2, 0.1),
            CausalConv1dBlock(d_h, d_h, 2, 4, 0.1),
        )
        self.temp_fuse = nn.Sequential(nn.Linear(2 * d_h, d_h), nn.Sigmoid())

        self.dyn_q = nn.Linear(d_h, 32)
        self.dyn_k = nn.Linear(d_h, 32)
        self.dyn_v = nn.Linear(d_h, d_h)
        self.dyn_out = nn.Sequential(nn.Linear(2 * d_h, d_h), nn.GELU(), nn.LayerNorm(d_h))
        self.dyn_scale = nn.Parameter(torch.tensor(0.25))

        self.z_proj = nn.Linear(d_h, d_w)
        z_tot = d_w + 2
        kin_in = d_w + 3
        self.g_reg = nn.Sequential(nn.Linear(kin_in, 32), nn.GELU(), nn.Linear(32, 1))
        self.g_pos = nn.Sequential(nn.Linear(kin_in, 32), nn.GELU(), nn.Linear(32, 1))
        self.g_neg = nn.Sequential(nn.Linear(kin_in, 32), nn.GELU(), nn.Linear(32, 1))
        self.g_cor = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 1))
        for g_head in (self.g_reg, self.g_pos, self.g_neg, self.g_cor):
            nn.init.zeros_(g_head[-1].weight)
            nn.init.zeros_(g_head[-1].bias)
        self.beta_fd = 4.0
        self.psi_c = 0.25

        self.wave_msg = nn.Sequential(
            nn.Linear(4 * z_tot + 3, d_h),
            nn.GELU(),
            nn.LayerNorm(d_h),
            nn.Linear(d_h, d_h),
            nn.GELU(),
            nn.LayerNorm(d_h),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(2 * z_tot + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.raw_lam_abst = nn.Parameter(torch.tensor(-2.2))

        self.base_head = nn.Sequential(
            nn.Linear(d_h + d_node, d_h),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_h, H),
        )
        self.wave_head = nn.Sequential(
            nn.Linear(2 * d_h + d_node, d_h),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_h, H),
        )
        self.wave_hor_gate = nn.Parameter(torch.full((1, 1, H), 0.5))
        self.skip_logits = nn.Parameter(torch.linspace(1.0, -1.5, H).view(1, 1, H))

    def _pl_gather(self, z_nbr, tau_nbr, tau_q):
        B, N, K, D, d_z = z_nbr.shape
        Q = tau_q.shape[-1]
        tn = tau_nbr.float().contiguous()
        tq = tau_q.float().contiguous()
        idx_hi = torch.searchsorted(tn, tq, right=False)
        idx_lo = (idx_hi - 1).clamp(0, D - 2)
        idx_hi = idx_lo + 1
        t_lo = torch.gather(tn, dim=-1, index=idx_lo)
        t_hi = torch.gather(tn, dim=-1, index=idx_hi)
        om = ((tq - t_lo) / (t_hi - t_lo + 1e-6)).clamp(0.0, 1.0).to(z_nbr.dtype).unsqueeze(-1)
        z_lo = torch.gather(z_nbr, dim=3, index=idx_lo.unsqueeze(-1).expand(B, N, K, Q, d_z))
        z_hi = torch.gather(z_nbr, dim=3, index=idx_hi.unsqueeze(-1).expand(B, N, K, Q, d_z))
        return (1.0 - om) * z_lo + om * z_hi

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, return_audit=False, **kwargs):
        B, D, N, _ = x_norm.shape
        K = self.K_deg

        seq = torch.cat([
            x_norm,
            innov.unsqueeze(-1),
            cal.unsqueeze(2).expand(B, D, N, 4),
            valid_mask.unsqueeze(-1),
            self.node_emb.view(1, 1, N, -1).expand(B, D, N, -1),
            self.st_emb.expand(B, -1, -1, -1),
        ], dim=-1).permute(0, 2, 3, 1).reshape(B * N, -1, D)

        hf_seq = self.fast_enc(seq).reshape(B, N, self.d_h, D)
        hs_seq = self.slow_enc(seq).reshape(B, N, self.d_h, D)
        hf, hs = hf_seq[:, :, :, -1], hs_seq[:, :, :, -1]
        alpha_t = self.temp_fuse(torch.cat([hf, hs], dim=-1))
        h_loc = alpha_t * hf + (1.0 - alpha_t) * hs

        q_d, k_d = self.dyn_q(h_loc), self.dyn_k(h_loc)
        scores = torch.einsum("bnc,bmc->bnm", q_d, k_d) / (32.0 ** 0.5)
        vm_last = valid_mask[:, -1, :]
        key_valid = vm_last.unsqueeze(1).expand(B, N, N)
        eye = torch.eye(N, device=x_norm.device, dtype=torch.bool).unsqueeze(0)
        scores = scores.masked_fill((key_valid < 0.5) & (~eye), -1e4)
        A_dyn = F.softmax(scores, dim=-1)
        h_dyn = torch.einsum("bnm,bmc->bnc", A_dyn, self.dyn_v(h_loc))
        h_base = h_loc + self.dyn_scale * self.dyn_out(torch.cat([h_loc, h_dyn], dim=-1))

        ne = self.node_emb.unsqueeze(0).expand(B, -1, -1)
        y_last = x_norm[:, -1, :, self.target_ch].unsqueeze(-1)
        skip_w = torch.sigmoid(self.skip_logits) * vm_last.unsqueeze(-1)
        y_base = self.base_head(torch.cat([h_base, ne], dim=-1))

        if self.ablation_mode == "no_wave":
            y_hat = (skip_w * y_last + y_base).transpose(1, 2)
            zero = y_hat.new_tensor(0.0)
            out = dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)
            if return_audit:
                out["abst_rate"] = 1.0
            return out

        z_lat = self.z_proj(hf_seq.permute(0, 1, 3, 2))
        y_sc = x_norm[..., self.target_ch].permute(0, 2, 1).unsqueeze(-1)
        inn_sc = innov.permute(0, 2, 1).unsqueeze(-1)
        z_cache = torch.cat([z_lat, y_sc, inn_sc], dim=-1)

        kf_nd = kin_feat.permute(0, 2, 1, 3)
        kf_ema = torch.einsum("lm,bnmc->bnlc", self.ema_mat.to(kf_nd.dtype), kf_nd)
        psi_ema = kf_ema[..., 0]

        kin_in_t = torch.cat([kf_ema, z_lat.detach()], dim=-1)
        p_cong = torch.sigmoid(self.g_reg(kin_in_t).squeeze(-1) + self.beta_fd * (psi_ema - self.psi_c))

        sp_nd = speed_phys.permute(0, 2, 1)
        v_tilde = ((sp_nd - self.c_pos_min) / (self.c_pos_max - self.c_pos_min + 1e-6)).clamp(0.05, 0.95)
        logit_v = torch.log(v_tilde / (1.0 - v_tilde))
        c_pos = self.c_pos_min + (self.c_pos_max - self.c_pos_min) * torch.sigmoid(self.g_pos(kin_in_t).squeeze(-1) + logit_v)
        c_neg = self.c_neg_min + (self.c_neg_max - self.c_neg_min) * torch.sigmoid(self.g_neg(kin_in_t).squeeze(-1))

        gamma_pos = c_pos / self.c0_pos
        gamma_neg = c_neg / self.c0_neg
        tau_pos = torch.cat([torch.zeros(B, N, 1, device=x_norm.device, dtype=gamma_pos.dtype), torch.cumsum(gamma_pos[:, :, 1:], dim=-1)], dim=-1)
        tau_neg = torch.cat([torch.zeros(B, N, 1, device=x_norm.device, dtype=gamma_neg.dtype), torch.cumsum(gamma_neg[:, :, 1:], dim=-1)], dim=-1)

        flat_idx = self.nbr_idx.reshape(-1)
        z_nbr = z_cache[:, flat_idx, :, :].reshape(B, N, K, D, self.d_w + 2)
        tau_pos_nbr = tau_pos[:, flat_idx, :].reshape(B, N, K, D)
        tau_neg_nbr = tau_neg[:, flat_idx, :].reshape(B, N, K, D)

        sign_e = self.nbr_sign.unsqueeze(0).expand(B, N, K)
        dist_norm = (self.nbr_dist / (self.L_max + 1e-6)).unsqueeze(0).expand(B, N, K)
        is_fwd = sign_e > 0

        p_cong_i = p_cong[:, :, -1].unsqueeze(-1).expand(B, N, K)
        p_cong_j = p_cong[:, flat_idx, -1].reshape(B, N, K)
        kf_i = kf_ema[:, :, -1, :].unsqueeze(2).expand(B, N, K, 3)
        kf_j = kf_ema[:, flat_idx, -1, :].reshape(B, N, K, 3)
        v_mask_j = vm_last[:, flat_idx].reshape(B, N, K)

        p_cong_dn = torch.where(is_fwd, p_cong_i, p_cong_j).clamp(1e-4, 1.0 - 1e-4)
        kf_up = torch.where(is_fwd.unsqueeze(-1), kf_j, kf_i)
        kf_dn = torch.where(is_fwd.unsqueeze(-1), kf_i, kf_j)
        cor_delta = 0.75 * torch.tanh(self.g_cor(torch.cat([kf_up, kf_dn, dist_norm.unsqueeze(-1)], dim=-1)).squeeze(-1))
        p_back = torch.sigmoid(torch.log(p_cong_dn / (1.0 - p_cong_dn)) + cor_delta)
        p_align = torch.where(is_fwd, 1.0 - p_back, p_back)

        if self.ablation_mode == "sync_t":
            z_start = z_nbr[:, :, :, -1, :]
            dz_1 = z_nbr[:, :, :, -1, :] - z_nbr[:, :, :, -2, :]
            dz_three = torch.cat([dz_1, dz_1, dz_1], dim=-1)
        else:
            tau_nbr = torch.where(is_fwd.unsqueeze(-1), tau_pos_nbr, tau_neg_nbr)
            tau_end_max = tau_nbr[:, :, :, -1]
            tau_start = torch.maximum(tau_nbr[:, :, :, 0], tau_end_max - self.delta_tau.unsqueeze(0))
            gamma_i = torch.where(is_fwd, gamma_pos[:, :, -1].unsqueeze(-1), gamma_neg[:, :, -1].unsqueeze(-1))
            t_q1 = torch.minimum(tau_end_max, tau_start + 2.0 * gamma_i)
            t_q2 = torch.minimum(tau_end_max, tau_start + 4.0 * gamma_i)
            t_q3 = torch.minimum(tau_end_max, tau_start + 8.0 * gamma_i)
            tau_q = torch.stack([tau_start, t_q1, t_q2, t_q3], dim=-1)
            zi = self._pl_gather(z_nbr, tau_nbr, tau_q)
            z_start = zi[:, :, :, 0, :]
            dz_three = (zi[:, :, :, 1:, :] - z_start.unsqueeze(3)).reshape(B, N, K, 3 * (self.d_w + 2))

        c_i_e = torch.where(is_fwd, c_pos[:, :, -1].unsqueeze(-1), c_neg[:, :, -1].unsqueeze(-1))
        c_j_e = torch.where(is_fwd, c_pos[:, flat_idx, -1].reshape(B, N, K), c_neg[:, flat_idx, -1].reshape(B, N, K))
        delta_norm = (self.nbr_dist.unsqueeze(0) / (0.5 * (c_i_e + c_j_e) * self.dt_hr + 1e-6)).clamp(0.0, float(D)) / float(D)

        msg_in = torch.cat([z_start, dz_three, dist_norm.unsqueeze(-1), delta_norm.unsqueeze(-1), (kf_j[..., 0] - kf_i[..., 0]).unsqueeze(-1)], dim=-1)
        msg = self.wave_msg(msg_in)

        edge_mask = self.nbr_mask.view(1, N, K) * v_mask_j
        if self.ablation_mode == "no_echo_gate":
            w_gate = edge_mask
        else:
            z_i_last = z_cache[:, :, -1, :].unsqueeze(2).expand(B, N, K, self.d_w + 2)
            gate_in = torch.cat([z_start, z_i_last, dist_norm.unsqueeze(-1), delta_norm.unsqueeze(-1)], dim=-1)
            raw_score = torch.sigmoid(self.gate_net(gate_in).squeeze(-1))
            lam = F.softplus(self.raw_lam_abst)
            w_gate = edge_mask * F.relu(p_align * raw_score - lam) / (p_align * raw_score + 0.25)

        denom = w_gate.sum(dim=-1, keepdim=True) + 1.0
        c_wave = (w_gate.unsqueeze(-1) * msg).sum(dim=2) / denom

        y_wave = self.wave_head(torch.cat([h_base, c_wave, ne], dim=-1))
        y_hat = (skip_w * y_last + y_base + self.wave_hor_gate * y_wave).transpose(1, 2)

        zero = y_hat.new_tensor(0.0)
        out = dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)
        if return_audit:
            m_real = self.nbr_mask.view(1, N, K).expand_as(w_gate) > 0.5
            out["abst_rate"] = float((w_gate[m_real] <= 1e-6).float().mean().item())
        return out


# =============================================================================
# 3. Clean, Strong Real SOTA Baselines (Matched Splits & Inputs)
# =============================================================================

def _norm_adj(adj_np):
    A = torch.as_tensor(adj_np, dtype=torch.float32)
    A = A + torch.eye(A.shape[0])
    deg = A.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return A / deg


def _cat_in(x_norm, innov, cal):
    B, D, N, _ = x_norm.shape
    return torch.cat([x_norm, innov.unsqueeze(-1), cal.unsqueeze(2).expand(B, D, N, 4)], dim=-1)


class GraphWaveNetBaseline(nn.Module):
    """Faithful Graph WaveNet (Wu et al. IJCAI 2019): dilated gated TCN + bidirectional & adaptive diffusion."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=48, d_adp=16, use_wavegate_plugin=False,
                 graph=None, meta=None, sigma_h2=None):
        super().__init__()
        self.N, self.D, self.H = num_nodes, D, H
        self.register_buffer("A_fwd", _norm_adj(adj_np))
        self.register_buffer("A_bwd", _norm_adj(adj_np.T))
        self.E1 = nn.Parameter(torch.randn(num_nodes, d_adp) * 0.1)
        self.E2 = nn.Parameter(torch.randn(d_adp, num_nodes) * 0.1)

        self.start_conv = nn.Conv2d(in_channels + 5, d_h, kernel_size=(1, 1))
        self.blocks = nn.ModuleList()
        dilations = [1, 2, 1, 2]
        for dil in dilations:
            self.blocks.append(nn.ModuleDict({
                "filter": nn.Conv2d(d_h, d_h, kernel_size=(1, 2), dilation=(1, dil)),
                "gate": nn.Conv2d(d_h, d_h, kernel_size=(1, 2), dilation=(1, dil)),
                "gcn": nn.Conv2d(d_h * 4, d_h, kernel_size=(1, 1)),
                "norm": nn.BatchNorm2d(d_h),
                "dil": nn.Identity(),
            }))
        self.dils = dilations
        self.end_conv = nn.Sequential(nn.ReLU(), nn.Conv2d(d_h, d_h, (1, 1)), nn.ReLU(), nn.Conv2d(d_h, H, (1, 1)))
        self.plugin = WaveGate(num_nodes, in_channels, D, H, graph, meta, d_h=48, ablation_mode="full") if use_wavegate_plugin else None

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, y_norm=None, rh_target=None, rh_valid=None, **kwargs):
        B, D, N, C = x_norm.shape
        x = _cat_in(x_norm, innov, cal).permute(0, 3, 2, 1)  # (B, C+5, N, D)
        h = self.start_conv(x)
        A_adp = F.softmax(F.relu(self.E1 @ self.E2), dim=-1)
        skip = 0.0
        for blk, dil in zip(self.blocks, self.dils):
            hp = F.pad(h, (dil, 0, 0, 0))
            z = torch.tanh(blk["filter"](hp)) * torch.sigmoid(blk["gate"](hp))
            skip = skip + z[:, :, :, -1:]
            g0 = z
            g1 = torch.einsum("bcnt,nm->bcmt", z, self.A_fwd)
            g2 = torch.einsum("bcnt,nm->bcmt", z, self.A_bwd)
            g3 = torch.einsum("bcnt,nm->bcmt", z, A_adp)
            h = blk["norm"](h + F.dropout(blk["gcn"](torch.cat([g0, g1, g2, g3], dim=1)), 0.1, self.training))
        y_base = self.end_conv(skip).squeeze(-1)  # (B, H, N)
        zero = y_base.new_tensor(0.0)
        if self.plugin is not None:
            # Plug-in M2+M4 residual correction on top of Graph WaveNet!
            wg_out = self.plugin(x_norm, innov, cal, kin_feat, speed_phys, valid_mask, y_norm, rh_target, rh_valid)
            y_hat = y_base + (wg_out["y_hat"] - wg_out["y0"])
            wg_out["y_hat"] = y_hat
            wg_out["y0"] = y_base
            return wg_out
        return dict(y_hat=y_base, y0=y_base, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class DCRNNBaseline(nn.Module):
    """Bidirectional diffusion convolutional GRU (Li et al. ICLR 2018)."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=48, use_wavegate_plugin=False,
                 graph=None, meta=None, sigma_h2=None):
        super().__init__()
        self.N, self.D, self.H, self.d_h = num_nodes, D, H, d_h
        self.register_buffer("A_fwd", _norm_adj(adj_np))
        self.register_buffer("A_bwd", _norm_adj(adj_np.T))
        in_d = in_channels + 5
        self.w_ru = nn.Linear(3 * (in_d + d_h), 2 * d_h)
        self.w_c = nn.Linear(3 * (in_d + d_h), d_h)
        self.head = nn.Sequential(nn.Linear(d_h, d_h), nn.GELU(), nn.Linear(d_h, H))
        self.plugin = WaveGate(num_nodes, in_channels, D, H, graph, meta, d_h=48, ablation_mode="full") if use_wavegate_plugin else None

    def _dconv(self, x):
        return torch.cat([x, torch.einsum("nm,bmc->bnc", self.A_fwd, x), torch.einsum("nm,bmc->bnc", self.A_bwd, x)], dim=-1)

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, y_norm=None, rh_target=None, rh_valid=None, **kwargs):
        B, D, N, C = x_norm.shape
        x = _cat_in(x_norm, innov, cal)  # (B, D, N, C+5)
        h = x.new_zeros(B, N, self.d_h)
        for t in range(D):
            xh = torch.cat([x[:, t], h], dim=-1)
            ru = torch.sigmoid(self.w_ru(self._dconv(xh)))
            r, u = ru.chunk(2, dim=-1)
            c = torch.tanh(self.w_c(self._dconv(torch.cat([x[:, t], r * h], dim=-1))))
            h = u * h + (1.0 - u) * c
        y_base = self.head(h).transpose(1, 2)  # (B, H, N)
        zero = y_base.new_tensor(0.0)
        if self.plugin is not None:
            wg_out = self.plugin(x_norm, innov, cal, kin_feat, speed_phys, valid_mask, y_norm, rh_target, rh_valid)
            wg_out["y_hat"] = y_base + (wg_out["y_hat"] - wg_out["y0"])
            wg_out["y0"] = y_base
            return wg_out
        return dict(y_hat=y_base, y0=y_base, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class STAEformerBaseline(nn.Module):
    """STAEformer (Liu et al. CIKM 2023): Spatio-Temporal Adaptive Embedding + Temporal & Spatial Transformers."""

    def __init__(self, num_nodes, in_channels, D, H, d_h=64, n_heads=4, n_layers=2):
        super().__init__()
        self.N, self.D, self.H = num_nodes, D, H
        self.in_proj = nn.Linear(in_channels + 5, d_h // 2)
        self.st_emb = nn.Parameter(torch.randn(1, D, num_nodes, d_h // 2) * 0.02)
        t_layer = nn.TransformerEncoderLayer(d_model=d_h, nhead=n_heads, dim_feedforward=d_h * 2, dropout=0.1, batch_first=True, activation="gelu")
        s_layer = nn.TransformerEncoderLayer(d_model=d_h, nhead=n_heads, dim_feedforward=d_h * 2, dropout=0.1, batch_first=True, activation="gelu")
        self.t_enc = nn.TransformerEncoder(t_layer, num_layers=n_layers)
        self.s_enc = nn.TransformerEncoder(s_layer, num_layers=n_layers)
        self.head = nn.Linear(D * d_h, H)

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        x = _cat_in(x_norm, innov, cal)
        h = torch.cat([self.in_proj(x), self.st_emb.expand(B, -1, -1, -1)], dim=-1)  # (B, D, N, d_h)
        h = self.t_enc(h.permute(0, 2, 1, 3).reshape(B * N, D, -1)).reshape(B, N, D, -1).permute(0, 2, 1, 3)
        h = self.s_enc(h.reshape(B * D, N, -1)).reshape(B, D, N, -1)
        y_hat = self.head(h.permute(0, 2, 1, 3).reshape(B, N, -1)).transpose(1, 2)  # (B, H, N)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class PDFormerBaseline(nn.Module):
    """PDFormer-style Propagation Delay-Aware Dense Spatial-Temporal Transformer (Jiang et al. AAAI 2023)."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=64, n_heads=4):
        super().__init__()
        self.N, self.D, self.H, self.d_h = num_nodes, D, H, d_h
        self.in_proj = nn.Linear(in_channels + 5, d_h)
        self.node_emb = nn.Parameter(torch.randn(1, 1, num_nodes, d_h) * 0.02)
        # Learnable discrete delay prototypes (8 pattern clusters)
        self.delay_keys = nn.Parameter(torch.randn(8, d_h) * 0.05)
        self.delay_vals = nn.Parameter(torch.randn(8, d_h) * 0.05)
        self.t_conv = nn.Sequential(
            CausalConv1dBlock(d_h, d_h, 2, 1, 0.1),
            CausalConv1dBlock(d_h, d_h, 2, 2, 0.1),
        )
        self.s_attn_geo = nn.MultiheadAttention(d_h, n_heads, dropout=0.1, batch_first=True)
        self.s_attn_sem = nn.MultiheadAttention(d_h, n_heads, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(d_h)
        self.ffn = nn.Sequential(nn.Linear(d_h, d_h * 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(d_h * 2, d_h))
        self.norm2 = nn.LayerNorm(d_h)
        self.head = nn.Linear(D * d_h, H)
        geo_mask = (torch.as_tensor(adj_np + adj_np.T + 1e-9) > 1e-6)
        geo_mask.fill_diagonal_(True)
        self.register_buffer("geo_attn_mask", ~geo_mask)

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        x = _cat_in(x_norm, innov, cal)
        h = self.in_proj(x) + self.node_emb
        # Delay prototype injection
        sim = F.softmax(torch.einsum("bdnc,kc->bdnk", h, self.delay_keys) / math.sqrt(self.d_h), dim=-1)
        h = h + torch.einsum("bdnk,kc->bdnc", sim, self.delay_vals)
        h = self.t_conv(h.permute(0, 2, 3, 1).reshape(B * N, self.d_h, D)).reshape(B, N, self.d_h, D).permute(0, 3, 1, 2)
        hb = h.reshape(B * D, N, self.d_h)
        a_geo, _ = self.s_attn_geo(hb, hb, hb, attn_mask=self.geo_attn_mask)
        a_sem, _ = self.s_attn_sem(hb, hb, hb)
        hb = self.norm1(hb + 0.5 * (a_geo + a_sem))
        hb = self.norm2(hb + self.ffn(hb))
        h = hb.reshape(B, D, N, self.d_h)
        y_hat = self.head(h.permute(0, 2, 1, 3).reshape(B, N, -1)).transpose(1, 2)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class TEgSTGNNBaseline(nn.Module):
    """TEg-STGNN (Zheng et al. IEEE T-ITS 2026): Dual Fast/Slow pathways + time-evolving heterogeneous graph."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=64, d_node=16):
        super().__init__()
        self.N, self.D, self.H, self.d_h = num_nodes, D, H, d_h
        self.register_buffer("A_fwd", _norm_adj(adj_np))
        self.register_buffer("A_bwd", _norm_adj(adj_np.T))
        self.node_emb = nn.Parameter(torch.randn(num_nodes, d_node) * 0.05)
        in_d = in_channels + 1 + 4 + d_node
        # Fast transient pathway (k=2, d=1) vs Slow persistent pathway (k=2, d={1,2,4})
        self.fast_enc = nn.Sequential(CausalConv1dBlock(in_d, d_h, 2, 1, 0.1), CausalConv1dBlock(d_h, d_h, 2, 1, 0.1))
        self.slow_enc = nn.Sequential(CausalConv1dBlock(in_d, d_h, 2, 1, 0.1), CausalConv1dBlock(d_h, d_h, 2, 2, 0.1), CausalConv1dBlock(d_h, d_h, 2, 4, 0.1))
        self.dyn_u = nn.Linear(d_h, 16)
        self.dyn_v = nn.Linear(d_h, 16)
        self.gcn_fast = nn.Linear(4 * d_h, d_h)
        self.gcn_slow = nn.Linear(4 * d_h, d_h)
        self.gate_fuse = nn.Sequential(nn.Linear(2 * d_h, d_h), nn.Sigmoid())
        self.head = nn.Sequential(nn.Linear(d_h, d_h), nn.GELU(), nn.Linear(d_h, H))

    def _gprop(self, h, A_dyn, lin):
        return F.gelu(lin(torch.cat([
            h,
            torch.einsum("nm,bmc->bnc", self.A_fwd, h),
            torch.einsum("nm,bmc->bnc", self.A_bwd, h),
            torch.einsum("bnm,bmc->bnc", A_dyn, h),
        ], dim=-1)))

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        x = torch.cat([x_norm, innov.unsqueeze(-1), cal.unsqueeze(2).expand(B, D, N, 4),
                       self.node_emb.view(1, 1, N, -1).expand(B, D, N, -1)], dim=-1).permute(0, 2, 3, 1).reshape(B * N, -1, D)
        hf = self.fast_enc(x).reshape(B, N, self.d_h, D)[:, :, :, -1]
        hs = self.slow_enc(x).reshape(B, N, self.d_h, D)[:, :, :, -1]
        A_dyn = F.softmax(F.relu(torch.einsum("bnc,bmc->bnm", self.dyn_u(hf), self.dyn_v(hs)) / 4.0), dim=-1)
        hf_g = hf + self._gprop(hf, A_dyn, self.gcn_fast)
        hs_g = hs + self._gprop(hs, A_dyn, self.gcn_slow)
        alpha = self.gate_fuse(torch.cat([hf_g, hs_g], dim=-1))
        h = alpha * hf_g + (1.0 - alpha) * hs_g
        y_hat = self.head(h).transpose(1, 2)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class DPSTGCBaseline(nn.Module):
    """DPSTGC (Zheng et al. IEEE T-ITS 2025): Delay-aware directed graph attention + adaptive GCN."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=64):
        super().__init__()
        self.N, self.D, self.H, self.d_h = num_nodes, D, H, d_h
        self.register_buffer("A_fwd", _norm_adj(adj_np))
        self.register_buffer("A_bwd", _norm_adj(adj_np.T))
        self.E_adp = nn.Parameter(torch.randn(num_nodes, 16) * 0.1)
        self.tcn = nn.Sequential(CausalConv1dBlock(in_channels + 5, d_h, 2, 1, 0.1), CausalConv1dBlock(d_h, d_h, 2, 2, 0.1))
        # Delay-aware multi-lag projection (lags 0, 1, 2, 3)
        self.lag_w = nn.Parameter(torch.ones(4) / 4.0)
        self.gcn = nn.Linear(4 * d_h, d_h)
        self.head = nn.Sequential(nn.Linear(d_h, d_h), nn.GELU(), nn.Linear(d_h, H))

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        x = _cat_in(x_norm, innov, cal).permute(0, 2, 3, 1).reshape(B * N, -1, D)
        hs = self.tcn(x).reshape(B, N, self.d_h, D)
        lw = F.softmax(self.lag_w, dim=0)
        h_lag = sum(lw[k] * hs[:, :, :, -1 - k] for k in range(4))
        h_cur = hs[:, :, :, -1]
        A_adp = F.softmax(F.relu(self.E_adp @ self.E_adp.T), dim=-1)
        g = F.gelu(self.gcn(torch.cat([
            h_cur,
            torch.einsum("nm,bmc->bnc", self.A_fwd, h_lag),
            torch.einsum("nm,bmc->bnc", self.A_bwd, h_lag),
            torch.einsum("nm,bmc->bnc", A_adp, h_lag),
        ], dim=-1)))
        y_hat = self.head(h_cur + g).transpose(1, 2)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class STGCNBaseline(nn.Module):
    """STGCN (Yu et al. IJCAI 2018): Spectral undirected GCN + gated temporal convolutions."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=48):
        super().__init__()
        self.register_buffer("A_sym", _norm_adj(adj_np + adj_np.T))
        self.in_c = nn.Conv2d(in_channels + 5, d_h, (1, 1))
        self.t1 = nn.Conv2d(d_h, 2 * d_h, (1, 3))
        self.g1 = nn.Conv2d(d_h, d_h, (1, 1))
        self.t2 = nn.Conv2d(d_h, 2 * d_h, (1, 3))
        self.norm = nn.BatchNorm2d(d_h)
        self.head = nn.Linear(d_h, H)

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        x = _cat_in(x_norm, innov, cal).permute(0, 3, 2, 1)
        h = self.in_c(x)
        p, q = self.t1(F.pad(h, (2, 0, 0, 0))).chunk(2, dim=1)
        h = p * torch.sigmoid(q)
        h = F.relu(self.g1(torch.einsum("bcnt,nm->bcmt", h, self.A_sym)))
        p, q = self.t2(F.pad(h, (2, 0, 0, 0))).chunk(2, dim=1)
        h = self.norm(p * torch.sigmoid(q))
        y_hat = self.head(h[:, :, :, -1].transpose(1, 2)).transpose(1, 2)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class D2STGNNBaseline(nn.Module):
    """D2STGNN-style decoupled diffusion + inherent signal network (Shao et al. VLDB 2022)."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=64):
        super().__init__()
        self.N, self.D, self.H, self.d_h = num_nodes, D, H, d_h
        self.register_buffer("A_fwd", _norm_adj(adj_np))
        self.register_buffer("A_bwd", _norm_adj(adj_np.T))
        self.node_emb = nn.Parameter(torch.randn(num_nodes, 16) * 0.05)
        self.enc = nn.Sequential(CausalConv1dBlock(in_channels + 5 + 16, d_h, 2, 1, 0.1), CausalConv1dBlock(d_h, d_h, 2, 2, 0.1))
        self.diff_gcn = nn.Linear(3 * d_h, d_h)
        self.diff_head = nn.Linear(d_h, H)
        self.inh_rnn = nn.GRU(d_h, d_h, batch_first=True)
        self.inh_head = nn.Linear(d_h, H)

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        x = torch.cat([_cat_in(x_norm, innov, cal), self.node_emb.view(1, 1, N, -1).expand(B, D, N, -1)], dim=-1)
        h_seq = self.enc(x.permute(0, 2, 3, 1).reshape(B * N, -1, D)).reshape(B, N, self.d_h, D)
        h_last = h_seq[:, :, :, -1]
        h_diff = F.gelu(self.diff_gcn(torch.cat([h_last, torch.einsum("nm,bmc->bnc", self.A_fwd, h_last),
                                                 torch.einsum("nm,bmc->bnc", self.A_bwd, h_last)], dim=-1)))
        res_seq = (h_seq - h_diff.unsqueeze(-1)).permute(0, 1, 3, 2).reshape(B * N, D, self.d_h)
        _, h_inh = self.inh_rnn(res_seq)
        h_inh = h_inh.squeeze(0).reshape(B, N, self.d_h)
        y_hat = (self.diff_head(h_diff) + self.inh_head(h_inh)).transpose(1, 2)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class ASTGCNBaseline(nn.Module):
    """ASTGCN (Guo et al. AAAI 2019): Spatial-Temporal Attention + Chebyshev-style Graph Conv."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=48):
        super().__init__()
        self.register_buffer("A_sym", _norm_adj(adj_np + adj_np.T))
        self.in_c = nn.Linear(in_channels + 5, d_h)
        self.s_q = nn.Linear(d_h, 16)
        self.s_k = nn.Linear(d_h, 16)
        self.t_attn = nn.MultiheadAttention(d_h, 4, dropout=0.1, batch_first=True)
        self.gcn = nn.Linear(2 * d_h, d_h)
        self.t_conv = CausalConv1dBlock(d_h, d_h, 3, 1, 0.1)
        self.head = nn.Linear(d_h, H)

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        x = _cat_in(x_norm, innov, cal)
        h = self.in_c(x)  # (B, D, N, d_h)
        ht = h.permute(0, 2, 1, 3).reshape(B * N, D, -1)
        ht_a, _ = self.t_attn(ht, ht, ht)
        h = (ht + ht_a).reshape(B, N, D, -1).permute(0, 2, 1, 3)
        # Spatial attention modulated adjacency
        h_last = h[:, -1]
        S = F.softmax(torch.einsum("bnc,bmc->bnm", self.s_q(h_last), self.s_k(h_last)) / 4.0, dim=-1)
        A_att = self.A_sym.unsqueeze(0) * S
        h_g = F.gelu(self.gcn(torch.cat([h, torch.einsum("bnm,bdmc->bdnc", A_att, h)], dim=-1)))
        h_out = self.t_conv(h_g.permute(0, 2, 3, 1).reshape(B * N, -1, D)).reshape(B, N, -1, D)[:, :, :, -1]
        y_hat = self.head(h_out).transpose(1, 2)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class STSGCNBaseline(nn.Module):
    """STSGCN (Song et al. AAAI 2020): Localized 3-step spatio-temporal synchronous graph convolution."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=48):
        super().__init__()
        self.N, self.D, self.H, self.d_h = num_nodes, D, H, d_h
        self.register_buffer("A_sym", _norm_adj(adj_np + adj_np.T))
        self.in_c = nn.Linear(in_channels + 5, d_h)
        self.st_gcn1 = nn.Linear(4 * d_h, d_h)
        self.st_gcn2 = nn.Linear(4 * d_h, d_h)
        self.norm = nn.LayerNorm(d_h)
        self.head = nn.Linear(D * d_h, H)

    def _sync_layer(self, h, lin):
        # Localized 3-step synchronous neighborhood: (t-1, t, t+1) + spatial A_sym
        B, D, N, C = h.shape
        h_prev = torch.cat([h[:, :1], h[:, :-1]], dim=1)
        h_next = torch.cat([h[:, 1:], h[:, -1:]], dim=1)
        h_sp = torch.einsum("nm,bdmc->bdnc", self.A_sym, h)
        return F.gelu(lin(torch.cat([h, h_prev, h_next, h_sp], dim=-1)))

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        h = self.in_c(_cat_in(x_norm, innov, cal))
        h = self.norm(h + self._sync_layer(h, self.st_gcn1))
        h = self.norm(h + self._sync_layer(h, self.st_gcn2))
        y_hat = self.head(h.permute(0, 2, 1, 3).reshape(B, N, -1)).transpose(1, 2)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class MTGNNBaseline(nn.Module):
    """MTGNN (Wu et al. KDD 2020): Uni-directional learned graph + dilated inception TCN + mix-hop GCN."""

    def __init__(self, num_nodes, in_channels, D, H, d_h=48, d_adp=16):
        super().__init__()
        self.N, self.D, self.H, self.d_h = num_nodes, D, H, d_h
        self.E1 = nn.Parameter(torch.randn(num_nodes, d_adp) * 0.1)
        self.E2 = nn.Parameter(torch.randn(num_nodes, d_adp) * 0.1)
        self.W1 = nn.Linear(d_adp, d_adp)
        self.W2 = nn.Linear(d_adp, d_adp)
        self.start = nn.Conv2d(in_channels + 5, d_h, (1, 1))
        self.t1 = CausalConv1dBlock(d_h, d_h, 2, 1, 0.1)
        self.t2 = CausalConv1dBlock(d_h, d_h, 2, 2, 0.1)
        self.t3 = CausalConv1dBlock(d_h, d_h, 2, 4, 0.1)
        self.mixhop = nn.Linear(3 * d_h, d_h)
        self.head = nn.Sequential(nn.Linear(d_h, d_h), nn.GELU(), nn.Linear(d_h, H))

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        m1 = torch.tanh(3.0 * self.W1(self.E1))
        m2 = torch.tanh(3.0 * self.W2(self.E2))
        A_uni = F.softmax(F.relu(torch.tanh(3.0 * (m1 @ m2.T - m2 @ m1.T))), dim=-1)
        x = _cat_in(x_norm, innov, cal).permute(0, 3, 2, 1)
        h = self.start(x).permute(0, 2, 1, 3).reshape(B * N, self.d_h, D)
        h = self.t3(self.t2(self.t1(h))).reshape(B, N, self.d_h, D)[:, :, :, -1]
        h1 = torch.einsum("nm,bmc->bnc", A_uni, h)
        h2 = torch.einsum("nm,bmc->bnc", A_uni, h1)
        h = h + F.gelu(self.mixhop(torch.cat([h, h1, h2], dim=-1)))
        y_hat = self.head(h).transpose(1, 2)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class MegaCRNBaseline(nn.Module):
    """MegaCRN (Jiang et al. AAAI 2023): Meta-Graph Memory Bank + Adaptive Graph GRU."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=48, mem_num=20):
        super().__init__()
        self.N, self.D, self.H, self.d_h = num_nodes, D, H, d_h
        self.register_buffer("A_fwd", _norm_adj(adj_np))
        self.mem_bank = nn.Parameter(torch.randn(mem_num, d_h) * 0.05)
        self.q_proj = nn.Linear(d_h, d_h)
        self.meta_e1 = nn.Linear(d_h, 16)
        self.meta_e2 = nn.Linear(d_h, 16)
        self.in_enc = nn.GRU(in_channels + 5, d_h, batch_first=True)
        self.gcn = nn.Linear(3 * d_h, d_h)
        self.head = nn.Sequential(nn.Linear(2 * d_h, d_h), nn.GELU(), nn.Linear(d_h, H))

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        x = _cat_in(x_norm, innov, cal).permute(0, 2, 1, 3).reshape(B * N, D, -1)
        _, h = self.in_enc(x)
        h = h.squeeze(0).reshape(B, N, self.d_h)
        att = F.softmax(torch.einsum("bnc,mc->bnm", self.q_proj(h), self.mem_bank) / math.sqrt(self.d_h), dim=-1)
        m_ctx = torch.einsum("bnm,mc->bnc", att, self.mem_bank)
        A_meta = F.softmax(F.relu(torch.einsum("bnc,bmc->bnm", self.meta_e1(m_ctx), self.meta_e2(m_ctx)) / 4.0), dim=-1)
        h_g = F.gelu(self.gcn(torch.cat([h, torch.einsum("nm,bmc->bnc", self.A_fwd, h), torch.einsum("bnm,bmc->bnc", A_meta, h)], dim=-1)))
        y_hat = self.head(torch.cat([h_g, m_ctx], dim=-1)).transpose(1, 2)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class STDENBaseline(nn.Module):
    """STDEN (Ji et al. AAAI 2022): Spatio-Temporal Differential Equation Network (neural potential-energy ODE)."""

    def __init__(self, num_nodes, in_channels, D, H, adj_np, d_h=48):
        super().__init__()
        self.N, self.D, self.H, self.d_h = num_nodes, D, H, d_h
        self.register_buffer("A_fwd", _norm_adj(adj_np))
        self.register_buffer("A_bwd", _norm_adj(adj_np.T))
        self.enc = nn.GRU(in_channels + 5, d_h, batch_first=True)
        # Potential energy gradient ODE step: dh/dt = f_ode(h, A_fwd h - h, A_bwd h - h)
        self.ode_f = nn.Sequential(nn.Linear(3 * d_h, d_h), nn.Tanh(), nn.Linear(d_h, d_h))
        self.head = nn.Linear(d_h, H)

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        x = _cat_in(x_norm, innov, cal).permute(0, 2, 1, 3).reshape(B * N, D, -1)
        _, h = self.enc(x)
        h = h.squeeze(0).reshape(B, N, self.d_h)
        # 4-step RK2 neural ODE integration in latent potential space
        dt = 0.25
        for _ in range(4):
            def rhs(s):
                df = torch.einsum("nm,bmc->bnc", self.A_fwd, s) - s
                db = torch.einsum("nm,bmc->bnc", self.A_bwd, s) - s
                return self.ode_f(torch.cat([s, df, db], dim=-1))
            k1 = rhs(h)
            k2 = rhs(h + dt * k1)
            h = h + 0.5 * dt * (k1 + k2)
        y_hat = self.head(h).transpose(1, 2)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class EKFFusedBaseline(nn.Module):
    """Differentiable LWR-Godunov + EKF-style state-space baseline for microscopic NGSIM 1D traffic speed forecasting."""

    def __init__(self, num_nodes, in_channels, D, H, target_ch=2):
        super().__init__()
        self.N, self.D, self.H, self.target_ch = num_nodes, D, H, target_ch
        # Learnable physical Kalman innovation gain + finite-difference wave transport kernel
        self.k_gain = nn.Parameter(torch.tensor(0.35))
        self.c_fwd = nn.Parameter(torch.tensor(0.25))
        self.c_bwd = nn.Parameter(torch.tensor(0.18))
        self.bias_h = nn.Parameter(torch.zeros(H))
        self.decay_h = nn.Parameter(torch.linspace(0.95, 0.70, H))

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        v_cur = x_norm[:, -1, :, self.target_ch]  # (B, N)
        v_prev = x_norm[:, -2, :, self.target_ch]
        dv = v_cur - v_prev
        psi = kin_feat[:, -1, :, 0]  # speed deficit -> congestion indicator
        preds = []
        state = v_cur
        cf = torch.sigmoid(self.c_fwd) * 0.45
        cb = torch.sigmoid(self.c_bwd) * 0.45
        kg = torch.sigmoid(self.k_gain) * 0.5
        for h in range(self.H):
            up = F.pad(state[:, :-1], (1, 0), mode="replicate")
            dn = F.pad(state[:, 1:], (0, 1), mode="replicate")
            # Upwind switch based on congestion deficit psi
            adv = (1.0 - psi) * cf * (up - state) + psi * cb * (dn - state)
            state = state + adv + kg * (self.decay_h[h] ** (h + 1)) * dv * 0.1 + self.bias_h[h] * 0.01
            preds.append(state)
        y_hat = torch.stack(preds, dim=1)  # (B, H, N)
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=zero, l_var=zero)


class PINNsBaseline(nn.Module):
    """Physics-Informed Neural Network (MLP + LWR conservation soft PDE penalty) for microscopic NGSIM forecasting."""

    def __init__(self, num_nodes, in_channels, D, H, d_h=64):
        super().__init__()
        self.N, self.D, self.H = num_nodes, D, H
        self.register_buffer("x_coord", torch.linspace(-1.0, 1.0, num_nodes).view(1, num_nodes, 1))
        self.mlp = nn.Sequential(
            nn.Linear(D * in_channels + 1, d_h),
            nn.Tanh(),
            nn.Linear(d_h, d_h),
            nn.Tanh(),
            nn.Linear(d_h, H),
        )

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        feat = x_norm.permute(0, 2, 1, 3).reshape(B, N, D * C)
        xc = self.x_coord.expand(B, -1, -1)
        y_hat = self.mlp(torch.cat([feat, xc], dim=-1)).transpose(1, 2)  # (B, H, N)
        l_pde = ((y_hat[:, 1:, 1:] - y_hat[:, :-1, 1:]) + 0.3 * (y_hat[:, 1:, 1:] - y_hat[:, 1:, :-1])).pow(2).mean()
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=l_pde, l_var=zero)


class PIDLFDLBaseline(nn.Module):
    """Causal PIDL+FDL baseline (Shi et al. IEEE T-ITS 2022) for microscopic NGSIM 1D grid forecasting."""

    def __init__(self, num_nodes, in_channels, D, H, d_h=64):
        super().__init__()
        self.N, self.D, self.H = num_nodes, D, H
        # 2D spatio-temporal ConvNet + soft conservation residual penalty during training
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, d_h, kernel_size=(3, 3), padding=(1, 1)),
            nn.GELU(),
            nn.Conv2d(d_h, d_h, kernel_size=(3, 3), padding=(1, 1)),
            nn.GELU(),
            nn.Conv2d(d_h, d_h, kernel_size=(3, 3), padding=(1, 1)),
            nn.GELU(),
        )
        self.head = nn.Linear(D * d_h, H)

    def forward(self, x_norm, innov, cal, kin_feat, speed_phys, valid_mask, **kwargs):
        B, D, N, C = x_norm.shape
        h = self.net(x_norm.permute(0, 3, 2, 1))  # (B, d_h, N, D)
        y_hat = self.head(h.permute(0, 2, 3, 1).reshape(B, N, -1)).transpose(1, 2)  # (B, H, N)
        # Soft spatial-temporal smoothness/conservation PDE regularizer on predicted 1D field
        l_pde = ((y_hat[:, 1:, 1:] - y_hat[:, :-1, 1:]) + 0.3 * (y_hat[:, 1:, 1:] - y_hat[:, 1:, :-1])).pow(2).mean()
        zero = y_hat.new_tensor(0.0)
        return dict(y_hat=y_hat, y0=y_hat, l_msg=zero, l_util=zero, l_char=zero, l_fd=l_pde, l_var=zero)




def build_model(model_name: str, bundle: dict, d_h: int = 64):
    N, C, D, H = bundle["N"], bundle["C"], bundle["D"], bundle["H"]
    graph = bundle["graph"]
    meta = bundle["meta"]

    if model_name == "WaveGate":
        return WaveGate(N, C, D, H, graph, meta, ablation_mode="full")
    if model_name.startswith("WaveGate__"):
        mode = model_name.split("__", 1)[1]
        return WaveGate(N, C, D, H, graph, meta, ablation_mode=mode)
    if model_name == "DCRNN":
        return DCRNNBaseline(N, C, D, H, graph["adj_1hop"], d_h=48)
    if model_name == "GraphWaveNet":
        return GraphWaveNetBaseline(N, C, D, H, graph["adj_1hop"], d_h=48)
    if model_name == "D2STGNN":
        return D2STGNNBaseline(N, C, D, H, graph["adj_1hop"], d_h=d_h)
    if model_name == "STAEformer":
        return STAEformerBaseline(N, C, D, H, d_h=d_h)
    if model_name == "PDFormer":
        return PDFormerBaseline(N, C, D, H, graph["adj_1hop"], d_h=d_h)
    if model_name == "DPSTGC":
        return DPSTGCBaseline(N, C, D, H, graph["adj_1hop"], d_h=d_h)
    if model_name == "TEgSTGNN":
        return TEgSTGNNBaseline(N, C, D, H, graph["adj_1hop"], d_h=d_h)
    if model_name == "STGCN":
        return STGCNBaseline(N, C, D, H, graph["adj_1hop"], d_h=48)
    if model_name == "ASTGCN":
        return ASTGCNBaseline(N, C, D, H, graph["adj_1hop"], d_h=48)
    if model_name == "STSGCN":
        return STSGCNBaseline(N, C, D, H, graph["adj_1hop"], d_h=48)
    if model_name == "MTGNN":
        return MTGNNBaseline(N, C, D, H, d_h=48)
    if model_name == "MegaCRN":
        return MegaCRNBaseline(N, C, D, H, graph["adj_1hop"], d_h=48)
    if model_name == "STDEN":
        return STDENBaseline(N, C, D, H, graph["adj_1hop"], d_h=48)
    if model_name == "EKF_Fused":
        return EKFFusedBaseline(N, C, D, H, target_ch=int(meta["target_ch"]))
    if model_name == "PINNs":
        return PINNsBaseline(N, C, D, H, d_h=d_h)
    if model_name == "PIDL_FDL":
        return PIDLFDLBaseline(N, C, D, H, d_h=d_h)
    raise ValueError(f"Unknown model_name: {model_name}")
