# -*- coding: utf-8 -*-
"""
05_run_ngsim_and_fault.py
Microscopic NGSIM shockwave suite (Proposition 4 compliant) & METR-LA detector-outage stress test.

Reproduces:
  - Table 6 (NGSIM columns) & Table 7: 3-seed WaveGate (Full + 4 ablations) vs. 5 microscopic
    baselines (EKF_Fused, PINNs, PIDL_FDL, GraphWaveNet, TEgSTGNN) on NGSIM US-101 and I-80
    with L_max = 400 ft < (D - 1) * c_neg_min * dt = 440 ft (Proposition 4 interior coverage).
  - Fig. 6 archive: results/fig6_ngsim_us101_v4.npz (30-s ahead US-101 shockwave fields).
  - Fig. 5 archive: results/fault_stress_metrla_v4.json & fault_stress_metrla_v3.json
    (0%, 10%, 20%, 30% inference-time stuck-zero detector outage stress test, 3 draws/rate).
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
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("WAVEGATE_HOME", SRC_DIR.parent))
sys.path.insert(0, str(SRC_DIR))

wg_data = import_module("02_wavegate_data")
wg_models = import_module("03_wavegate_models")
macro = import_module("04_run_macro_benchmarks")

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

RESULTS_DIR = REPO_ROOT / "results"
CKPT_DIR = REPO_ROOT / "checkpoints"
SEEDS = [42, 43, 44]
MICRO_BASELINES = ["EKF_Fused", "PINNs", "PIDL_FDL", "GraphWaveNet", "TEgSTGNN"]
ABLATIONS = ["full", "no_wave", "no_echo_gate", "sync_t", "inverted_sign"]


def train_and_eval_ngsim(
    model: torch.nn.Module,
    bundle: dict,
    device: torch.device,
    seed: int,
    epochs: int = 70,
    bs: int = 16,
    lr: float = 1.5e-3,
    physics_reg: float = 0.0,
    return_preds: bool = False,
):
    macro.set_seed(seed)
    model = model.to(device)
    tr_l = macro.GPUBatchIterator(bundle, bundle["idx_train"], batch_size=bs, device=device, shuffle=True)
    va_l = macro.GPUBatchIterator(bundle, bundle["idx_val"], batch_size=bs * 2, device=device, shuffle=False)
    te_l = macro.GPUBatchIterator(bundle, bundle["idx_test"], batch_size=bs * 2, device=device, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    y_mean, y_std = bundle["y_mean"], bundle["y_std"]
    use_amp = device.type == "cuda"
    best_va, best_ep, best_st = 1e9, 0, None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        for batch in tr_l:
            x_norm, innov, cal, kin_feat, speed_phys, valid_mask, y_raw, y_mask, _, _, _ = batch
            y_norm = (y_raw - y_mean) / y_std
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(x_norm, innov, cal, kin_feat, speed_phys, valid_mask)
                m = y_mask > 0.5
                if m.sum() == 0:
                    continue
                loss = F.l1_loss(out["y_hat"].float()[m], y_norm[m])
                if physics_reg > 0.0 and "l_fd" in out:
                    loss = loss + physics_reg * out["l_fd"].float()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        va_mae = macro.fast_val_mae(model, va_l, bundle, device)
        if va_mae < best_va - 1e-5:
            best_va, best_ep = va_mae, ep
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_st is not None:
        model.load_state_dict(best_st)
    te_m = macro.evaluate_model(model, te_l, bundle, device, return_preds=return_preds)
    rec = macro.serialize_metrics(te_m)
    rec["params"] = sum(p.numel() for p in model.parameters())
    rec["seed"] = seed
    rec["best_epoch"] = best_ep
    rec["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    extra = {}
    if return_preds:
        extra["y_pred_h6"] = te_m["y_pred"][:, 5, :]
        extra["y_true_h6"] = te_m["y_true"][:, 5, :]
        extra["origins"] = te_m["origins"]
    return rec, extra, model


def run_ngsim_suite(device: torch.device, seeds: list[int]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    wg_res = {
        "config": {"L_max_override": 400.0, "prop4_bound_ft": 440.0, "target_ch_fixed": True},
        "datasets": {},
    }
    base_res = {}
    fig6_save = {}

    for ds in ["NGSIM_US101", "NGSIM_I80"]:
        b = wg_data.prepare_benchmark(ds, L_max_override=400.0)
        print(f"\n================ {ds} (L_max=400 ft, |E_corr|={b['graph']['n_edges']}) ================", flush=True)
        wg_res["datasets"][ds] = {}
        base_res[ds] = {}

        # 1. WaveGate (Full + 4 ablations)
        for abl in ABLATIONS:
            runs = []
            for s in seeds:
                want_f6 = ds == "NGSIM_US101" and abl == "full" and s == seeds[0]
                m = wg_models.WaveGate(b["N"], b["C"], b["D"], b["H"], b["graph"], b["meta"], ablation_mode=abl)
                rec, ex, _ = train_and_eval_ngsim(m, b, device, seed=s, epochs=70, bs=16, return_preds=want_f6)
                runs.append(rec)
                if want_f6:
                    fig6_save["WaveGateV4_h6"] = ex["y_pred_h6"]
                    fig6_save["gt_h6"] = ex["y_true_h6"]
                    fig6_save["origins"] = ex["origins"]
            maes = [r["FULL"]["mae"] for r in runs]
            rmses = [r["FULL"]["rmse"] for r in runs]
            sevs = [r["SEV"]["mae"] for r in runs]
            absts = [r.get("abst_rate", float("nan")) for r in runs]
            wg_res["datasets"][ds][abl] = {
                "MAE_mean": float(np.mean(maes)),
                "MAE_std": float(np.std(maes)),
                "RMSE_mean": float(np.mean(rmses)),
                "RMSE_std": float(np.std(rmses)),
                "SEV_mean": float(np.mean(sevs)),
                "SEV_std": float(np.std(sevs)),
                "abst_mean": float(np.nanmean(absts)),
                "runs": runs,
            }
            print(f"  WaveGate[{abl:13s}] | MAE={np.mean(maes):.3f}+/-{np.std(maes):.3f} | RMSE={np.mean(rmses):.3f} | SEV={np.mean(sevs):.3f}", flush=True)

        # 2. Microscopic baselines
        b_base = wg_data.prepare_benchmark(ds)
        for bname in MICRO_BASELINES:
            runs = []
            preg = 0.05 if bname in ("PINNs", "PIDL_FDL") else 0.0
            for s in seeds:
                want_f6 = ds == "NGSIM_US101" and bname in ("TEgSTGNN", "PIDL_FDL") and s == seeds[0]
                m = wg_models.build_model(bname, b_base, d_h=64)
                rec, ex, _ = train_and_eval_ngsim(m, b_base, device, seed=s, epochs=70, bs=16, physics_reg=preg, return_preds=want_f6)
                runs.append(rec)
                if want_f6:
                    fig6_save[f"{bname}_h6"] = ex["y_pred_h6"]
            base_res[ds][bname] = runs
            maes = [r["FULL"]["mae"] for r in runs]
            rmses = [r["FULL"]["rmse"] for r in runs]
            sevs = [r["SEV"]["mae"] for r in runs]
            print(f"  {bname:22s} | MAE={np.mean(maes):.3f}+/-{np.std(maes):.3f} | RMSE={np.mean(rmses):.3f} | SEV={np.mean(sevs):.3f}", flush=True)

    (RESULTS_DIR / "ngsim_prop4_v4.json").write_text(json.dumps(wg_res, indent=2), encoding="utf-8")
    (RESULTS_DIR / "ngsim_v3_results.json").write_text(json.dumps(base_res, indent=2), encoding="utf-8")
    if "WaveGateV4_h6" in fig6_save:
        np.savez_compressed(RESULTS_DIR / "fig6_ngsim_us101_v4.npz", **fig6_save)
        print(f"[SAVED FIG 6 ARCHIVE] -> {RESULTS_DIR / 'fig6_ngsim_us101_v4.npz'}", flush=True)


@torch.no_grad()
def evaluate_outage_rate(model: torch.nn.Module, bundle: dict, device: torch.device, rate: float, draw_seed: int) -> dict:
    model.eval()
    rng = np.random.default_rng(draw_seed)
    te_l = macro.GPUBatchIterator(bundle, bundle["idx_test"], batch_size=128, device=device, shuffle=False)
    y_mean, y_std = bundle["y_mean"], bundle["y_std"]
    zero_norm = (0.0 - y_mean) / y_std
    use_amp = device.type == "cuda"

    preds, trues, masks, origs = [], [], [], []
    for batch in te_l:
        x_norm, innov, cal, kin_feat, speed_phys, valid_mask, y_raw, y_mask, _, _, t_orig = batch
        if rate > 0.0:
            B_cur, _, N_cur, _ = x_norm.shape
            drop = torch.from_numpy((rng.random((B_cur, N_cur)) < rate).astype(np.float32)).to(device)
            keep = 1.0 - drop
            m3 = keep.unsqueeze(1)
            x_norm = x_norm.clone()
            x_norm[..., 0] = x_norm[..., 0] * m3 + zero_norm * (1.0 - m3)
            innov = innov * m3
            speed_phys = speed_phys * m3
            valid_mask = valid_mask * m3
            kin_feat = kin_feat.clone()
            kin_feat[..., 0] = kin_feat[..., 0] * m3
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(x_norm, innov, cal, kin_feat, speed_phys, valid_mask)
        preds.append((out["y_hat"].float() * y_std + y_mean).cpu().numpy())
        trues.append(y_raw.cpu().numpy())
        masks.append(y_mask.cpu().numpy())
        origs.append(t_orig.cpu().numpy() if torch.is_tensor(t_orig) else np.asarray(t_orig))

    return wg_data.compute_slice_metrics(
        np.concatenate(preds, axis=0),
        np.concatenate(trues, axis=0),
        np.concatenate(masks, axis=0),
        np.concatenate(origs, axis=0),
        bundle,
    )


def run_fault_stress_suite(device: torch.device) -> None:
    print("\n================ METR-LA DETECTOR-OUTAGE STRESS TEST (0/10/20/30%) ================", flush=True)
    b = wg_data.prepare_benchmark("METR-LA")
    res_wg, res_base = {}, {}

    # WaveGate variants (reuse checkpoint from 04_run_macro_benchmarks if available)
    for abl in ["full", "no_echo_gate", "no_wave"]:
        tag = f"WaveGateV4_{abl}"
        model = wg_models.WaveGate(b["N"], b["C"], b["D"], b["H"], b["graph"], b["meta"], ablation_mode=abl).to(device)
        ckpt_p = CKPT_DIR / f"METR-LA_{tag}_s42.pt"
        if ckpt_p.exists():
            model.load_state_dict(torch.load(ckpt_p, map_location=device))
        else:
            _, _, model = train_and_eval_ngsim(model, b, device, seed=42, epochs=25, bs=128)
        res_wg[tag] = {}
        for rate in [0.0, 0.1, 0.2, 0.3]:
            draws = [0] if rate == 0.0 else [101, 102, 103]
            ms = [evaluate_outage_rate(model, b, device, rate, ds_i) for ds_i in draws]
            key = f"p{int(round(rate * 100))}"
            res_wg[tag][key] = {
                "FULL_mean": float(np.mean([m["FULL"]["mae"] for m in ms])),
                "TRANS_mean": float(np.mean([m["TRANS"]["mae"] for m in ms])),
                "SEV_mean": float(np.mean([m["SEV"]["mae"] for m in ms])),
            }
            print(f"  {tag:22s} | {key:3s} | FULL={res_wg[tag][key]['FULL_mean']:.3f} TRANS={res_wg[tag][key]['TRANS_mean']:.3f} SEV={res_wg[tag][key]['SEV_mean']:.3f}", flush=True)

    # Strong baselines (TEg-STGNN, Graph WaveNet)
    for bname in ["TEgSTGNN", "GraphWaveNet"]:
        model = wg_models.build_model(bname, b, d_h=64)
        _, _, model = train_and_eval_ngsim(model, b, device, seed=42, epochs=20, bs=128)
        res_base[bname] = {}
        for rate in [0.0, 0.1, 0.2, 0.3]:
            draws = [0] if rate == 0.0 else [101, 102, 103]
            ms = [evaluate_outage_rate(model, b, device, rate, ds_i) for ds_i in draws]
            key = f"p{int(round(rate * 100))}"
            res_base[bname][key] = {
                "FULL_mean": float(np.mean([m["FULL"]["mae"] for m in ms])),
                "TRANS_mean": float(np.mean([m["TRANS"]["mae"] for m in ms])),
                "SEV_mean": float(np.mean([m["SEV"]["mae"] for m in ms])),
            }
            print(f"  {bname:22s} | {key:3s} | FULL={res_base[bname][key]['FULL_mean']:.3f} TRANS={res_base[bname][key]['TRANS_mean']:.3f} SEV={res_base[bname][key]['SEV_mean']:.3f}", flush=True)

    (RESULTS_DIR / "fault_stress_metrla_v4.json").write_text(json.dumps(res_wg, indent=2), encoding="utf-8")
    (RESULTS_DIR / "fault_stress_metrla_v3.json").write_text(json.dumps(res_base, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="WaveGate microscopic NGSIM and detector-outage experiments")
    parser.add_argument("--task", choices=["all", "ngsim", "fault"], default="all")
    parser.add_argument("--seeds", default="42,43,44")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.task in ("all", "ngsim"):
        run_ngsim_suite(dev, seeds)
    if args.task in ("all", "fault"):
        run_fault_stress_suite(dev)


if __name__ == "__main__":
    main()
