# -*- coding: utf-8 -*-
"""
04_run_macro_benchmarks.py
Resumable 3-seed macroscopic benchmark & ablation driver for WaveGate (Elsevier EAAI).

Reproduces:
  - Table 4: Main 3-seed macroscopic results across METR-LA, PEMS-BAY, and PEMS08
             (WaveGate vs. DCRNN, DPSTGC, D2STGNN, Graph WaveNet, PDFormer,
              STAEformer, and TEg-STGNN) + 21 pairwise Newey-West HAC DM tests.
  - Table 5: Horizon-specific transition-slice MAE (15 / 30 / 60 min).
  - Table 6: Controlled macroscopic ablations (Full, w/o Wave Layer, w/o Echo Gate,
             w/o Char. Align, and Inverted Direction).

Outputs:
  - results/v4_full_summary.json
  - results/plan2_summary.json
  - checkpoints/METR-LA_WaveGateV4_{full,no_echo_gate,no_wave}_s42.pt (for Fig. 5 outage tests)
"""
from __future__ import annotations

import argparse
import json
import os
import random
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

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

RESULTS_DIR = REPO_ROOT / "results"
RUNS_WG_DIR = RESULTS_DIR / "runs_wavegate"
RUNS_BASE_DIR = RESULTS_DIR / "runs_baselines"
CKPT_DIR = REPO_ROOT / "checkpoints"

DEFAULT_SEEDS = [42, 43, 44]
BASELINES_7 = ["DCRNN", "DPSTGC", "D2STGNN", "GraphWaveNet", "PDFormer", "STAEformer", "TEgSTGNN"]
ABLATIONS_5 = ["full", "no_wave", "no_echo_gate", "sync_t", "inverted_sign"]
DATASET_SPECS = {
    "PEMS-BAY": (20, 128),
    "METR-LA": (25, 128),
    "PEMS08": (25, 64),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GPUBatchIterator:
    """Zero-copy device-resident sliding-window batcher."""

    def __init__(self, bundle: dict, indices: np.ndarray, batch_size: int, device: torch.device, shuffle: bool = False):
        self.device = device
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.D = bundle["D"]
        self.H = bundle["H"]
        self.indices_np = np.asarray(indices, dtype=np.int64)
        self.indices = torch.as_tensor(self.indices_np, dtype=torch.long, device=device)
        if "_gpu" not in bundle or bundle.get("_gpu_dev") != str(device):
            bundle["_gpu"] = {
                "x_norm": torch.from_numpy(bundle["x_norm"]).to(device),
                "innov": torch.from_numpy(bundle["innov"]).to(device),
                "cal": torch.from_numpy(bundle["cal"]).to(device),
                "kin_feat": torch.from_numpy(bundle["kin_feat"]).to(device),
                "speed_phys": torch.from_numpy(bundle["speed_phys"]).to(device),
                "valid_mask": torch.from_numpy(bundle["valid_mask"]).to(device),
                "y_raw": torch.from_numpy(bundle["y_raw"]).to(device),
                "rh_target": torch.from_numpy(bundle["rh_target"]).to(device),
                "rh_valid": torch.from_numpy(bundle["rh_valid"]).to(device),
            }
            bundle["_gpu_dev"] = str(device)
        self.g = bundle["_gpu"]
        self.offs_D = torch.arange(-self.D + 1, 1, device=device, dtype=torch.long).view(1, self.D)
        self.offs_H = torch.arange(1, self.H + 1, device=device, dtype=torch.long).view(1, self.H)

    def __len__(self) -> int:
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.indices)
        order = torch.randperm(n, device=self.device) if self.shuffle else torch.arange(n, device=self.device)
        for start in range(0, n, self.batch_size):
            sel = order[start : start + self.batch_size]
            t = self.indices[sel]
            idx_x = t.unsqueeze(1) + self.offs_D
            idx_y = t.unsqueeze(1) + self.offs_H
            yield (
                self.g["x_norm"][idx_x],
                self.g["innov"][idx_x],
                self.g["cal"][idx_x],
                self.g["kin_feat"][idx_x],
                self.g["speed_phys"][idx_x],
                self.g["valid_mask"][idx_x],
                self.g["y_raw"][idx_y],
                self.g["valid_mask"][idx_y],
                self.g["rh_target"][t],
                self.g["rh_valid"][t],
                t.cpu().numpy(),
            )


@torch.no_grad()
def fast_val_mae(model: torch.nn.Module, loader: GPUBatchIterator, bundle: dict, device: torch.device) -> float:
    model.eval()
    y_mean, y_std = bundle["y_mean"], bundle["y_std"]
    err_sum, cnt_sum = 0.0, 0.0
    use_amp = device.type == "cuda"
    for batch in loader:
        x_norm, innov, cal, kin_feat, speed_phys, valid_mask, y_raw, y_mask, _, _, _ = batch
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(x_norm, innov, cal, kin_feat, speed_phys, valid_mask, return_audit=False)
        y_hat = out["y_hat"].float() * y_std + y_mean
        m = (y_mask > 0.5).float()
        err_sum += float((torch.abs(y_hat - y_raw) * m).sum().item())
        cnt_sum += float(m.sum().item())
    return err_sum / max(cnt_sum, 1.0)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: GPUBatchIterator,
    bundle: dict,
    device: torch.device,
    return_preds: bool = False,
) -> dict:
    model.eval()
    y_mean, y_std = bundle["y_mean"], bundle["y_std"]
    preds, trues, masks, origs, absts = [], [], [], [], []
    use_amp = device.type == "cuda"
    for batch in loader:
        x_norm, innov, cal, kin_feat, speed_phys, valid_mask, y_raw, y_mask, _, _, t_orig = batch
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(x_norm, innov, cal, kin_feat, speed_phys, valid_mask, return_audit=True)
        preds.append((out["y_hat"].float() * y_std + y_mean).cpu().numpy())
        trues.append(y_raw.cpu().numpy())
        masks.append(y_mask.cpu().numpy())
        origs.append(t_orig.cpu().numpy() if torch.is_tensor(t_orig) else np.asarray(t_orig))
        if "abst_rate" in out:
            absts.append(float(out["abst_rate"]))
    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(trues, axis=0)
    y_mask = np.concatenate(masks, axis=0)
    origins = np.concatenate(origs, axis=0)
    metrics = wg_data.compute_slice_metrics(y_pred, y_true, y_mask, origins, bundle)
    if absts:
        metrics["abst_rate"] = float(np.mean(absts))
    if return_preds:
        metrics["y_pred"] = y_pred
        metrics["y_true"] = y_true
        metrics["y_mask"] = y_mask
        metrics["origins"] = origins
    return metrics


def serialize_metrics(m: dict) -> dict:
    return {k: v for k, v in m.items() if k not in ("loss_full_t", "loss_trans_t", "y_pred", "y_true", "y_mask", "origins")}


def train_and_eval_one(
    ds: str,
    model_tag: str,
    model: torch.nn.Module,
    seed: int,
    bundle: dict,
    device: torch.device,
    epochs: int,
    bs: int,
    out_dir: Path,
    lr: float = 1.5e-3,
    save_ckpt: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"{ds}_{model_tag}_s{seed}.json"
    npz_p = out_dir / f"{ds}_{model_tag}_s{seed}.npz"
    ckpt_p = CKPT_DIR / f"{ds}_{model_tag}_s{seed}.pt"

    if out_p.exists() and (not save_ckpt or ckpt_p.exists()):
        prev = json.loads(out_p.read_text(encoding="utf-8"))
        if "error" not in prev:
            print(f"[SKIP] {ds:8s} | {model_tag:24s} | s{seed} | FULL={prev['FULL']['mae']:.3f}/{prev['FULL']['rmse']:.3f}", flush=True)
            return prev

    set_seed(seed)
    model = model.to(device)
    npar = sum(p.numel() for p in model.parameters())
    tr_l = GPUBatchIterator(bundle, bundle["idx_train"], batch_size=bs, device=device, shuffle=True)
    va_l = GPUBatchIterator(bundle, bundle["idx_val"], batch_size=bs, device=device, shuffle=False)
    te_l = GPUBatchIterator(bundle, bundle["idx_test"], batch_size=bs, device=device, shuffle=False)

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
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {ep} ({ds}/{model_tag}/s{seed})")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        va_mae = fast_val_mae(model, va_l, bundle, device)
        if va_mae < best_va - 1e-5:
            best_va, best_ep = va_mae, ep
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_st is not None:
        model.load_state_dict(best_st)
    if save_ckpt:
        torch.save(model.state_dict(), ckpt_p)

    te_m = evaluate_model(model, te_l, bundle, device)
    rec = serialize_metrics(te_m)
    rec["params"] = npar
    rec["seed"] = seed
    rec["best_epoch"] = best_ep
    rec["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")

    arrays = {k: np.asarray(te_m[k], dtype=np.float32) for k in ("loss_full_t", "loss_trans_t") if te_m.get(k) is not None}
    if arrays:
        np.savez_compressed(npz_p, **arrays)

    print(
        f"[DONE] {ds:8s} | {model_tag:24s} | s{seed} ({rec['elapsed_sec']:5.1f}s ep={best_ep:2d}) | "
        f"FULL={rec['FULL']['mae']:6.3f}/{rec['FULL']['rmse']:6.3f} | "
        f"TRANS={rec['TRANS']['mae']:6.3f} BK={rec['BREAKDOWN']['mae']:6.3f} "
        f"RC={rec['RECOVERY']['mae']:6.3f} SEV={rec['SEV']['mae']:6.3f} | "
        f"lag={rec['onset_phase_lag']:5.2f} abst={rec.get('abst_rate', float('nan')):.3f}",
        flush=True,
    )
    return rec


def _pack(recs: list[dict]) -> dict:
    def ms(fn):
        vals = [float(fn(r)) for r in recs if fn(r) is not None and np.isfinite(float(fn(r)))]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "n": len(vals)} if vals else None

    return {
        "n_seeds": len(recs),
        "FULL_mae": ms(lambda r: r["FULL"]["mae"]),
        "FULL_rmse": ms(lambda r: r["FULL"]["rmse"]),
        "TRANS_mae": ms(lambda r: r["TRANS"]["mae"]),
        "BREAKDOWN_mae": ms(lambda r: r["BREAKDOWN"]["mae"]),
        "RECOVERY_mae": ms(lambda r: r["RECOVERY"]["mae"]),
        "SEV_mae": ms(lambda r: r["SEV"]["mae"]),
        "H3_TRANS_mae": ms(lambda r: r["H3_TRANS"]["mae"]),
        "H6_TRANS_mae": ms(lambda r: r["H6_TRANS"]["mae"]),
        "H12_TRANS_mae": ms(lambda r: r["H12_TRANS"]["mae"]),
        "onset_phase_lag": ms(lambda r: r.get("onset_phase_lag")),
        "early_warning_f1": ms(lambda r: r.get("early_warning_f1")),
        "abst_rate": ms(lambda r: r.get("abst_rate")),
        "elapsed_sec": ms(lambda r: r.get("elapsed_sec")),
    }


def aggregate_all(datasets: list[str], seeds: list[int]) -> None:
    wg_summary = {"datasets": {}}
    base_summary = {"datasets": {}}

    for ds in datasets:
        wg_summary["datasets"][ds] = {"v4_variants": {}, "dm_v4_vs_baselines": {}}
        base_summary["datasets"][ds] = {"models": {}}

        for abl in ABLATIONS_5:
            tag = f"WaveGateV4_{abl}"
            recs = [json.loads((RUNS_WG_DIR / f"{ds}_{tag}_s{s}.json").read_text(encoding="utf-8"))
                    for s in seeds if (RUNS_WG_DIR / f"{ds}_{tag}_s{s}.json").exists()]
            if recs:
                wg_summary["datasets"][ds]["v4_variants"][tag] = _pack(recs)

        for bname in BASELINES_7:
            recs = [json.loads((RUNS_BASE_DIR / f"{ds}_{bname}_s{s}.json").read_text(encoding="utf-8"))
                    for s in seeds if (RUNS_BASE_DIR / f"{ds}_{bname}_s{s}.json").exists()]
            if recs:
                base_summary["datasets"][ds]["models"][bname] = _pack(recs)

        wg_full, wg_trans = [], []
        for s in seeds:
            p = RUNS_WG_DIR / f"{ds}_WaveGateV4_full_s{s}.npz"
            if p.exists():
                z = np.load(p)
                wg_full.append(z["loss_full_t"])
                wg_trans.append(z["loss_trans_t"])
        if len(wg_full) == len(seeds):
            for bname in BASELINES_7:
                bf, bt = [], []
                for s in seeds:
                    p = RUNS_BASE_DIR / f"{ds}_{bname}_s{s}.npz"
                    if p.exists():
                        z = np.load(p)
                        bf.append(z["loss_full_t"])
                        bt.append(z["loss_trans_t"])
                if len(bf) == len(seeds):
                    wg_summary["datasets"][ds]["dm_v4_vs_baselines"][bname] = {
                        "FULL": wg_data.newey_west_dm_test(np.mean(wg_full, axis=0), np.mean(bf, axis=0)),
                        "TRANS": wg_data.newey_west_dm_test(np.mean(wg_trans, axis=0), np.mean(bt, axis=0)),
                    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "v4_full_summary.json").write_text(json.dumps(wg_summary, indent=2), encoding="utf-8")
    (RESULTS_DIR / "plan2_summary.json").write_text(json.dumps(base_summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="WaveGate 3-seed macroscopic benchmark suite")
    parser.add_argument("--datasets", default="METR-LA,PEMS-BAY,PEMS08", help="Comma-separated dataset names")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated random seeds")
    parser.add_argument("--skip-baselines", action="store_true", help="Run only WaveGate + ablations")
    parser.add_argument("--skip-ablations", action="store_true", help="Run only full WaveGate + baselines")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for ds in datasets:
        epochs, bs = DATASET_SPECS[ds]
        print(f"\n================ MACRO BENCHMARK: {ds} (epochs={epochs}, bs={bs}) ================", flush=True)
        b = wg_data.prepare_benchmark(ds)

        # 1. Frozen WaveGate (all seeds) + controlled ablations (all seeds on METR-LA, seed 42 on PEMS-BAY/PEMS08)
        abls = ["full"] if args.skip_ablations else ABLATIONS_5
        for abl in abls:
            run_seeds = seeds if (abl == "full" or ds == "METR-LA") else [seeds[0]]
            for s in run_seeds:
                model = wg_models.WaveGate(b["N"], b["C"], b["D"], b["H"], b["graph"], b["meta"], ablation_mode=abl)
                want_ckpt = ds == "METR-LA" and s == seeds[0] and abl in ("full", "no_echo_gate", "no_wave")
                train_and_eval_one(ds, f"WaveGateV4_{abl}", model, s, b, dev, epochs, bs, RUNS_WG_DIR, save_ckpt=want_ckpt)

        # 2. Seven macroscopic baselines (3 seeds each)
        if not args.skip_baselines:
            for bname in BASELINES_7:
                for s in seeds:
                    model = wg_models.build_model(bname, b, d_h=64)
                    train_and_eval_one(ds, bname, model, s, b, dev, epochs, bs, RUNS_BASE_DIR)

        aggregate_all(datasets, seeds)

    print(f"\n[MACRO SUITE COMPLETE] Summaries saved to {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
