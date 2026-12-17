"""Train PGAD-Net, ablations and baselines on METR-LA / PEMS-BAY / PEMS08
subsets (64 evenly spaced sensors each) and save all metrics, histories and
test predictions under results/.  CPU-only; one thread by design so several
paper jobs can run in parallel.

Protocol: 12 input steps (1 h) -> 12 horizon steps, 5-min sampling,
chronological 70/10/20 split, masked MAE loss, Adam + cosine schedule,
best-validation checkpoint restored before testing.
"""
import argparse
import copy
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from data import correlation_adjacency, load_series, prepare
from model import GRUBaseline, PGADNet

torch.set_num_threads(1)
IN_STEPS, HORIZON, DAY, WEEK = 12, 12, 288, 2016


def make_windows(values, lo, hi, stride):
    """Start indices s.t. [s, s+12) input and [s+12, s+24) target in [lo,hi)
    and daily/weekly lags exist. Targets may cross into the next split only
    via the lag features, never via future values."""
    start = max(lo, WEEK)
    return np.arange(start, hi - IN_STEPS - HORIZON + 1, stride)


class Scaler:
    def __init__(self, train):
        self.mean = float(np.nanmean(train))
        self.std = float(np.nanstd(train))

    def norm(self, x):
        return (x - self.mean) / self.std

    def denorm(self, x):
        return x * self.std + self.mean


def batch_tensors(values, starts, scaler):
    """Build (x, tod, periodic, y, y_mask) numpy arrays for given starts."""
    xs, ps, ys = [], [], []
    for s in starts:
        xs.append(values[s:s + IN_STEPS])
        fut = s + IN_STEPS + np.arange(HORIZON)
        ps.append(np.stack([values[fut - DAY], values[fut - WEEK]], axis=-1))
        ys.append(values[s + IN_STEPS:s + IN_STEPS + HORIZON])
    x = np.stack(xs); p = np.stack(ps); y = np.stack(ys)
    y_mask = (~np.isnan(y)).astype(np.float32)
    x = np.nan_to_num(scaler.norm(x), nan=0.0).astype(np.float32)
    p = np.nan_to_num(scaler.norm(p), nan=0.0).astype(np.float32)
    y = np.nan_to_num(scaler.norm(y), nan=0.0).astype(np.float32)
    tod = (starts % DAY).astype(np.int64)
    return x, tod, p, y, y_mask


def masked_mae(pred, y, mask):
    return (torch.abs(pred - y) * mask).sum() / mask.sum().clamp(min=1)


def window_arrays(values, starts, scaler):
    x, tod, p, y, m = batch_tensors(values, starts, scaler)
    y_raw = np.stack([values[s + IN_STEPS:s + IN_STEPS + HORIZON]
                      for s in starts])
    return {"starts": starts, "x": torch.tensor(x), "tod": torch.tensor(tod),
            "p": torch.tensor(p), "y": torch.tensor(y),
            "mask": torch.tensor(m), "y_raw": y_raw}


@torch.no_grad()
def predict(model, data, scaler, batch=128, return_gate=False):
    model.eval()
    preds, gates = [], []
    for i in range(0, len(data["starts"]), batch):
        sl = slice(i, i + batch)
        if return_gate:
            out, g = model(data["x"][sl], data["tod"][sl], data["p"][sl],
                           return_gate=True)
            gates.append(g.numpy())
        else:
            out = model(data["x"][sl], data["tod"][sl], data["p"][sl])
        preds.append(scaler.denorm(out.numpy()))
    pred = np.concatenate(preds)
    if return_gate:
        return pred, np.concatenate(gates)
    return pred


def metrics(pred, y, starts):
    """Masked MAE/RMSE/MAPE at 15/30/60 min and averaged over 12 steps."""
    mask = ~np.isnan(y)
    out = {}
    for label, h in [("15min", 2), ("30min", 5), ("60min", 11)]:
        m = mask[:, h]
        err = pred[:, h][m] - y[:, h][m]
        out[f"mae_{label}"] = float(np.abs(err).mean())
        out[f"rmse_{label}"] = float(np.sqrt((err ** 2).mean()))
        mm = m & (y[:, h] > 5)
        out[f"mape_{label}"] = float(
            (np.abs(pred[:, h][mm] - y[:, h][mm]) / y[:, h][mm]).mean() * 100)
    err = (pred - y)[mask]
    out["mae_avg"] = float(np.abs(err).mean())
    out["rmse_avg"] = float(np.sqrt((err ** 2).mean()))
    mm = mask & (y > 5)
    out["mape_avg"] = float(
        (np.abs(pred[mm] - y[mm]) / y[mm]).mean() * 100)
    # per-horizon and per-node MAE for figures
    out["_mae_by_horizon"] = [
        float(np.abs((pred[:, h] - y[:, h])[mask[:, h]]).mean())
        for h in range(HORIZON)]
    out["_mae_by_node"] = [
        float(np.abs((pred[:, :, j] - y[:, :, j])[mask[:, :, j]]).mean())
        for j in range(y.shape[2])]
    # error by time of day of the forecast origin
    tod = (starts + IN_STEPS) % DAY
    out["_mae_by_tod_hour"] = []
    for hr in range(24):
        sel = (tod // 12) == hr
        out["_mae_by_tod_hour"].append(
            float(np.abs((pred[sel] - y[sel])[mask[sel]]).mean()) if sel.any()
            else float("nan"))
    return out, y


def train_model(model, train_data, val_data, scaler, epochs, seed, lr=2e-3,
                batch=32):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = train_data["starts"]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)
    best_val, best_state, history = np.inf, None, []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(tr))
        losses = []
        for i in range(0, len(order), batch):
            idx = torch.tensor(order[i:i + batch])
            pred = model(train_data["x"][idx], train_data["tod"][idx],
                         train_data["p"][idx])
            loss = masked_mae(pred, train_data["y"][idx],
                              train_data["mask"][idx])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        va_pred = predict(model, val_data, scaler)
        va_mae = metrics(va_pred, val_data["y_raw"],
                         val_data["starts"])[0]["mae_avg"]
        history.append({"epoch": ep + 1, "train_mae_norm": float(np.mean(losses)),
                        "val_mae": va_mae})
        if va_mae < best_val:
            best_val, best_state = va_mae, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, history, best_val, len(tr), len(val_data['starts'])


VARIANTS = {
    "PGAD-Net": {},
    "w/o adaptive graph": {"use_adaptive": False},
    "w/o periodic memory": {"use_periodic": False},
    "w/o gate": {"use_gate": False},
    "w/o correlation graph": {"use_corr": False},
    "w/o dilation": {"use_dilated": False},
    "STGCN-lite": {"use_adaptive": False, "use_periodic": False},
}


def _save_partial(out_dir, result):
    with open(os.path.join(out_dir, f"partial_{result['dataset']}.json"),
              "w") as f:
        json.dump(result, f)


def run_dataset(name, data_root, epochs, seed, out_dir, quick=False):
    values_all, kind = load_series(data_root, name)
    values, sensor_idx, bounds = prepare(values_all, n_nodes=64)
    scaler = Scaler(values[:bounds[1]])
    adj = torch.tensor(correlation_adjacency(values[:bounds[1]]))
    test_starts = make_windows(values, bounds[2], bounds[3], 6)
    train_data = window_arrays(values, make_windows(values, 0, bounds[1], 4),
                               scaler)
    val_data = window_arrays(values, make_windows(values, bounds[1],
                                                  bounds[2], 6), scaler)
    test_data = window_arrays(values, test_starts, scaler)
    y_test = test_data["y_raw"]
    result = {"dataset": name, "kind": kind, "full_shape": list(values_all.shape),
              "subset_nodes": int(values.shape[1]),
              "sensor_idx": sensor_idx.tolist(), "bounds": list(bounds),
              "scaler_mean": scaler.mean, "scaler_std": scaler.std,
              "missing_frac_subset": float(np.isnan(values).mean()),
              "n_test_windows": int(len(test_starts)), "models": {}}
    partial_path = os.path.join(out_dir, f"partial_{name}.json")
    if os.path.exists(partial_path):
        saved = json.load(open(partial_path))
        result["models"] = saved.get("models", {})
        for k in ("gate_mean", "gate_std", "gate_by_hour", "graph_mix_alpha"):
            if k in saved:
                result[k] = saved[k]
        print(f"[{name}] resuming with {len(result['models'])} models done",
              flush=True)
    print(f"[{name}] subset {values.shape} bounds={bounds} "
          f"test_windows={len(test_starts)}", flush=True)

    # --- trivial baselines -------------------------------------------------
    train_vals = values[:bounds[1]]
    tod_mean = np.stack([np.nanmean(train_vals[h::DAY], axis=0)
                         for h in range(DAY)])          # [288, N]
    ha = np.stack([tod_mean[(s + IN_STEPS + np.arange(HORIZON)) % DAY]
                   for s in test_starts])
    persist = np.repeat(values[test_starts + IN_STEPS - 1][:, None, :],
                        HORIZON, axis=1)
    daily = np.stack([values[s + IN_STEPS + np.arange(HORIZON) - DAY]
                      for s in test_starts])
    for label, pred in [("HA", ha), ("Persistence", persist),
                        ("Daily-lag", daily)]:
        if label in result["models"]:
            continue
        m, _ = metrics(np.nan_to_num(pred, nan=scaler.mean), y_test, test_starts)
        result["models"][label] = {"metrics": m, "params": 0, "train_sec": 0.0}
        print(f"  {label}: MAEavg={m['mae_avg']:.3f}", flush=True)
    _save_partial(out_dir, result)

    # --- ridge regression --------------------------------------------------
    from sklearn.linear_model import Ridge
    if "Ridge" not in result["models"]:
        tr = make_windows(values, 0, bounds[1], 4)
        def ridge_xy(starts):
            x = np.stack([values[s:s + IN_STEPS] for s in starts])
            y = np.stack([values[s + IN_STEPS:s + IN_STEPS + HORIZON]
                          for s in starts])
            return (np.nan_to_num(scaler.norm(x), nan=0.0).reshape(len(starts), -1),
                    np.nan_to_num(scaler.norm(y), nan=0.0).reshape(len(starts), -1))
        t0 = time.time()
        xr, yr = ridge_xy(tr)
        ridge = Ridge(alpha=10.0).fit(xr, yr)
        xt, _ = ridge_xy(test_starts)
        pred = scaler.denorm(ridge.predict(xt).reshape(-1, HORIZON, values.shape[1]))
        m, _ = metrics(pred, y_test, test_starts)
        result["models"]["Ridge"] = {"metrics": m, "params": int(ridge.coef_.size),
                                     "train_sec": time.time() - t0}
        print(f"  Ridge: MAEavg={m['mae_avg']:.3f}", flush=True)

        _save_partial(out_dir, result)
    # --- neural models -----------------------------------------------------
    variants = dict(VARIANTS)
    if quick:
        variants = {"PGAD-Net": {}}
    for label, kw in variants.items():
        if label in result["models"]:
            print(f"  {label}: already done, skipping", flush=True)
            continue
        torch.manual_seed(seed)
        model = PGADNet(values.shape[1], adj, hidden=24, **kw)
        t0 = time.time()
        model, hist, best_val, ntr, nva = train_model(
            model, train_data, val_data, scaler, epochs, seed)
        sec = time.time() - t0
        if label == "PGAD-Net":
            pred, gates = predict(model, test_data, scaler, return_gate=True)
            np.savez_compressed(
                os.path.join(out_dir, f"pred_{name}.npz"), pred=pred,
                starts=test_starts, gates=gates,
                adaptive_adj=model.adaptive_adj().detach().numpy(),
                corr_adj=adj.numpy())
            result["graph_mix_alpha"] = float(
                torch.sigmoid(model.graph_mix).detach())
            result["gate_mean"] = float(gates.mean())
            result["gate_std"] = float(gates.std())
            tod_test = (test_starts + IN_STEPS) % DAY
            result["gate_by_hour"] = [
                float(gates[(tod_test // 12) == hr].mean()) for hr in range(24)]
        else:
            pred = predict(model, test_data, scaler)
        m, _ = metrics(pred, y_test, test_starts)
        result["models"][label] = {
            "metrics": m, "history": hist, "best_val_mae": best_val,
            "params": int(sum(p.numel() for p in model.parameters())),
            "train_sec": sec, "n_train_windows": int(ntr),
            "n_val_windows": int(nva), "epochs": epochs}
        print(f"  {label}: MAEavg={m['mae_avg']:.3f} "
              f"15/30/60={m['mae_15min']:.3f}/{m['mae_30min']:.3f}/"
              f"{m['mae_60min']:.3f} ({sec:.0f}s)", flush=True)
        _save_partial(out_dir, result)

    if "GRU" in result["models"]:
        print("  GRU: already done, skipping", flush=True)
        return result
    torch.manual_seed(seed)
    gru = GRUBaseline(hidden=16)
    t0 = time.time()
    gru, hist, best_val, ntr, nva = train_model(gru, train_data, val_data,
                                                scaler, epochs, seed)
    pred = predict(gru, test_data, scaler)
    m, _ = metrics(pred, y_test, test_starts)
    result["models"]["GRU"] = {
        "metrics": m, "history": hist, "best_val_mae": best_val,
        "params": int(sum(p.numel() for p in gru.parameters())),
        "train_sec": time.time() - t0, "epochs": epochs}
    print(f"  GRU: MAEavg={m['mae_avg']:.3f}", flush=True)
    _save_partial(out_dir, result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--datasets", nargs="+",
                    default=["METR-LA", "PEMS-BAY", "PEMS08"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    all_results = {}
    for name in args.datasets:
        all_results[name] = run_dataset(name, args.data_root, args.epochs,
                                        args.seed, args.out_dir, args.quick)
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(all_results, f, indent=1)
    with open(os.path.join(args.out_dir, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "model", "mae_15min", "mae_30min", "mae_60min",
                    "mae_avg", "rmse_avg", "mape_avg", "params", "train_sec"])
        for ds, r in all_results.items():
            for label, mr in r["models"].items():
                m = mr["metrics"]
                w.writerow([ds, label, m["mae_15min"], m["mae_30min"],
                            m["mae_60min"], m["mae_avg"], m["rmse_avg"],
                            m["mape_avg"], mr.get("params", ""),
                            mr.get("train_sec", "")])
    print("saved", os.path.join(args.out_dir, "results.json"))


if __name__ == "__main__":
    main()
