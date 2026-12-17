"""Sensitivity checks on PEMS08: hidden width and random seed.

Writes results/sensitivity.json.  The hidden=16, seed=42 entry is taken from
the main run (results/results.json) when present, not retrained.
"""
import json
import os
import time

import torch

from data import correlation_adjacency, load_series, prepare
from model import PGADNet
from train import Scaler, make_windows, metrics, predict, train_model, window_arrays

torch.set_num_threads(1)


def main():
    data_root = os.environ.get("DATA_ROOT", "data")
    values_all, _ = load_series(data_root, "PEMS08")
    values, _, bounds = prepare(values_all, n_nodes=64)
    scaler = Scaler(values[:bounds[1]])
    adj = torch.tensor(correlation_adjacency(values[:bounds[1]]))
    train_data = window_arrays(values, make_windows(values, 0, bounds[1], 4),
                               scaler)
    val_data = window_arrays(values, make_windows(values, bounds[1],
                                                  bounds[2], 6), scaler)
    test_starts = make_windows(values, bounds[2], bounds[3], 6)
    test_data = window_arrays(values, test_starts, scaler)
    out = []
    for hidden, seed in [(16, 42), (32, 42), (24, 1), (24, 2)]:
        torch.manual_seed(seed)
        model = PGADNet(values.shape[1], adj, hidden=hidden)
        t0 = time.time()
        model, hist, best_val, _, _ = train_model(
            model, train_data, val_data, scaler, epochs=20, seed=seed)
        pred = predict(model, test_data, scaler)
        m, _ = metrics(pred, test_data["y_raw"], test_starts)
        row = {"hidden": hidden, "seed": seed, "mae_avg": m["mae_avg"],
               "mae_15min": m["mae_15min"], "mae_30min": m["mae_30min"],
               "mae_60min": m["mae_60min"], "best_val_mae": best_val,
               "params": int(sum(p.numel() for p in model.parameters())),
               "train_sec": time.time() - t0}
        out.append(row)
        print(row, flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/sensitivity.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
