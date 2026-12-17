"""Generate all paper figures from results/results.json and pred_*.npz.

Figures (PDF + PNG) are written to the directory given by --fig-dir.
Every panel is drawn from the actual training run saved by train.py.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATASETS = ["METR-LA", "PEMS-BAY", "PEMS08"]
UNITS = {"METR-LA": "speed (mph)", "PEMS-BAY": "speed (mph)",
         "PEMS08": "flow (veh/5 min)"}


def save(fig, fig_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, name + ".pdf"))
    fig.savefig(os.path.join(fig_dir, name + ".png"), dpi=150)
    plt.close(fig)
    print("fig", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--fig-dir", default="figs")
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)
    R = json.load(open(os.path.join(args.results_dir, "results.json")))

    # 1. training curves
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=False)
    for ax, ds in zip(axes, DATASETS):
        hist = R[ds]["models"]["PGAD-Net"]["history"]
        ax.plot([h["epoch"] for h in hist], [h["val_mae"] for h in hist],
                marker="o", ms=3, label="val MAE")
        ax2 = ax.twinx()
        ax2.plot([h["epoch"] for h in hist],
                 [h["train_mae_norm"] for h in hist], color="tab:orange",
                 marker="s", ms=3, label="train MAE (norm.)")
        ax.set_title(ds); ax.set_xlabel("epoch"); ax.grid(alpha=.3)
        ax.set_ylabel("val MAE")
    save(fig, args.fig_dir, "fig_training")

    # 2. MAE by horizon for selected models
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    for ax, ds in zip(axes, DATASETS):
        for label in ["Persistence", "Ridge", "GRU", "STGCN-lite", "PGAD-Net"]:
            y = R[ds]["models"][label]["metrics"]["_mae_by_horizon"]
            ax.plot(np.arange(1, 13) * 5, y, marker="o", ms=3, label=label)
        ax.set_title(ds); ax.set_xlabel("horizon (min)"); ax.set_ylabel("MAE")
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7)
    save(fig, args.fig_dir, "fig_horizon")

    # 3. ablation bars (relative MAE change vs full model)
    variants = ["w/o adaptive graph", "w/o periodic memory", "w/o gate",
                "w/o correlation graph", "w/o dilation"]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    x = np.arange(len(variants)); w = 0.25
    for i, ds in enumerate(DATASETS):
        base = R[ds]["models"]["PGAD-Net"]["metrics"]["mae_avg"]
        vals = [(R[ds]["models"][v]["metrics"]["mae_avg"] / base - 1) * 100
                for v in variants]
        ax.bar(x + (i - 1) * w, vals, w, label=ds)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(x); ax.set_xticklabels(variants, rotation=18, ha="right",
                                         fontsize=8)
    ax.set_ylabel("MAE change vs PGAD-Net (%)"); ax.legend(); ax.grid(alpha=.3)
    save(fig, args.fig_dir, "fig_ablation")

    # load predictions + ground truth via data module
    from data import load_series, prepare
    preds, truths, starts_d = {}, {}, {}
    for ds in DATASETS:
        z = np.load(os.path.join(args.results_dir, f"pred_{ds}.npz"))
        values_all, _ = load_series(args.data_root, ds)
        values, _, _ = prepare(values_all, n_nodes=64)
        starts = z["starts"]
        preds[ds] = z["pred"]; starts_d[ds] = starts
        truths[ds] = np.stack([values[s + 12:s + 24] for s in starts])
        globals()[f"values_{ds}"] = values
        globals()[f"npz_{ds}"] = z

    # 4. forecast panels: 3 datasets x 6 nodes = 18 panels, one test window
    #    chosen at the median per-window MAE (not cherry-picked best case)
    fig, axes = plt.subplots(3, 6, figsize=(7.2, 4.6), sharex=True)
    for r, ds in enumerate(DATASETS):
        err = np.nanmean(np.abs(preds[ds] - truths[ds]), axis=(1, 2))
        wi = int(np.argsort(err)[len(err) // 2])
        s = starts_d[ds][wi]
        values = globals()[f"values_{ds}"]
        nodes = np.linspace(0, 63, 6).round().astype(int)
        for c, node in enumerate(nodes):
            ax = axes[r, c]
            hist = values[s:s + 12, node]
            ax.plot(np.arange(-12, 0) * 5, hist, color="0.4", lw=1,
                    label="history")
            ax.plot(np.arange(12) * 5, truths[ds][wi, :, node], "o-", ms=2.5,
                    lw=1, label="truth")
            ax.plot(np.arange(12) * 5, preds[ds][wi, :, node], "s--", ms=2.5,
                    lw=1, label="PGAD-Net")
            ax.grid(alpha=.3); ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(f"node {node}", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{ds}\n{UNITS[ds]}", fontsize=7)
            if r == 2:
                ax.set_xlabel("min", fontsize=7)
    axes[0, 0].legend(fontsize=6)
    save(fig, args.fig_dir, "fig_panels")

    # 5. predicted vs true scatter + residual histogram
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2))
    rng = np.random.default_rng(0)
    for c, ds in enumerate(DATASETS):
        y, p = truths[ds], preds[ds]
        m = ~np.isnan(y)
        yv, pv = y[m], p[m]
        sel = rng.choice(len(yv), min(4000, len(yv)), replace=False)
        ax = axes[0, c]
        ax.scatter(yv[sel], pv[sel], s=2, alpha=.3)
        lim = [min(yv.min(), pv.min()), max(yv.max(), pv.max())]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_title(ds); ax.set_xlabel("true"); ax.set_ylabel("predicted")
        ax.grid(alpha=.3)
        ax = axes[1, c]
        ax.hist(pv - yv, bins=60, color="tab:blue", alpha=.8)
        ax.set_xlabel(f"residual ({UNITS[ds]})"); ax.set_ylabel("count")
        ax.grid(alpha=.3)
    save(fig, args.fig_dir, "fig_scatter_residual")

    # 6. per-node MAE (sorted) and MAE by hour of day
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0))
    for c, ds in enumerate(DATASETS):
        per_node = np.sort(R[ds]["models"]["PGAD-Net"]["metrics"]
                           ["_mae_by_node"])
        axes[0, c].plot(per_node, marker="o", ms=2.5)
        axes[0, c].set_title(ds); axes[0, c].set_xlabel("node (sorted)")
        axes[0, c].set_ylabel("MAE"); axes[0, c].grid(alpha=.3)
        for label in ["Persistence", "PGAD-Net"]:
            axes[1, c].plot(range(24), R[ds]["models"][label]["metrics"]
                            ["_mae_by_tod_hour"], marker="o", ms=2.5,
                            label=label)
        axes[1, c].set_xlabel("hour of forecast origin")
        axes[1, c].set_ylabel("MAE"); axes[1, c].grid(alpha=.3)
    axes[1, 0].legend(fontsize=7)
    save(fig, args.fig_dir, "fig_node_hour")

    # 7. gate by hour + learned adaptive adjacency (METR-LA)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for ds in DATASETS:
        axes[0].plot(range(24), R[ds]["gate_by_hour"], marker="o", ms=3,
                     label=ds)
    axes[0].set_xlabel("hour"); axes[0].set_ylabel("mean gate value")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=.3)
    for ax, ds in zip(axes[1:], ["METR-LA", "PEMS08"]):
        z = globals()[f"npz_{ds}"]
        im = ax.imshow(z["adaptive_adj"], cmap="viridis", aspect="auto")
        ax.set_title(f"adaptive adj. ({ds})", fontsize=9)
        ax.set_xlabel("node"); ax.set_ylabel("node")
        fig.colorbar(im, ax=ax, shrink=.85)
    save(fig, args.fig_dir, "fig_gate_adj")

    # 8. correlation vs adaptive adjacency overlap / degree stats as bars
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    for ax, ds in zip(axes, DATASETS):
        z = globals()[f"npz_{ds}"]
        corr, adap = z["corr_adj"], z["adaptive_adj"]
        top_c = np.argsort(-corr, axis=1)[:, :8]
        top_a = np.argsort(-adap, axis=1)[:, :8]
        overlap = [len(set(top_c[i]) & set(top_a[i])) / 8 for i in range(64)]
        ax.hist(overlap, bins=np.arange(0, 1.15, .125), color="tab:purple")
        ax.set_title(ds); ax.set_xlabel("top-8 neighbour overlap")
        ax.set_ylabel("nodes"); ax.grid(alpha=.3)
    save(fig, args.fig_dir, "fig_overlap")

    # summary table for the paper / README
    print(f"{'dataset':10s} {'model':24s} {'MAE15':>8s} {'MAE30':>8s} "
          f"{'MAE60':>8s} {'MAEavg':>8s}")
    for ds in DATASETS:
        for label, mr in R[ds]["models"].items():
            m = mr["metrics"]
            print(f"{ds:10s} {label:24s} {m['mae_15min']:8.3f} "
                  f"{m['mae_30min']:8.3f} {m['mae_60min']:8.3f} "
                  f"{m['mae_avg']:8.3f}")


if __name__ == "__main__":
    main()
