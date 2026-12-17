# PGAD-Net: Periodic-Gated Adaptive Diffusion Network for Traffic Forecasting

Code for the IEEE Transactions on Intelligent Transportation Systems draft
"Periodic-Gated Adaptive Diffusion Networks for Short-Term Traffic
Forecasting" (2026-12-14).

PGAD-Net combines (i) gated depthwise dilated causal convolutions over the
recent hour, (ii) sparse top-8 graph diffusion over a learnable mixture of a
training-correlation graph and an adaptive graph, and (iii) a periodic-memory
branch that encodes daily and weekly lag sequences aligned to the forecast
horizon, fused through a time-of-day gate.

## Data

Public 5-minute benchmarks, downloaded automatically on first run into
`data/` (processed archives mirrored by the Torch Spatiotemporal project):
METR-LA (207 sensors, speed), PEMS-BAY (325 sensors, speed) and PEMS08
(170 sensors, flow). Experiments use 64 evenly spaced sensors per dataset,
a chronological 70/10/20 split, 12 input steps and a 12-step horizon.

## Run

```bash
pip install -r requirements.txt
OMP_NUM_THREADS=1 python train.py --epochs 24 --seed 42
python eval.py --fig-dir figs
```

`train.py` trains PGAD-Net, five ablations, an STGCN-lite variant and a GRU
baseline, plus HA / persistence / daily-lag / ridge baselines, and writes
`results/results.json`, `results/results.csv` and `results/pred_*.npz`.
`eval.py` regenerates every paper figure from those files.

CPU-only by design (`torch.set_num_threads(1)`), so several jobs can run in
parallel. Hardware, seeds and subset sizes are reported in the paper.
