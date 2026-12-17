"""Dataset download and preprocessing.

Public benchmarks (5-minute sampling), mirrored as processed archives by the
Torch Spatiotemporal (TSL) project on Hugging Face:
  METR-LA   207 Los Angeles loop detectors, traffic speed, Mar-Jun 2012
  PEMS-BAY  325 Bay Area sensors, traffic speed, Jan-Jun 2017
  PEMS08    170 San Bernardino sensors, traffic flow, Jul-Aug 2016
Original sources: DCRNN (Li et al., 2018) for METR-LA/PEMS-BAY and the
Caltrans PeMS benchmarks of Song et al. (2020) for PEMS08.
"""
import os
import urllib.request
import zipfile

import numpy as np

URLS = {
    "METR-LA": "https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets/resolve/main/traffic/metr_la.zip",
    "PEMS-BAY": "https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets/resolve/main/traffic/pems_bay.zip",
    "PEMS08": "https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets/resolve/main/traffic/pems08.zip",
}
FILES = {"METR-LA": "metr_la", "PEMS-BAY": "pems_bay", "PEMS08": "pems08"}


def ensure_data(root, name):
    """Download (if needed) and extract one dataset archive under root."""
    stem = FILES[name]
    folder = os.path.join(root, stem)
    if not os.path.isdir(folder) or not os.listdir(folder):
        os.makedirs(root, exist_ok=True)
        zpath = os.path.join(root, stem + ".zip")
        if not os.path.exists(zpath):
            urllib.request.urlretrieve(URLS[name], zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(folder)
    return folder


def load_series(root, name):
    """Return (values [T,N] float32 with NaN for missing, kind)."""
    folder = ensure_data(root, name)
    if name == "PEMS08":
        data = np.load(os.path.join(folder, "pems08.npz"))["data"]
        values = data[:, :, 0].astype(np.float32)  # traffic flow channel
        return values, "flow"
    import h5py
    fname = "metr_la.h5" if name == "METR-LA" else "pems_bay.h5"
    with h5py.File(os.path.join(folder, fname)) as f:
        values = f["data/block0_values"][:].astype(np.float32)
    values[values == 0] = np.nan  # zero speed = missing reading
    return values, "speed"


def prepare(values, n_nodes=64, steps_per_day=288):
    """Select evenly spaced sensors; chronological 70/10/20 split bounds."""
    idx = np.linspace(0, values.shape[1] - 1, n_nodes).round().astype(int)
    idx = np.unique(idx)
    sub = values[:, idx]
    t = sub.shape[0]
    bounds = (0, int(t * 0.7), int(t * 0.8), t)
    return sub, idx, bounds


def correlation_adjacency(train_values, top_k=8):
    """Row-normalised top-k absolute-correlation graph from training data."""
    x = train_values.copy()
    col_mean = np.nanmean(x, axis=0)
    inds = np.where(np.isnan(x))
    x[inds] = np.take(col_mean, inds[1])
    corr = np.corrcoef(x.T)
    corr = np.nan_to_num(np.abs(corr))
    np.fill_diagonal(corr, 0.0)
    n = corr.shape[0]
    adj = np.zeros_like(corr)
    top = np.argsort(-corr, axis=1)[:, :top_k]
    for i in range(n):
        adj[i, top[i]] = corr[i, top[i]]
    adj = np.maximum(adj, adj.T) + np.eye(n)
    adj = adj / adj.sum(axis=1, keepdims=True)
    return adj.astype(np.float32)
