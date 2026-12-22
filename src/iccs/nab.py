"""Wczytywanie NAB realAWSCloudwatch i budowa okien czasowych z etykietami."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NAB_DIR = ROOT / "data" / "raw" / "nab"


@dataclass
class Series:
    name: str
    ts: pd.DatetimeIndex
    values: np.ndarray
    labels: np.ndarray  # 1 = punkt wewnątrz okna anomalii NAB


def load_series(nab_dir: Path = NAB_DIR) -> list[Series]:
    windows = json.loads((nab_dir / "combined_windows.json").read_text())
    out = []
    for csv in sorted(nab_dir.glob("*.csv")):
        df = pd.read_csv(csv, parse_dates=["timestamp"])
        ts = pd.DatetimeIndex(df["timestamp"])
        lab = np.zeros(len(df), dtype=np.int8)
        for start, end in windows.get(f"realAWSCloudwatch/{csv.name}", []):
            lab[(ts >= pd.Timestamp(start)) & (ts <= pd.Timestamp(end))] = 1
        out.append(Series(csv.stem, ts, df["value"].to_numpy(float), lab))
    return out


def sliding_windows(x: np.ndarray, w: int) -> np.ndarray:
    """Okna o długości w; wynik ma kształt (len(x)-w+1, w). Okno i kończy się w punkcie i+w-1."""
    return np.lib.stride_tricks.sliding_window_view(x, w)


def multiscale_features(s: Series, w: int = 48, scales=(6, 12, 48), train_frac: float = 0.15):
    """Cechy wieloskalowe: dla każdej skali k (ostatnie k punktów okna) średnia, odch. std.,
    min, max, nachylenie i odchylenie ostatniego punktu od średniej. Wymiar = 6*len(scales)."""
    n_train = int(len(s.values) * train_frac)
    mu, sd = s.values[:n_train].mean(), s.values[:n_train].std() + 1e-8
    W = sliding_windows((s.values - mu) / sd, w)
    cols = []
    for k in scales:
        V = W[:, -k:]
        t = np.arange(k) - (k - 1) / 2
        slope = (V * t).sum(1) / (t**2).sum()
        m = V.mean(1)
        cols += [m, V.std(1), V.min(1), V.max(1), slope, V[:, -1] - m]
    X = np.stack(cols, 1).astype(np.float32)
    return X, s.labels[w - 1 :], max(n_train - w + 1, 1)


def window_features(s: Series, w: int = 12, train_frac: float = 0.15):
    """Zwraca (X, y, split): okna znormalizowane statystykami z początkowej części szeregu.

    NAB zakłada, że początek szeregu (probationary period, 15%) służy do uczenia, a ocena
    obejmuje cały szereg; zachowujemy tę konwencję.
    """
    n_train = int(len(s.values) * train_frac)
    mu, sd = s.values[:n_train].mean(), s.values[:n_train].std() + 1e-8
    z = (s.values - mu) / sd
    X = sliding_windows(z, w)
    y = s.labels[w - 1 :]
    split = max(n_train - w + 1, 1)
    return X.astype(np.float32), y, split
