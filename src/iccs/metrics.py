"""Metryki jakości wykrywania."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def pr_auc(y, s):
    return float(average_precision_score(y, s)) if y.any() else float("nan")


def roc_auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def best_f1(y, s):
    """F1 przy najlepszym progu (górna granica; w artykule raportujemy też próg z walidacji)."""
    if not y.any():
        return float("nan")
    order = np.argsort(-s)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    prec = tp / (tp + fp)
    rec = tp / ys.sum()
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(f1.max())


def _ranges(y):
    edges = np.diff(np.concatenate([[0], y, [0]]))
    return np.where(edges == 1)[0], np.where(edges == -1)[0]


def _soft_labels(y, buffer):
    """Etykiety wygładzone na brzegach zakresów (pierwiastkowy spadek wagi, jak w Range-AUC)."""
    soft = y.astype(float).copy()
    if buffer == 0:
        return soft
    n = len(y)
    for a, b in zip(*_ranges(y)):
        for d in range(1, buffer + 1):
            w = np.sqrt(1 - d / (buffer + 1))
            if a - d >= 0:
                soft[a - d] = max(soft[a - d], w)
            if b - 1 + d < n:
                soft[b - 1 + d] = max(soft[b - 1 + d], w)
    return soft


def _soft_ap(soft, s):
    order = np.argsort(-s, kind="stable")
    w = soft[order]
    tp = np.cumsum(w)
    k = np.arange(1, len(s) + 1)
    prec = tp / k
    return float((prec * w).sum() / w.sum())


def vus_pr(y, s, max_buffer=None, steps=6):
    """Aproksymacja VUS-PR (Paparrizos i in., VLDB 2022): średnia z PR-AUC dla etykiet
    wygładzonych buforem 0..max_buffer. Do weryfikacji z referencyjną implementacją przed publikacją."""
    if not y.any():
        return float("nan")
    if max_buffer is None:
        starts, ends = _ranges(y)
        max_buffer = int(np.median(ends - starts) // 2)
    bufs = np.unique(np.linspace(0, max_buffer, steps).astype(int))
    return float(np.mean([_soft_ap(_soft_labels(y, b), s) for b in bufs]))


def composite_f1(y, s, n_thr=200):
    """Fc1 (Garg i in., 2021): precyzja punktowa, czułość zdarzeniowa; najlepszy próg."""
    if not y.any():
        return float("nan")
    starts, ends = _ranges(y)
    best = 0.0
    for thr in np.quantile(s, np.linspace(0.5, 0.999, n_thr)):
        pred = s >= thr
        if not pred.any():
            continue
        p = (pred & (y == 1)).sum() / pred.sum()
        r = np.mean([pred[a:b].any() for a, b in zip(starts, ends)])
        if p + r > 0:
            best = max(best, 2 * p * r / (p + r))
    return float(best)


def event_recall(y, s, thr):
    """Odsetek okien anomalii, w których choć jeden punkt przekroczył próg."""
    pred = s >= thr
    edges = np.diff(np.concatenate([[0], y, [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    if len(starts) == 0:
        return float("nan")
    return float(np.mean([pred[a:b].any() for a, b in zip(starts, ends)]))


_REF = None


def vus_pr_ref(y, s, window=48, thre=250):
    """VUS-PR z referencyjnej implementacji autorów (pakiet `vus` 0.0.7, TheDatumOrg,
    zainstalowany przez `pip install vus==0.0.7 --no-deps` albo rozpakowany do third_party/vus_src;
    funkcja metricor.RangeAUC_volume_opt).
    `window` = maksymalny bufor wokół zakresów anomalii (u autorów: slidingWindow)."""
    global _REF
    if _REF is None:
        import sys
        from pathlib import Path
        p = str(Path(__file__).resolve().parents[2] / "third_party" / "vus_src")
        if p not in sys.path:
            sys.path.append(p)
        from vus.utils.metrics import metricor
        _REF = metricor()
    if not y.any():
        return float("nan")
    out = _REF.RangeAUC_volume_opt(labels_original=np.asarray(y).astype(int), score=np.asarray(s, float),
                                   windowSize=int(window), thre=thre)
    return float(out[-1])
