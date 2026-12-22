"""Testy statystyczne do porównań wielu detektorów na wielu zbiorach (Demšar, JMLR 2006)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# wartości krytyczne q_alpha dla testu Nemenyiego (alpha = 0.05), k = 2..10
_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def friedman_nemenyi(table: pd.DataFrame):
    """table: wiersze = zbiory/zadania, kolumny = modele, wartości = metryka (wyżej = lepiej).
    Zwraca (statystyka chi2, p, średnie rangi, CD)."""
    t = table.dropna()
    ranks = t.rank(axis=1, ascending=False)
    chi2, p = stats.friedmanchisquare(*[t[c] for c in t.columns])
    k, n = t.shape[1], t.shape[0]
    cd = _Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
    return float(chi2), float(p), ranks.mean().sort_values(), float(cd)


def wilcoxon_holm(table: pd.DataFrame, ref: str) -> pd.DataFrame:
    """Test Wilcoxona par (ref vs każdy model) z korektą Holma."""
    t = table.dropna()
    rows = []
    for c in t.columns:
        if c == ref:
            continue
        d = t[ref] - t[c]
        stat, p = stats.wilcoxon(t[ref], t[c], zero_method="zsplit")
        rows.append(dict(model=c, median_diff=float(d.median()), wins=int((d > 0).sum()),
                         losses=int((d < 0).sum()), p=float(p)))
    res = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(res)
    adj = np.maximum.accumulate([min(1.0, p * (m - i)) for i, p in enumerate(res["p"])])
    res["p_holm"] = adj
    return res


def cd_diagram(avg_ranks: pd.Series, cd: float, path, title=""):
    """Prosty wykres różnicy krytycznej (Demšar 2006)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = avg_ranks.sort_values()
    k = len(r)
    fig, ax = plt.subplots(figsize=(7, 0.45 * k + 1.2))
    ax.set_xlim(0.8, k + 0.2)
    ax.set_ylim(-0.5, k + 0.5)
    ax.invert_xaxis()
    ax.yaxis.set_visible(False)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    for i, (name, v) in enumerate(r.items()):
        y = k - i
        ax.plot([v, v], [0, y], color="0.6", lw=0.8)
        ax.text(v, y, f" {name} ({v:.2f})", va="center", ha="right" if v < (k + 1) / 2 else "left",
                fontsize=9)
    # klika: modele, których różnica rang < CD
    vals = r.to_numpy()
    lvl = 0.3
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i:
            ax.plot([vals[i], vals[j]], [lvl, lvl], color="k", lw=3)
            lvl += 0.25
    ax.plot([1, 1 + cd], [k + 0.3, k + 0.3], color="k", lw=1.5)
    ax.text(1 + cd / 2, k + 0.45, f"CD = {cd:.2f}", ha="center", fontsize=8)
    ax.set_xlabel("średnia ranga (mniej = lepiej)")
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
