"""Kontrola trywialnych detektorów na flAWS: pojedyncze cechy jako wynik anomalii.

Odpowiada na pytanie, czy zadania ze wstrzyknięciami nie są rozwiązywalne jedną cechą.
Wyjście: results/flaws_trivial.csv
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iccs.flaws import PROC  # noqa: E402
from iccs.metrics import pr_auc  # noqa: E402

C = PROC / "flaws_cache"
rx = re.compile(r"test_(\w+)_k(\d+)_s(\d+)")
FEATS = ["n_actions", "n_services", "n_regions", "n_agents", "err_rate", "denied_rate", "write_rate", "rarity_mean", "rarity_max", "action_entropy", "log_n"]
rows = []


def add(F, y, scen, k, seed):
    for f in FEATS:
        rows.append(dict(model=f, scenario=scen, k=k, seed=seed, pr_auc=pr_auc(y, F[f].to_numpy(float)), base=y.mean()))


T = pd.read_parquet(C / "test_clean.parquet")
add(T, T["suspect"].to_numpy(int), "real-rules", 0, 0)
for p in sorted(C.glob("test_*_k*_s*.parquet")):
    s, k, sd = rx.search(p.stem).groups()
    F = pd.read_parquet(p)
    add(F, F["y"].to_numpy(int), s, int(k), int(sd))
r = pd.DataFrame(rows)
r.to_csv(PROC.parents[1] / "results" / "flaws_trivial.csv", index=False)
t = r.pivot_table(index=["scenario", "k"], columns="model", values="pr_auc")
print(t.round(3).to_string())
print(t.drop("real-rules").mean().round(3).to_string())
print(r.groupby("scenario").base.mean())
