"""Buduje cache cech flAWS: zbiór uczący (opcjonalnie skażony wstrzyknięciami) i testowe
zbiory z wstrzyknięciami dla każdego (scenariusz, k, ziarno). Pozwala uruchamiać wiele
wariantów modeli bez ponownego liczenia cech.

Uruchomienie: .venv/Scripts/python experiments/flaws_build_cache.py --seeds 10
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iccs.flaws import build_table, window_features, action_of, PROC  # noqa: E402
from iccs.flaws_eval import SCENARIOS, suspect_windows, inject, is_ip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--n-targets", type=int, default=300)
ap.add_argument("--ks", default="2,5,15")
ap.add_argument("--contam", default="0.01,0.05", help="odsetki skażenia zbioru uczącego (scen. evasion+persistence, k=5)")
args = ap.parse_args()
KS = [int(k) for k in args.ks.split(",")]
KEY = ["sourceIPAddress", "win"]
C = PROC / "flaws_cache"
C.mkdir(parents=True, exist_ok=True)

df = build_table()
cut = pd.Timestamp("2019-01-01", tz="UTC")
train_ev, test_ev = df[df.eventTime < cut], df[df.eventTime >= cut].reset_index(drop=True)
freq = action_of(train_ev).value_counts(normalize=True)
freq.to_frame("p").to_parquet(C / "action_freq.parquet")

Ftr = window_features(train_ev, action_freq=freq)
Ftr.to_parquet(C / "train.parquet")
feat_cols = [c for c in Ftr.columns if c not in KEY]

# skażenie zbioru uczącego: wstrzyknięcia do losowych okien uczących
for r in [float(x) for x in args.contam.split(",") if x]:
    for iseed in range(args.seeds):
        p = C / f"train_contam{r}_s{iseed}.parquet"
        if p.exists():
            continue
        rng = np.random.default_rng(777 + iseed)
        n = int(r * len(Ftr))
        tg = Ftr[is_ip(Ftr.sourceIPAddress)].sample(n, random_state=int(rng.integers(1e9)))
        half = n // 2
        ev = inject(train_ev, tg.iloc[:half], "evasion", 5, rng)
        ev = inject(ev, tg.iloc[half:], "persistence", 5, rng)
        window_features(ev, action_freq=freq).to_parquet(p)
    print("skażenie", r, flush=True)

Fte = window_features(test_ev, action_freq=freq)
sus = suspect_windows(test_ev)
sus_keys = set(map(tuple, sus[KEY].itertuples(index=False)))
Fte["suspect"] = [k in sus_keys for k in Fte[KEY].itertuples(index=False, name=None)]
Fte.to_parquet(C / "test_clean.parquet")
# cele wstrzyknięć: negatywne okna z adresów IP (nie usług AWS)
negatives = Fte[~Fte["suspect"] & is_ip(Fte["sourceIPAddress"])]

for scen in SCENARIOS:
    for k in KS:
        for iseed in range(args.seeds):
            p = C / f"test_{scen}_k{k}_s{iseed}.parquet"
            if p.exists():
                continue
            rng = np.random.default_rng(1000 * iseed + k)
            targets = negatives.sample(args.n_targets, random_state=int(rng.integers(1e9)))
            ev = inject(test_ev, targets, scen, k, rng)
            F = window_features(ev, action_freq=freq)
            tkeys = set(map(tuple, targets[KEY].itertuples(index=False)))
            keys = list(F[KEY].itertuples(index=False, name=None))
            F["y"] = [kk in tkeys for kk in keys]
            F = F[F["y"] | ~np.array([kk in sus_keys for kk in keys])]
            F[feat_cols + ["y"]].to_parquet(p)
        print("ok", scen, k, flush=True)
