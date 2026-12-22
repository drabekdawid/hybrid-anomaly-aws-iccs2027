"""Cache wariantu realistycznych ataków (odpowiedź na zarzut o zbyt regularne wstrzyknięcia).

Losowe k ∈ {2..15}, atak rozłożony na 1–3 kolejne godziny, pięć scenariuszy (cztery bazowe + łańcuch).
Pozytywne = każde okno (IP, godzina) z co najmniej jednym wstrzykniętym zdarzeniem.
Wyjście: data/processed/flaws_cache/realistic/test_{scen}_k0_s{seed}.parquet (z kolumną sourceIPAddress).
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iccs.flaws import build_table, window_features, PROC  # noqa: E402
from iccs.flaws_eval import SCENARIOS_R, suspect_windows, inject_spread, is_ip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--n-targets", type=int, default=300)
args = ap.parse_args()
KEY = ["sourceIPAddress", "win"]
C = PROC / "flaws_cache"
O = C / "realistic"
O.mkdir(parents=True, exist_ok=True)
freq = pd.read_parquet(C / "action_freq.parquet")["p"]
df = build_table()
test_ev = df[df.eventTime >= pd.Timestamp("2019-01-01", tz="UTC")].reset_index(drop=True)
Fte = pd.read_parquet(C / "test_clean.parquet")
sus_keys = set(map(tuple, suspect_windows(test_ev)[KEY].itertuples(index=False)))
negatives = Fte[~Fte["suspect"] & is_ip(Fte["sourceIPAddress"])]
feat_cols = [c for c in Fte.columns if c not in KEY + ["suspect"]]
for scen in SCENARIOS_R:
    for s in range(args.seeds):
        p = O / f"test_{scen}_k0_s{s}.parquet"
        if p.exists():
            continue
        t0 = time.perf_counter()
        rng = np.random.default_rng(5000 + 100 * s + list(SCENARIOS_R).index(scen))
        targets = negatives.sample(args.n_targets, random_state=int(rng.integers(1e9)))
        ev, hit = inject_spread(test_ev, targets, scen, rng)
        F = window_features(ev, action_freq=freq)
        keys = list(F[KEY].itertuples(index=False, name=None))
        F["y"] = [kk in hit for kk in keys]
        F = F[F["y"] | ~np.array([kk in sus_keys for kk in keys])]
        F[["sourceIPAddress"] + feat_cols + ["y"]].to_parquet(p)
        print(scen, s, "poz.", int(F.y.sum()), "z", len(F), f"{time.perf_counter() - t0:.0f}s", flush=True)
